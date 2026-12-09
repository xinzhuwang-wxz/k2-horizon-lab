#!/usr/bin/env python3
"""Single-GPU diagnostic GRPO on a local causal-language-model checkpoint."""

import argparse
import contextlib
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import random
import re
import sys
from types import SimpleNamespace

import torch
import torch.nn.functional as F


FIXTURE = Path(__file__).resolve().parent / "stages-grpo" / "prompts.json"
FINAL_INTEGER = re.compile(r"(?im)^\s*final\s*:\s*([+-]?\d+)\s*[.!]?\s*$")
BOXED_INTEGER = re.compile(r"\\boxed\{\s*([+-]?\d+)\s*\}")
CHOICE_LABELS = ("A", "B")
OPEN_MATH_SUFFIX = " End with a line in the form Final: n, where n is an integer."
K2_HIGH_REASONING_CLOSE = "</ifm|think>"


@dataclass(frozen=True)
class Case:
    id: str
    prompt: str
    expected: str
    reward: str


def score_completion(case, text):
    if case.reward == "exact":
        return float(text.strip() == case.expected)
    candidates = [
        (match.start(), int(match.group(1)))
        for pattern in (FINAL_INTEGER, BOXED_INTEGER)
        for match in pattern.finditer(text)
    ]
    if not candidates and re.fullmatch(r"\s*[+-]?\d+\s*[.!]?\s*", text):
        candidates = [(0, int(re.search(r"[+-]?\d+", text).group()))]
    return float(bool(candidates) and max(candidates)[1] == int(case.expected))


def group_advantages(rewards, epsilon=1e-8):
    centered = rewards - rewards.mean()
    spread = rewards.std(unbiased=False)
    return centered / spread.clamp_min(epsilon), spread


def two_choice_case(case):
    answer = int(case.expected)
    correct_index = hashlib.sha256(case.id.encode("utf-8")).digest()[0] % 2
    choices = (answer, answer + 1) if correct_index == 0 else (answer + 1, answer)
    prompt = (
        f"{case.prompt.removesuffix(OPEN_MATH_SUFFIX)}\n"
        f"A. {choices[0]}\nB. {choices[1]}\nSelect A or B.\nAnswer:"
    )
    return Case(case.id, prompt, CHOICE_LABELS[correct_index], "exact")


def get_choice_token_ids(tokenizer, vocab_size):
    token_ids = []
    for label in CHOICE_LABELS:
        ids = tokenizer.encode(label, add_special_tokens=False)
        if (len(ids) != 1 or not 0 <= ids[0] < vocab_size
                or ids[0] in tokenizer.all_special_ids or tokenizer.decode(ids) != label):
            raise ValueError(f"Two-choice label {label} must be one ordinary token with an exact round trip")
        token_ids.append(ids[0])
    if len(set(token_ids)) != len(CHOICE_LABELS):
        raise ValueError("Two-choice labels must map to distinct token IDs")
    return token_ids


def action_log_dist(logits, choice_token_ids):
    if choice_token_ids is not None:
        logits = logits[..., choice_token_ids]
    return F.log_softmax(logits.float(), dim=-1)


def select_completion_logits(logits, sequence, prompt_tokens, choice_token_ids=None):
    # Logits at position t predict the token at position t+1.
    logits = logits[0, prompt_tokens - 1:-1]
    target = sequence[0, prompt_tokens:]
    log_dist = action_log_dist(logits, choice_token_ids)
    if choice_token_ids is not None:
        allowed = target.new_tensor(choice_token_ids)
        matches = target.unsqueeze(-1).eq(allowed)
        if not matches.any(dim=-1).all().item():
            raise ValueError("Completion contains a token outside the two-choice support")
        target = matches.long().argmax(dim=-1)
    selected = log_dist.gather(-1, target.unsqueeze(-1)).squeeze(-1)
    return selected, log_dist


def grpo_terms(current, old, advantage, eps, reference=None, beta=0.0):
    ratio = (current - old).exp()
    unclipped = ratio * advantage
    clipped = ratio.clamp(1.0 - eps, 1.0 + eps) * advantage
    policy_loss = -torch.minimum(unclipped, clipped)
    if reference is None:
        return policy_loss, torch.zeros_like(policy_loss)
    delta = reference - current
    kl = torch.expm1(delta) - delta
    return policy_loss + beta * kl, kl


def load_cases(path, domain):
    payload = json.loads(path.read_text(encoding="utf-8"))[domain]
    splits = [[Case(**case) for case in payload[key]] for key in ("train", "heldout")]
    all_cases = splits[0] + splits[1]
    if len({case.id for case in all_cases}) != len(all_cases):
        raise ValueError("The task fixture repeats a sample ID")
    if len({case.prompt for case in all_cases}) != len(all_cases):
        raise ValueError("The task fixture repeats a prompt")
    if not all(splits) or any(case.reward not in {"integer", "exact"} for case in all_cases):
        raise ValueError("Fixture must contain train/heldout with supported scorers")
    return splits


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def log_event(path, value):
    with path.open("a", encoding="utf-8") as output:
        output.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n")


def tensor_autocast(device, compute):
    if device.type == "cuda" and compute == "bf16":
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def prompt_ids(tokenizer, case, chat, device):
    if chat:
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": case.prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )
    else:
        prompt = case.prompt
    ids = tokenizer(prompt, add_special_tokens=not chat, return_tensors="pt")["input_ids"]
    if ids.shape[1] == 0:
        raise ValueError(f"Empty prompt tokens for {case.id}")
    return ids.to(device)


def completion_end(sequence, prompt_len, eos_ids, pad_id):
    for position, value in enumerate(sequence[prompt_len:].tolist(), start=prompt_len):
        if value in eos_ids:
            return position + 1
        if value == pad_id:
            return position
    return len(sequence)


def k2_final_token_ids(completion, close_id):
    close_positions = (completion == close_id).nonzero(as_tuple=True)[0]
    if close_positions.numel() == 0:
        return completion[:0]
    return completion[close_positions[0].item() + 1:]


def choice_rollout(model, ids, case, args, device, sampled):
    with torch.no_grad(), tensor_autocast(device, args.compute):
        result = model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False)
        log_dist = action_log_dist(result.logits[0, -1], args.choice_token_ids)
        actions = (torch.multinomial(log_dist.exp(), args.group_size, replacement=True)
                   if sampled else log_dist.argmax().view(1))
    trajectories = []
    for action in actions.tolist():
        label = CHOICE_LABELS[action]
        completion = ids.new_tensor([[args.choice_token_ids[action]]])
        sequence = torch.cat((ids, completion), dim=1)
        trajectories.append((sequence, ids.shape[1], label, score_completion(case, label)))
    return trajectories


def rollout(model, tokenizer, case, args, device, generation, sampled):
    ids = prompt_ids(tokenizer, case, args.chat, device)
    if args.choice_token_ids is not None:
        return choice_rollout(model, ids, case, args, device, sampled)
    prompt_len = ids.shape[1]
    eos_ids = set(generation.eos_token_id if isinstance(generation.eos_token_id, list) else [generation.eos_token_id])
    with torch.no_grad(), tensor_autocast(device, args.compute):
        result = model.generate(
            ids,
            attention_mask=torch.ones_like(ids),
            generation_config=generation,
            num_return_sequences=args.group_size if sampled else 1,
            do_sample=sampled,
        )
    trajectories = []
    for sequence in result:
        end = completion_end(sequence, prompt_len, eos_ids, generation.pad_token_id)
        sequence = sequence[:end].unsqueeze(0)
        if end == prompt_len:
            raise RuntimeError(f"Empty generated completion for {case.id}")
        completion = sequence[0, prompt_len:]
        if args.k2_reasoning_close_id is not None:
            completion = k2_final_token_ids(completion, args.k2_reasoning_close_id)
        text = tokenizer.decode(completion, skip_special_tokens=True)
        trajectories.append((sequence, prompt_len, text, score_completion(case, text)))
    return trajectories


def get_stats(model, sequence, prompt_len, device, args):
    with tensor_autocast(device, args.compute):
        result = model(input_ids=sequence, attention_mask=torch.ones_like(sequence), use_cache=False)
    return select_completion_logits(result.logits, sequence, prompt_len, args.choice_token_ids)


def example_summary(case, trajectory):
    ids, prompt_len, text, reward = trajectory
    return {
        "case": case.id,
        "reward": reward,
        "completion_tokens": ids.shape[1] - prompt_len,
        "completion_excerpt": text[:512],
    }


def evaluate(model, tokenizer, cases, generation, args, device):
    rows = [
        example_summary(case, rollout(model, tokenizer, case, args, device, generation, sampled=False)[0])
        for case in cases
    ]
    return {"accuracy": sum(row["reward"] for row in rows) / len(rows), "count": len(rows), "samples": rows}


def weight_probe(model, choice_token_ids=None):
    if choice_token_ids is not None:
        output_weight = model.get_output_embeddings().weight
        token = choice_token_ids[0]
        for name, value in model.named_parameters():
            if value is output_weight and value.requires_grad:
                return f"{name}[{token}]", value[token].reshape(-1)[:2048]
        raise ValueError("No trainable output weight for the sampled action")
    for name, value in reversed(list(model.named_parameters())):
        if value.requires_grad and value.ndim == 2:
            return name, value.reshape(-1)[:2048]
    raise ValueError("No trainable matrix for update verification")


def update_group(model, reference, optimizer, group, advantages, args, device, update_limit):
    with torch.no_grad():
        old = [get_stats(model, seq, start, device, args)[0] for seq, start, _, _ in group]
        refs = (
            [get_stats(reference, seq, start, device, args)[0] for seq, start, _, _ in group]
            if reference is not None else [None] * len(group)
        )
    total_tokens = sum(seq.shape[1] - start for seq, start, _, _ in group)
    update_metrics = []
    for _ in range(update_limit):
        optimizer.zero_grad(set_to_none=True)
        loss_sum = entropy_sum = kl_sum = 0.0
        for (seq, start, _, _), advantage, old_lp, ref_lp in zip(group, advantages, old, refs, strict=True):
            current, log_dist = get_stats(model, seq, start, device, args)
            loss, kl = grpo_terms(current, old_lp, advantage, args.clip, ref_lp, args.beta)
            if not torch.isfinite(loss).all().item():
                raise RuntimeError("Non-finite GRPO loss")
            (loss.sum() / total_tokens).backward()
            loss_sum += loss.detach().sum().item()
            entropy_sum += -(log_dist.detach().exp() * log_dist.detach()).sum().item()
            kl_sum += kl.detach().sum().item()

        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip, error_if_nonfinite=True)
        name, probe = weight_probe(model, args.choice_token_ids)
        before = probe.detach().clone()
        optimizer.step()
        delta = (probe.detach() - before).abs().max().item()
        update_metrics.append({
            "loss_per_target": loss_sum / total_tokens,
            "entropy_nats_per_target": entropy_sum / total_tokens,
            "reference_kl_proxy_per_target": kl_sum / total_tokens if reference is not None else None,
            "grad_norm_before_clipping": grad_norm.item(),
            "weight_probe": name,
            "weight_probe_max_abs_delta": delta,
            "target_tokens": total_tokens,
        })
    return update_metrics


def trainer(args):
    from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

    if not args.model.is_dir():
        raise ValueError("--model must identify a locally verified checkpoint directory")
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(f"Use a fresh output directory: {output}")
    train, heldout = load_cases(args.fixture, args.domain)
    if args.two_choice:
        train = [two_choice_case(case) for case in train]
        heldout = [two_choice_case(case) for case in heldout]
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
    kwargs = {
        "local_files_only": True,
        "trust_remote_code": args.trust_remote_code,
        "attn_implementation": args.attention,
    }
    print(f"Loading policy for {args.checkpoint_id}", file=sys.stderr)
    with contextlib.redirect_stdout(sys.stderr):
        tokenizer = AutoTokenizer.from_pretrained(
            args.model, local_files_only=True, trust_remote_code=args.trust_remote_code,
        )
        model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32, **kwargs).to(device)
    model.eval()
    args.choice_token_ids = get_choice_token_ids(tokenizer, model.config.vocab_size) if args.two_choice else None
    args.k2_reasoning_close_id = None
    if args.k2_final_answer:
        marker = tokenizer.encode(K2_HIGH_REASONING_CLOSE, add_special_tokens=False)
        if len(marker) != 1 or tokenizer.decode(marker) != K2_HIGH_REASONING_CLOSE:
            raise ValueError("The K2 high-effort closing marker must round trip as one token")
        args.k2_reasoning_close_id = marker[0]
    eos_id = model.generation_config.eos_token_id
    if eos_id is None:
        eos_id = tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = eos_id[0] if isinstance(eos_id, list) else eos_id
    if eos_id is None or pad_id is None:
        raise ValueError("A valid EOS and padding policy is required")

    generation = GenerationConfig(max_new_tokens=args.max_new_tokens, temperature=1.0, top_p=1.0, top_k=0,
                           eos_token_id=eos_id, pad_token_id=pad_id, use_cache=True)
    reference = None
    if args.beta > 0 and not args.probe_only:
        reference_model = args.reference or args.model
        if not reference_model.is_dir():
            raise ValueError("--reference must identify a locally verified checkpoint directory")
        with contextlib.redirect_stdout(sys.stderr):
            reference = AutoModelForCausalLM.from_pretrained(reference_model, dtype=torch.float32, **kwargs).to(device)
        reference.eval().requires_grad_(False)
        if reference.config.vocab_size != model.config.vocab_size:
            raise ValueError("Reference and policy must share the token-ID space")
        reference_tokenizer = AutoTokenizer.from_pretrained(
            reference_model, local_files_only=True, trust_remote_code=args.trust_remote_code,
        )
        if reference_tokenizer.get_vocab() != tokenizer.get_vocab():
            raise ValueError("Reference and policy token-ID maps differ")

    output.mkdir(parents=True)
    options = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    write_json(output / "manifest.json", {
        "checkpoint_id": args.checkpoint_id,
        "input_config_sha256": sha256(args.model / "config.json"),
        "reference_checkpoint_id": (args.reference_id or args.checkpoint_id) if args.beta else None,
        "fixture_sha256": sha256(args.fixture),
        "train_ids": [case.id for case in train],
        "heldout_ids": [case.id for case in heldout],
        "options": options,
        "torch_version": torch.__version__,
        "dtype": "float32 parameters; optional BF16 autocast",
        "objective": "completion-only token mean, clipped GRPO and optional sampled k3 reference KL",
        "action_support": dict(zip(CHOICE_LABELS, args.choice_token_ids, strict=True)) if args.two_choice else None,
        "scope": "reduced diagnostic, independent of the original RL360 execution",
    })

    baseline = evaluate(model, tokenizer, heldout, generation, args, device)
    write_json(output / "heldout-before.json", baseline)
    random.Random(args.seed).shuffle(train)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)
    observed_groups = informative_groups = optimizer_updates = changed_probe_updates = 0
    observed_rewards = []
    for case in train[:args.max_groups]:
        observed_groups += 1
        group = rollout(model, tokenizer, case, args, device, generation, sampled=True)
        rewards = torch.tensor([item[3] for item in group], dtype=torch.float32, device=device)
        advantages, spread = group_advantages(rewards)
        informative = spread.item() > 0.0
        informative_groups += int(informative)
        stats = {
            "group": observed_groups,
            "case": case.id,
            "informative": informative,
            "reward_mean": rewards.mean().item(),
            "reward_std_population": spread.item(),
            "samples": [example_summary(case, item) for item in group],
        }
        observed_rewards.extend(rewards.tolist())
        if informative and not args.probe_only:
            remaining = args.max_updates - optimizer_updates
            stats["updates"] = update_group(
                model, reference, optimizer, group, advantages, args, device,
                update_limit=min(remaining, args.updates_per_group),
            )
            optimizer_updates += len(stats["updates"])
            changed_probe_updates += sum(row["weight_probe_max_abs_delta"] > 0 for row in stats["updates"])
        log_event(output / "groups.jsonl", stats)
        print(f"group={observed_groups} case={case.id} varied={informative} updates={optimizer_updates}", flush=True)
        if optimizer_updates >= args.max_updates:
            break

    summary = {
        "status": "updated" if optimizer_updates else "probe_only" if args.probe_only else "no_informative_groups",
        "groups_observed": observed_groups,
        "groups_informative": informative_groups,
        "optimizer_updates": optimizer_updates,
        "updates_with_nonzero_weight_probe_delta": changed_probe_updates,
        "train_sample_reward_mean": sum(observed_rewards) / len(observed_rewards),
        "heldout_before": baseline["accuracy"],
        "heldout_after": None,
        "saved_checkpoint": None,
    }
    if optimizer_updates:
        checkpoint = output / "checkpoint"
        model.save_pretrained(checkpoint, safe_serialization=True)
        tokenizer.save_pretrained(checkpoint)
        after = evaluate(model, tokenizer, heldout, generation, args, device)
        write_json(output / "heldout-after.json", after)
        summary.update(heldout_after=after["accuracy"], saved_checkpoint="checkpoint")
    write_json(output / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, allow_nan=False))


def self_test():
    advantages, spread = group_advantages(torch.tensor([1., 0., 1., 0.]))
    assert spread.item() == .5
    assert advantages.tolist() == [1., -1., 1., -1.]
    zero, spread = group_advantages(torch.ones(4))
    assert spread.item() == 0 and torch.equal(zero, torch.zeros(4))

    logits = torch.zeros((1, 4, 5), requires_grad=True)
    sequence = torch.tensor([[0, 1, 2, 3]])
    current, _ = select_completion_logits(logits, sequence, prompt_tokens=2)
    assert current.shape == (2,)
    ref = current.detach() - .2
    losses, kl = grpo_terms(current, current.detach(), advantages[0], .2, ref, .001)
    assert (kl > 0).all()
    losses.mean().backward()
    assert logits.grad[0, 1, 2] < 0 and logits.grad[0, 2, 3] < 0
    assert logits.grad[0, 0].abs().sum() == 0 and logits.grad[0, -1].abs().sum() == 0
    assert ref.grad is None
    negative = torch.tensor([-0.5], requires_grad=True)
    negative_loss, _ = grpo_terms(negative, negative.detach(), torch.tensor(-1.), .2)
    negative_loss.backward()
    assert negative.grad.item() > 0
    clipped, _ = grpo_terms(torch.tensor([math.log(2.0)]), torch.zeros(1), torch.tensor(1.), .2)
    assert torch.allclose(clipped, torch.tensor([-1.2]))
    assert completion_end(torch.tensor([4, 1, 2, 3, 0, 0]), 2, {3}, 0) == 4
    assert k2_final_token_ids(torch.tensor([3, 7, 4, 8]), 7).tolist() == [4, 8]
    assert k2_final_token_ids(torch.tensor([3, 4, 8]), 7).numel() == 0
    integer = Case("example", "prompt", "3", "integer")
    assert score_completion(integer, "First attempt 8\nFinal: 3") == 1
    assert score_completion(integer, r"Reasoning mentions 3. \boxed{4}") == 0
    for domain in ("math", "if", "stem", "code-format"):
        load_cases(FIXTURE, domain)

    class TinyPolicy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.head = torch.nn.Linear(5, 5, bias=False)
            torch.nn.init.zeros_(self.head.weight)

        def get_output_embeddings(self):
            return self.head

        def forward(self, input_ids, attention_mask, use_cache):
            return SimpleNamespace(logits=self.head(F.one_hot(input_ids, num_classes=5).float()))

    policy = TinyPolicy()
    teacher = TinyPolicy().eval().requires_grad_(False)
    optimizer = torch.optim.AdamW(policy.parameters(), lr=0.01, weight_decay=0.0)
    group = [(sequence, 2, "correct", 1.0), (torch.tensor([[0, 1, 4, 4]]), 2, "wrong", 0.0)]
    settings = SimpleNamespace(compute="fp32", clip=0.2, beta=0.001, grad_clip=1.0, choice_token_ids=None)
    records = update_group(
        policy, teacher, optimizer, group, torch.tensor([1.0, -1.0]),
        settings, torch.device("cpu"), update_limit=2,
    )
    assert len(records) == 2
    assert all(row["target_tokens"] == 4 and row["weight_probe_max_abs_delta"] > 0 for row in records)
    assert records[0]["reference_kl_proxy_per_target"] == 0.0
    assert records[1]["reference_kl_proxy_per_target"] > 0.0
    assert teacher.head.weight.grad is None and torch.count_nonzero(teacher.head.weight) == 0

    math_case = Case("math-unit-01", "What is one plus two?" + OPEN_MATH_SUFFIX, "3", "integer")
    choice = two_choice_case(math_case)
    assert choice == two_choice_case(math_case) and choice.id == math_case.id
    expected_order = ("A. 3", "B. 4") if choice.expected == "A" else ("A. 4", "B. 3")
    assert all(option in choice.prompt for option in expected_order) and OPEN_MATH_SUFFIX not in choice.prompt
    assert sum(score_completion(choice, label) for label in CHOICE_LABELS) == 1

    settings.choice_token_ids = [3, 4]
    settings.group_size = 4
    choice_policy = TinyPolicy()
    choice_optimizer = torch.optim.AdamW(choice_policy.parameters(), lr=0.01, weight_decay=0.0)
    with torch.no_grad():
        choice_policy.head.weight[2, 1] = 20.0
    ids = torch.tensor([[0, 1]])
    greedy = choice_rollout(choice_policy, ids, choice, settings, torch.device("cpu"), sampled=False)
    assert greedy[0][0].tolist() == [[0, 1, 3]]
    assert greedy[0][2:] == ("A", float(choice.expected == "A"))
    sampled = choice_rollout(choice_policy, ids, choice, settings, torch.device("cpu"), sampled=True)
    assert len(sampled) == 4 and all(item[0].shape == (1, 3) and item[2] in CHOICE_LABELS for item in sampled)
    selected, distribution = get_stats(choice_policy, greedy[0][0], 2, torch.device("cpu"), settings)
    assert distribution.shape == (1, 2) and torch.allclose(selected, torch.tensor([-math.log(2.0)]))
    wrong_tokens = torch.tensor([[0, 1, 4]])
    group = [(greedy[0][0], 2, "A", float(choice.expected == "A")),
             (wrong_tokens, 2, "B", float(choice.expected == "B"))]
    choice_advantage, _ = group_advantages(torch.tensor([item[3] for item in group]))
    updates = update_group(choice_policy, teacher, choice_optimizer, group, choice_advantage,
                           settings, torch.device("cpu"), update_limit=2)
    assert updates[0]["reference_kl_proxy_per_target"] == 0.0
    assert updates[1]["reference_kl_proxy_per_target"] > 0.0
    assert all(item["target_tokens"] == 2 and item["weight_probe"] == "head.weight[3]"
               and item["weight_probe_max_abs_delta"] > 0 for item in updates)
    assert choice_policy.head.weight[2, 1].item() == 20.0
    print("PASS: group variance, clipping, completion masking, reward, frozen reference and two-choice support")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--model", type=Path)
    parser.add_argument("--checkpoint-id")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--fixture", type=Path, default=FIXTURE)
    parser.add_argument("--domain", choices=("math", "if", "stem", "code-format"), default="math")
    parser.add_argument("--two-choice", action="store_true",
                        help="Math diagnostic that samples exactly one token restricted to A and B.")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--compute", choices=("bf16", "fp32"), default="bf16")
    parser.add_argument("--attention", default="sdpa")
    parser.add_argument("--chat", action="store_true")
    parser.add_argument("--k2-final-answer", action="store_true",
                        help="Score only tokens after the K2 Horizon high-effort reasoning delimiter.")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--probe-only", action="store_true")
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--reference-id")
    parser.add_argument("--beta", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--max-groups", type=int, default=8)
    parser.add_argument("--max-updates", type=int, default=4)
    parser.add_argument("--group-size", type=int, default=4)
    parser.add_argument("--updates-per-group", type=int, default=2)
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--lr", type=float, default=5e-6)
    parser.add_argument("--clip", type=float, default=.2)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    if not (args.model and args.output and args.checkpoint_id):
        parser.error("--model, --output and --checkpoint-id are required")
    if args.two_choice:
        if args.domain != "math":
            parser.error("--two-choice requires --domain math")
        args.max_new_tokens = 1
    if args.k2_final_answer and (not args.chat or args.two_choice):
        parser.error("--k2-final-answer requires open-response chat")
    if args.group_size < 2 or min(args.max_groups, args.max_updates, args.updates_per_group, args.max_new_tokens) < 1:
        parser.error("Group size must be at least two; limits and update counts must be positive")
    if not (math.isfinite(args.beta) and args.beta >= 0 and 0 < args.clip < 1 and args.lr > 0 and args.grad_clip > 0):
        parser.error("Invalid KL, clip, learning-rate or gradient-clip settings")
    if args.reference_id and not args.reference:
        parser.error("--reference-id requires --reference")
    if args.reference and (not args.reference_id or args.beta == 0):
        parser.error("An explicit reference requires --reference-id and --beta > 0")
    trainer(args)


if __name__ == "__main__":
    main()
