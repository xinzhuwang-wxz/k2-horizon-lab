#!/usr/bin/env python3
"""Run a reduced K2 0.9B multi-teacher on-policy distillation diagnostic."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path
import shutil
import time

import torch
from torch.nn import functional as F

DOMAINS = ("math_code", "instruction", "stem")
DEFAULT_PROMPTS = Path(__file__).with_name("stages-mopd") / "prompts.json"


def response_log_probs(logits, token_ids, prompt_length):
    if logits.ndim != 3 or token_ids.shape != logits.shape[:2] or token_ids.shape[0] != 1:
        raise ValueError("Expected unpadded [1, time] token IDs and [1, time, vocab] logits")
    if not 0 < prompt_length < token_ids.shape[1]:
        raise ValueError("Expected a nonempty prompt and at least one response token")
    log_probs = F.log_softmax(logits[0, prompt_length - 1 : -1], dim=-1, dtype=torch.float32)
    response_ids = token_ids[0, prompt_length:]
    selected = log_probs.gather(dim=-1, index=response_ids.unsqueeze(-1)).squeeze(-1)
    return log_probs, selected


def reverse_kl(student_log_probs, target_log_probs):
    target_log_probs = target_log_probs.detach()
    return (student_log_probs.exp() * (student_log_probs - target_log_probs)).sum(dim=-1).mean()


def sampled_opd(student_selected, teacher_selected):
    # The sampled action remains fixed during differentiation. This detached
    # reward is the immediate reverse-KL score-function signal at that prefix.
    reward = teacher_selected.detach() - student_selected.detach()
    return -(reward * student_selected).mean(), reward


@torch.no_grad()
def frozen_response_log_probs(model, token_ids, prompt_length):
    return response_log_probs(model(input_ids=token_ids, use_cache=False).logits, token_ids, prompt_length)


def load_prompts(path):
    content = path.read_bytes()
    data = json.loads(content)
    groups = defaultdict(list)
    ids = set()
    for split in ("train", "heldout"):
        for row in data[split]:
            if row["domain"] not in DOMAINS or not row["id"] or not row["prompt"].strip():
                raise ValueError(f"Invalid prompt row: {row}")
            if row["id"] in ids:
                raise ValueError(f"Duplicate prompt id: {row['id']}")
            ids.add(row["id"])
            if split == "train":
                groups[row["domain"]].append(row)
    if set(groups) != set(DOMAINS) or {r["domain"] for r in data["heldout"]} != set(DOMAINS):
        raise ValueError("Each split must cover all three known teacher domains")
    return data["heldout"], groups, sha256(content).hexdigest()


def load_model(path, device, dtype, *, frozen):
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(
        path, local_files_only=True, trust_remote_code=True, use_safetensors=True,
        dtype=dtype, attn_implementation="eager", device_map={"": str(device)},
    )
    model.eval()
    if frozen:
        model.requires_grad_(False)
    return model


def prompt_tokens(tokenizer, prompt, device):
    rendered = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}], tokenize=False,
        add_generation_prompt=True, reasoning_effort="low",
    )
    return tokenizer(rendered, return_tensors="pt", add_special_tokens=False).input_ids.to(device)


@torch.no_grad()
def rollout(model, input_ids, max_new_tokens, seed, eos_token_id):
    from transformers import GenerationConfig

    # Use explicitly unwarped sampling so the loss scores the distribution
    # that sampled a response token at each step.
    torch.manual_seed(seed)
    config = GenerationConfig(
        do_sample=True, temperature=1.0, top_p=1.0, top_k=0,
        max_new_tokens=max_new_tokens, eos_token_id=eos_token_id,
        pad_token_id=eos_token_id, use_cache=True,
    )
    result = model.generate(
        input_ids=input_ids, attention_mask=torch.ones_like(input_ids), generation_config=config,
    )
    if result.shape[1] <= input_ids.shape[1] or not torch.equal(result[:, :input_ids.shape[1]], input_ids):
        raise RuntimeError("Generation returned no continuation or changed the prompt prefix")
    return result


@torch.no_grad()
def make_controls(reference, fixtures, tokenizer, device, max_new_tokens, seed):
    controls = []
    for index, row in enumerate(fixtures):
        prompt = prompt_tokens(tokenizer, row["prompt"], device)
        response_seed = seed + index
        token_ids = rollout(reference, prompt, max_new_tokens, response_seed, tokenizer.eos_token_id)
        controls.append((row, response_seed, prompt.shape[1], token_ids))
    return controls


@torch.no_grad()
def measure_matched(student, models, controls):
    rows = []
    reference = models["reference"]
    for row, seed, prompt_length, token_ids in controls:
        ref_log_probs, _ = frozen_response_log_probs(reference, token_ids, prompt_length)
        student_log_probs, _ = frozen_response_log_probs(student, token_ids, prompt_length)
        teacher_log_probs, _ = frozen_response_log_probs(models[row["domain"]], token_ids, prompt_length)
        rows.append({
            "id": row["id"], "domain": row["domain"], "seed": seed,
            "prompt_tokens": prompt_length,
            "response_ids": token_ids[0, prompt_length:].tolist(),
            "student_to_teacher_kl": reverse_kl(student_log_probs, teacher_log_probs).item(),
            "reference_to_teacher_kl": reverse_kl(ref_log_probs, teacher_log_probs).item(),
            "student_to_reference_kl": reverse_kl(student_log_probs, ref_log_probs).item(),
        })
    return rows


def train_step(student, models, optimizer, questions, tokenizer, device, args, step):
    optimizer.zero_grad(set_to_none=True)
    examples = []
    for index, row in enumerate(questions):
        prompt = prompt_tokens(tokenizer, row["prompt"], device)
        prompt_length = prompt.shape[1]
        seed = args.seed + (step - 1) * len(DOMAINS) + index
        token_ids = rollout(student, prompt, args.max_new_tokens, seed, tokenizer.eos_token_id)
        student_log_probs, student_selected = response_log_probs(
            student(input_ids=token_ids, use_cache=False).logits, token_ids, prompt_length,
        )
        teacher_log_probs, teacher_selected = frozen_response_log_probs(
            models[row["domain"]], token_ids, prompt_length,
        )
        reference_log_probs, _ = frozen_response_log_probs(
            models["reference"], token_ids, prompt_length,
        )
        opd, reward = sampled_opd(student_selected, teacher_selected)
        ref_kl = reverse_kl(student_log_probs, reference_log_probs)
        loss = 0.1 * opd + 0.01 * ref_kl
        if not torch.isfinite(loss).item():
            raise RuntimeError(f"Non-finite loss in {row['id']} at step {step}")
        (loss / len(questions)).backward()
        with torch.no_grad():
            teacher_kl = reverse_kl(student_log_probs, teacher_log_probs)
        examples.append({
            "id": row["id"], "domain": row["domain"], "seed": seed,
            "prompt_tokens": prompt_length, "response_tokens": reward.numel(),
            "response_ids": token_ids[0, prompt_length:].tolist(),
            "sampled_student_log_probs": student_selected.detach().tolist(),
            "sampled_teacher_log_probs": teacher_selected.tolist(),
            "sampled_log_ratio_reward": reward.tolist(),
            "score_function_surrogate": opd.item(), "student_to_teacher_kl": teacher_kl.item(),
            "student_to_reference_kl": ref_kl.item(), "combined_surrogate": loss.item(),
        })
        del student_log_probs, student_selected, teacher_log_probs, reference_log_probs, loss
    grad_norm = torch.nn.utils.clip_grad_norm_(student.parameters(), max_norm=1.0, error_if_nonfinite=True)
    optimizer.step()
    return {"step": step, "grad_norm_before_clip": grad_norm.item(), "samples": examples}


@torch.no_grad()
def measure_parameter_update(student, reference):
    counts = 0
    total = 0
    max_abs = 0.0
    for (name, param), (ref_name, baseline) in zip(
        student.named_parameters(), reference.named_parameters(), strict=True,
    ):
        if name != ref_name or param.shape != baseline.shape:
            raise ValueError("Student and initial reference have different parameter layouts")
        delta = param.detach() - baseline
        counts += delta.count_nonzero().item()
        total += delta.numel()
        max_abs = max(max_abs, delta.abs().max().item())
    return {"changed_parameters": counts, "total_parameters": total, "max_absolute_change": max_abs}


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def train(args):
    from transformers import AutoTokenizer, __version__ as transformers_version

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested without an available CUDA device")
    heldout, groups, prompts_hash = load_prompts(args.prompts)
    paths = {
        "reference": args.student.resolve(strict=True),
        "math_code": args.code2.resolve(strict=True),
        "instruction": args.if_teacher.resolve(strict=True),
        "stem": args.stem.resolve(strict=True),
    }
    if len(set(paths.values())) != len(paths):
        raise ValueError("Use distinct student, Code2, IF and STEM checkpoint directories")
    for path in paths.values():
        if not (path / "config.json").is_file():
            raise ValueError(f"Missing local model configuration: {path}")
    tokenizer = AutoTokenizer.from_pretrained(paths["reference"], local_files_only=True, trust_remote_code=True)
    if not tokenizer.chat_template or tokenizer.eos_token_id is None:
        raise ValueError("The student tokenizer must define a chat template and EOS id")
    student_vocab = tokenizer.get_vocab()
    for name in DOMAINS:
        candidate = AutoTokenizer.from_pretrained(paths[name], local_files_only=True, trust_remote_code=True)
        if candidate.get_vocab() != student_vocab:
            raise ValueError(f"Student and {name} have different token-to-id mappings")
    args.output.mkdir(parents=True, exist_ok=False)
    args.output = args.output.resolve()
    write_json(args.output / "run-config.json", {
        "checkpoint_inputs": {
            key: {"directory": str(path), "config_sha256": sha256((path / "config.json").read_bytes()).hexdigest()}
            for key, path in paths.items()
        },
        "script_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
        "seed": args.seed, "heldout_seed": args.seed + 100000,
        "steps": args.steps, "max_new_tokens": args.max_new_tokens, "learning_rate": args.learning_rate,
        "opd_weight": 0.1, "reference_reverse_kl_weight": 0.01,
        "prompt_file_sha256": prompts_hash, "rollout_temperature": 1.0, "rollout_top_p": 1.0,
        "rollout_top_k": 0, "model_dtype": "float32", "device": str(device),
        "torch_version": torch.__version__, "transformers_version": transformers_version,
        "optimizer": "AdamW standard defaults, weight_decay 0",
    })
    model = load_model(paths["reference"], device, torch.float32, frozen=False)
    models = {
        name: load_model(path, device, torch.float32, frozen=True) for name, path in paths.items()
    }
    for candidate in (model, *models.values()):
        if candidate.config.vocab_size != len(student_vocab):
            raise ValueError("Model vocabulary size differs from shared tokenizer mapping")
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=0.0)
    controls = make_controls(
        models["reference"], heldout, tokenizer, device, args.max_new_tokens, args.seed + 100000,
    )
    before = measure_matched(model, models, controls)
    write_json(args.output / "heldout-before.json", before)
    training_started = time.perf_counter()
    with (args.output / "training.jsonl").open("w", encoding="utf-8", buffering=1) as log:
        for step in range(1, args.steps + 1):
            questions = [groups[domain][(step - 1) % len(groups[domain])] for domain in DOMAINS]
            result = train_step(model, models, optimizer, questions, tokenizer, device, args, step)
            print(json.dumps(result, allow_nan=False), file=log, flush=True)
            print(f"Step {step}: pre-clipping grad norm {result['grad_norm_before_clip']:.6f}", flush=True)
    training_seconds = time.perf_counter() - training_started
    after = measure_matched(model, models, controls)
    parameter_update = measure_parameter_update(model, models["reference"])
    write_json(args.output / "heldout-after.json", after)
    checkpoint = args.output / "checkpoint"
    model.save_pretrained(checkpoint, safe_serialization=True)
    tokenizer.save_pretrained(checkpoint)
    for license_file in paths["reference"].glob("LICENSE*"):
        if license_file.is_file():
            shutil.copy2(license_file, checkpoint / license_file.name)
    write_json(args.output / "result.json", {
        "steps_completed": args.steps, "checkpoint": str(checkpoint),
        "training_wall_seconds": training_seconds, "parameter_update": parameter_update,
        "max_memory_allocated_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
        "heldout_teacher_kl_before": [r["student_to_teacher_kl"] for r in before],
        "heldout_teacher_kl_after": [r["student_to_teacher_kl"] for r in after],
        "heldout_reference_kl_after": [r["student_to_reference_kl"] for r in after],
    })


def self_test():
    # Two possible continuations, injected as literals rather than computed by
    # the model being tested. Teacher P=(.8,.2), student P=(.5,.5).
    teacher = torch.nn.Embedding.from_pretrained(
        torch.log(torch.tensor([[0.8, 0.2]] * 4)), freeze=True,
    )
    teacher_before = teacher.weight.detach().clone()
    student = torch.nn.Parameter(torch.zeros(1, 4, 2))
    optimizer = torch.optim.SGD([student], lr=0.25)
    token_ids = torch.tensor([[1, 0, 1, 0]])
    prompt_length = 2
    dist, selected = response_log_probs(student, token_ids, prompt_length)
    tdist, teached = response_log_probs(teacher(torch.tensor([[0, 1, 2, 3]])), token_ids, prompt_length)
    assert selected.shape == (2,) and selected.tolist() == [selected[0].item()] * 2
    expected_rewards = torch.log(torch.tensor([0.4, 1.6]))
    loss, reward = sampled_opd(selected, teached)
    assert torch.allclose(expected_rewards, reward, atol=1e-7)
    assert not reward.requires_grad
    assert torch.allclose(reverse_kl(dist, tdist), torch.tensor(0.22314355), atol=1e-7)
    assert reverse_kl(dist, dist).item() == 0.0
    loss.backward()
    assert torch.count_nonzero(student.grad[0, [0, 3]]) == 0
    assert student.grad[0, 1, 1] > 0 and student.grad[0, 2, 0] < 0
    assert teacher.weight.grad is None
    optimizer.step()
    assert torch.equal(teacher_before, teacher.weight)
    _, updated = response_log_probs(student, token_ids, prompt_length)
    assert updated[0].exp() < 0.5 and updated[1].exp() > 0.5
    print(json.dumps({
        "self_test": "passed", "expected_log_ratios": expected_rewards.tolist(),
        "response_prediction_positions": [1, 2], "no_gradient_positions": [0, 3],
        "negative_reward_action_probability_after": updated[0].exp().item(),
        "positive_reward_action_probability_after": updated[1].exp().item(),
        "teacher_unchanged": True,
    }, allow_nan=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--student", type=Path)
    parser.add_argument("--code2", type=Path)
    parser.add_argument("--if-teacher", type=Path)
    parser.add_argument("--stem", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--prompts", type=Path, default=DEFAULT_PROMPTS)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-new-tokens", type=int, default=24)
    parser.add_argument("--learning-rate", type=float, default=1e-7)
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    if any(value is None for value in (args.student, args.code2, args.if_teacher, args.stem, args.output)):
        parser.error("a diagnostic run requires --student --code2 --if-teacher --stem --output")
    if args.steps < 1 or args.max_new_tokens < 1 or not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("--steps, --max-new-tokens and --learning-rate must be positive")
    train(args)


if __name__ == "__main__":
    main()
