# 单卡 GRPO 后训练探针

## 这一步验证什么

上游 0.9B 模型卡把 Math2a 和 Math2b 分为两段。前一段从 Code1 起步且关闭 reference KL，后一段延续 Math2a 并使用 0.001 的 reference KL。公开 RL360 提供的 `coding-overfit32.sbatch` 要求 Slurm、Ray、隔离 verifier 及成对的 HF 与 Megatron 检查点。公开配置的存在不足以证明可以用这台双 GPU 实例原样启动 0.9B 阶段。这里先用已验证的本地 HF 检查点测试同题组内奖励、completion log probability、梯度和落盘链路，并记录与公开规模和数据的差异。 [0.9B 模型卡](https://huggingface.co/IFM/K2-Horizon-0.9B/blob/6b4f28e81b8a77c8b44465a93a452eea198d4ceb/README.md#L143-L153) · [固定版 RL360 资源与运行入口](https://github.com/ifm-ai/RL360/blob/72fb16a335f20a811c3a3067eb5f578b1bb59388/recipes/README.md#L110-L152)

探针对每道题从当前策略采样四次。如果答案全对或全错，组内奖励方差都是零，因此该组没有相对排序信号。脚本会记录这两种情况，并跳过该组的 optimizer step。随机初始化短训后权重可能在所有小题上输出零分。这样的结果能检验采样和评分通路，只有出现有差别的组才能检验 GRPO 更新。可另从经校验的官方专家快照起跑作阳性对照，通过不同的 checkpoint ID 和实验目录保留来源。

## 运行顺序

依赖为已经验证的 PyTorch 和 Transformers 环境。自检只运行 CPU 张量，不加载模型。

```bash
python scripts/stages-run-grpo.py --self-test
```

先用由本项目 0.9B 预训练链导出的真实本地目录观察奖励。下列变量均应先替换成相应运行的实际路径和 ID。将 `CUDA_VISIBLE_DEVICES` 设为已分配给本次实验的卡。索引隔离后进程中的第一张卡显示为 `cuda:0`。

```bash
CUDA_VISIBLE_DEVICES="${GRPO_GPU:?}" python scripts/stages-run-grpo.py \
  --model "${PROJECT_BASE_CHECKPOINT:?}" \
  --checkpoint-id "${PROJECT_BASE_ID:?}" \
  --output "${GRPO_OUTPUT_ROOT:?}/base-signal" \
  --trust-remote-code --domain math --probe-only
```

`--trust-remote-code` 只为本地已审查的 K2 模型源码启用，不联网取模型。基础模型用 completion。若改用兼容且验证过 chat template 的发布权重，另开实验路径并添加 `--chat`。同一个配对实验应固定 prompt 序列化方式。

信号存在时分别从同一个初始检查点运行 `--beta 0` 和 `--beta .001`。控制 seed、题目、组大小、生成上限和最多更新数。随着 Actor 权重变化，两臂的在线采样会分叉。汇报真实输出组数与监督位置数，并用同一个固定贪婪解码评估口径比较前后。

```bash
for beta in 0 .001; do
  CUDA_VISIBLE_DEVICES="${GRPO_GPU:?}" python scripts/stages-run-grpo.py \
    --model "${PROJECT_BASE_CHECKPOINT:?}" \
    --checkpoint-id "${PROJECT_BASE_ID:?}" \
    --output "${GRPO_OUTPUT_ROOT:?}/math-beta-${beta}" \
    --trust-remote-code --domain math --seed 19 --beta "$beta" \
    --group-size 4 --max-groups 8 --max-updates 4 --updates-per-group 2
done
```

默认用起跑快照建立一份 frozen reference，只有 `beta > 0` 时加载。若希望用同一份独立参考，传入 `--reference LOCAL_PATH --reference-id ARTIFACT_ID`，脚本验证词表大小与整个 token→ID 映射一致。配对 A/B 和沿 Math2a→Math2b 顺序延续是两个可不同起点的实验。接受顺序延续时，将上一步实际生成的 `checkpoint/` 明确作为下一次 `--model`，并记录优化器重新创建这一区别。

夹具由本项目编写，包含 `math`、`if`、`stem`、`code-format` 四个域，各自含固定的 `train` 与 `heldout`。整数题按最后一个明确的 `Final: n` 或 boxed 整数评分，并允许只有整数的输出。精确指令与格式题仅匹配去掉首尾空白后的整个响应。 `code-format` 只比较 JSON 字符串，覆盖格式指令的奖励链路。公开 Code1/2 阶段的可执行代码奖励仍需上游的隔离执行环境。训练中不执行模型输出。

## 开放算术奖励没有方差时

可以另开一轮 `--domain math --two-choice` 诊断。它保留原有训练与留出题号，将每题转为正确整数和相邻错误整数（正确值加一）的二选一。题号的 SHA-256 首字节奇偶决定正确答案放在 A 还是 B。脚本在训练前校验两个标签各对应一个不同的普通 token。

```bash
CUDA_VISIBLE_DEVICES="${GRPO_GPU:?}" python scripts/stages-run-grpo.py \
  --model "${PROJECT_BASE_CHECKPOINT:?}" \
  --checkpoint-id "${PROJECT_BASE_ID:?}" \
  --output "${GRPO_OUTPUT_ROOT:?}/math-choice" \
  --trust-remote-code --domain math --two-choice \
  --group-size 4 --max-groups 3 --max-updates 2
```

每条轨迹只采样一个标签。模型在 prompt 末尾分别给出两个标签的 logit，softmax 只在这两个动作上归一，再按归一化概率采样。只有选中正确整数时才得到 1 分。重算旧策略、当前策略和参考策略的 log probability 时也使用同一支持集，因此策略比率和参考 KL 都以条件化的 A/B 分布为准。留出题使用同样的两个动作做贪婪选择。 `manifest.json` 记录动作标签与 token ID、实际生成上限及固定题目划分。这个诊断可以检验有差别的奖励能否驱动更新，结果只覆盖受限选择任务，与开放回答成绩分开记录。

## 一组样本怎样产生梯度

设同题四条响应的奖励为 `[1, 0, 1, 0]`。均值是 0.5，按本探针的总体标准差计算得到 0.5，归一化优势为 `[+1, −1, +1, −1]`。Replay 评分时只选中 completion 的目标 token：

```python
logits = logits[0, prompt_tokens - 1:-1].float()
target = sequence[0, prompt_tokens:]
log_dist = F.log_softmax(logits, dim=-1)
selected = log_dist.gather(-1, target.unsqueeze(-1)).squeeze(-1)
```

1. 每个位置预测下一 token，因此从最后一个 prompt 位置取起，并跳过末行无目标的 logits。
2. 将 completion 自身对齐成监督 target。真实 EOS 保留，EOS 后已经在 rollout 裁掉的 padding 不参与训练。
3. 在词表轴做 FP32 log softmax，得到每个可选 token 的 log probability。
4. 用真实采样 token 的 ID 选出每个 completion 位置的 log probability。该数组比原始序列少了所有 prompt 的梯度位置。

每组 rollout 后先保存当前策略对所采样序列的 old log probability。轨迹内每个 token 的比率是 `exp(当前值 − old 值)`。例如正优势为 1、比率为 2、裁剪阈值为 0.2 时，原始目标为 2，裁剪后为 1.2，选择较小者并取负得到 −1.2。DPO 风格的成对偏好没有加入这项计算。可选的 reference 项是单个采样 token 的 k3 代理。令 `d = logπ_ref − logπ`，则该项为 `expm1(d) − d`，在两者相同时为 0。每次更新以本组真实 completion 位置总数归一。组内标准差这里用总体公式与下限保护，公开 RL360 固定代码调用默认 `std` 并加 `1e-6`，这一实验口径差异应保留。 [固定版 RL360 奖励归一化入口](https://github.com/ifm-ai/RL360/blob/72fb16a335f20a811c3a3067eb5f578b1bb59388/components/miles/miles/ray/rollout.py#L749-L774)

## 读取证据

`manifest.json` 固定输入配置和夹具哈希、reference ID、解码、学习率与实际组规模。 `groups.jsonl` 保留每组奖励和输出节选，实际更新另带 loss、生成状态熵、KL 代理、裁剪前梯度范数、目标 token 数和一个具体权重切片的变化。 `summary.json` 报告观察到的组、可更新组、更新次数和固定 held-out 结果。

某一轮全部奖励相同，先核对原始输出和停止原因，尤其是模型是否在给出答案前抵达生成上限。改变预算或评分规则应另开一个明确版本。 `heldout-after.json` 与 `checkpoint/` 仅在发生更新时生成。检查点可用于下一轮 HF 初始化，未保存 AdamW 状态，因此再次运行会重建优化器。小夹具上的差异只应用于定位问题和检验机制，不能用于复述模型卡的官方分数。
