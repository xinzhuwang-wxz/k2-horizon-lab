# Eval360 单卡评估

评估先用固定的 12 道整数应用题验证端到端链路。题目由本项目编写，每题同时保留 completion 和 chat 两种输入。Eval360 给每题保留唯一 ID、原始 generation、终止原因和 math-verify 评分。这个检查用于验证服务与评分接通，也用于基线和增强在同一输入协议下对照。12 道题的结果无法代表通用推理能力。

## 运行

按 [Eval360 安装说明](https://github.com/ifm-ai/Eval360/blob/30e14ec1d4127dcaf8e07317968c7aee3d313601/README.md#installation) 为锁定源码安装 Python 3.14 环境。启动 SGLang 时为各 checkpoint 设置稳定的 `--served-model-name`，再用 `GET /v1/models` 核对。可将只监听回环地址的服务通过现有 SSH 转发交给本机的 Eval360。锁定版 Eval360 会把模型注册字段写入日志。此入口使用回环服务的占位认证值 `EMPTY`，适用于直接本机访问或经 SSH 转发访问。

```sh
uv venv --python 3.14 .local/eval360
uv pip install --python .local/eval360/bin/python -e upstream/Eval360
python3 scripts/run_eval360.py \
  --eval360 .local/eval360/bin/eval360 \
  --base-url http://127.0.0.1:30000/v1 \
  --mode base --model k2-baseline --checkpoint CHECKPOINT_SHA \
  --output runs/eval/baseline
```

用 `--mode chat` 回放发布权重的模型模板，传入 `reasoning_effort=high`。两种模式都以 temperature 0、top_p 1、768 输出 token、每题生成一次执行。对直接由基线分出的增强沿用同一请求模式、token 上限和并发。发布权重的原生 chat 回放与预训练基线的 completion 自检会看到不同的 prompt 渲染方式。

`--prepare-only` 保留输入和配置，便于在服务开跑前核对。结果目录包括 `protocol.json`、题目与配置、Eval360 的逐题 generations/grades、scores、scheduler 日志和复核样本数的 `summary.json`。汇总同时给出上游评分、截断数及排除截断后仍正确的题目数。对同一 checkpoint 使用相同参数可续跑。更换 checkpoint 或评估协议时使用独立目录。

已结束的原生短评估和 HTTP 探针已归档到新 AutoDL 持久盘。需要重算时，先按回执核对压缩包 SHA-256，再读取对应运行目录中的逐题文件和评分结果。 [原始产物归档清单](reading/evidence/blackwell-eval-archives.json)

## 官方分数的复现条件

0.9B 附录记录其 AIME、代码和指令遵循使用训练评估路径与 SGLang rollout，GPQA-Diamond 使用 Eval360-V2 的 `f5081bf`。本项目锁定的公开 Eval360 是 `30e14ec1d4127dcaf8e07317968c7aee3d313601`，公开数据模板中部分 URI 使用占位符。要回放官方分数，仍需核对原始样本、prompt、重复次数、截断处理、推理运行环境和评分脚本。 [0.9B 技术附录](https://huggingface.co/IFM/K2-Horizon-0.9B/blob/main/APPENDIX.md#evaluation) · [公开 AIME 模板](https://github.com/ifm-ai/Eval360/blob/30e14ec1d4127dcaf8e07317968c7aee3d313601/data_zoo/aime-2025.yaml)

对已固定版本的 benchmark，`--dataset-config /absolute/path/task.yaml` 可让同一入口运行实际的 Eval360 任务。该模式默认使用 temperature 0.6、top_p 0.95 和 32,768 输出 token，chat 模式会传入高推理强度。任务配置的生成设置可能覆盖这些默认值。使用前锁定数据 revision 和样本清单，核对评估协议后再解释与官方数字的差异。 [官方模型卡生成建议](https://huggingface.co/IFM/K2-Horizon-0.9B#best-practices)

## 公开 AIME 2025 替代协议

从固定快照取得 `aime2025-I.jsonl` 和 `aime2025-II.jsonl`。准备脚本校验两个来源摘要，保留题目顺序，给每题追加相同的整数答案指令。第 II 场第 5 题的来源答案带角度符号，评分真值统一为整数 `336`。准备出的 30 行数据与本次实跑的输入逐字节一致。 [固定数据快照](https://huggingface.co/datasets/opencompass/AIME2025/tree/a6ad95f611d72cf628a80b58bd0432ef6638f958) · [运行协议](reading/evidence/blackwell-official-aime-native-protocol.json)

发布模型卡的 AIME 2025 成绩是 41.7。本轮使用公开题源、每题生成一次和独立的 Eval360 任务模板。原始评估的题干模板、重复次数和聚合口径需要进一步对齐。 [发布模型卡](https://huggingface.co/IFM/K2-Horizon-0.9B/blob/6b4f28e81b8a77c8b44465a93a452eea198d4ceb/README.md#L45)

```sh
python3 scripts/prepare-aime2025.py aime2025-I.jsonl aime2025-II.jsonl runs/eval/aime2025-data
NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost \
  python3 scripts/run_eval360.py \
    --eval360 .local/eval360/bin/eval360 --base-url http://127.0.0.1:30100/v1 \
    --model k2-official --mode chat --checkpoint 6b4f28e81b8a77c8b44465a93a452eea198d4ceb \
    --dataset-config runs/eval/aime2025-data/task.yaml \
    --output runs/eval/aime2025-official --max-tokens 32768 --parallelism 4
```

原生服务的上下文设为 40,960，模型、输入模板、输出上限和并发见回执。用同一模型和配置重跑时沿用原输出目录，Eval360 可读取已保存的逐题结果。准备程序生成的配置文件采用 YAML 可读的 JSON 格式。配置文件摘要会随绝对数据路径和编码形式变化，题目 JSONL 的摘要保持固定。

整轮结束后，汇总脚本要求冻结题集、逐题 generation、逐题 grade 的 30 个 ID 完全一致，并从逐题结果重算 pass@1，与 Eval360 的分数文件交叉核对。最终 JSON 保留逐题判定、终止原因、token 用量与原始文件摘要。

```sh
python3 scripts/summarize-aime2025.py runs/eval/aime2025-data/dataset.jsonl \
  runs/eval/aime2025-official/results/k2-official
```

## 从文件追到 API 和评分

Eval360 先读 `task.yaml`，校验配置里的样本数与 JSONL 行数，再沿模型的 `model_type` 选择外部 completion 或 chat 调用。记录器把返回的样本输出和终止原因并入原行。评分循环将已经保存在逐题文件的行用于恢复，本次生成再交给注册的 `math-verify`。该评分器从解答中提取数值并与题目的字符串答案做数学等价验证。评分证据同时保留逐题数据和汇总。 [数据校验](https://github.com/ifm-ai/Eval360/blob/30e14ec1d4127dcaf8e07317968c7aee3d313601/scheduler/task.py#L99-L133) · [completion 与 chat 的输出记录](https://github.com/ifm-ai/Eval360/blob/30e14ec1d4127dcaf8e07317968c7aee3d313601/scheduler/openai_interface.py#L1208-L1299) · [评分和写出](https://github.com/ifm-ai/Eval360/blob/30e14ec1d4127dcaf8e07317968c7aee3d313601/scheduler/scheduler.py#L1130-L1174) · [math-verify 评分器](https://github.com/ifm-ai/Eval360/blob/30e14ec1d4127dcaf8e07317968c7aee3d313601/scheduler/grader/math.py#L194-L285)
