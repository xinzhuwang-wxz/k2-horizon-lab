# K2-Horizon-0.9B 工程技术报告

[在线技术报告](https://xinzhuwang-wxz.github.io/k2-horizon-lab/) · [从数据准备开始](https://xinzhuwang-wxz.github.io/k2-horizon-lab/data.html)

百步训练后，损失下降，模型却只给出重复数字和空格。报告从这条输出追到训练前的数据选择，再沿分词、模型、预训练、后训练、推理与评估逐步排查，最后检验哪些改动改变了实际输出。正文依据已有源码、配置和实测记录重建工程判断。

## 已验证的路径

Blackwell 单卡基线从随机初始化完成 100 步，并验证了断点续跑、BF16 导出和 SGLang 原生补全。自训模型和发布权重都经过真实 HTTP 请求和同一份 12 题 Eval360。另有 4K、8K、16K 的缩减训练链、小规模 GRPO 对照、三份完整发布专家的 CPU 合并和三步 MOPD 诊断。 [原生部署与评分](docs/reading/13-native-serving.html) · [合并与蒸馏](docs/reading/14-merge-mopd.html) · [阶段和官方边界](docs/stage-recipes.md)

## 模型与运行产物

表中路径相对于新 AutoDL 持久盘上的 `/root/autodl-tmp/k2-horizon-lab`。仓库保存配置入口、索引和轻量回执。

| 产物 | 路径 | 核验记录 |
| --- | --- | --- |
| 官方发布权重 | `models/official` | [发布 HF revision 与原生请求](docs/reading/evidence/blackwell-official-native-api-eval360.json) |
| 自训原生百步权重 | `runs/gpu0-baseline/checkpoints/checkpoint_00000100` | [原生文件与优化器状态](docs/reading/evidence/blackwell-training-fa4-baseline.json) |
| 自训百步 BF16 导出 | `models/gpu0-fa4-baseline-hf` | [分片摘要](docs/reading/evidence/blackwell-fa4-baseline-export.json)与[配对验证集](docs/reading/evidence/blackwell-fa4-native-api-eval360.json) |
| 自训 16K 中训练导出 | `models/gpu0-mid2-hf` | [前向、配置与权重清单摘要](docs/reading/evidence/blackwell-mid2-export-context-probe.json) |
| 发布专家的合并复算 | `models/merge-task-arithmetic-replay` | [32 份远端权重分片的制品清单](docs/reading/evidence/hf-artifact-manifest.json)与[发布合并的全量对照](docs/reading/evidence/blackwell-published-merge-bitwise.json) |
| 三步 MOPD 的自建学生 | `runs/gpu0-mopd-official-experts/checkpoint` | [FP32 检查点](docs/reading/evidence/blackwell-mopd-three-teacher.json)与[原生 BF16 部署对照](docs/reading/evidence/blackwell-mopd-native-deployment.json) |
| 原生服务与逐题评估归档 | `eval/native-eval-complete.tar.gz` | [持久盘路径、文件范围与摘要](docs/reading/evidence/blackwell-eval-archives.json) |
| 发布模型的公开 AIME 2025 评估 | `eval/official-aime-native-32768.tar.gz` | [30 题结果](docs/reading/evidence/blackwell-official-aime-native-results.json)与[原始记录的摘要](docs/reading/evidence/blackwell-eval-archives.json) |
| 临时运行与验证记录 | `eval/local-reproduction-records.tar.gz` | [归档范围与摘要](docs/reading/evidence/blackwell-eval-archives.json) |

按小时租用的实例保存了运行日志。费用以 AutoDL 账单为准，本项目的实验回执记录训练步骤和实测时长。

## 复现入口

- [执行计划](docs/plan.md)
- [上游代码锁定表](docs/reading/evidence/upstream-lock.json)
- [上游恢复脚本](scripts/restore-upstream.py)
- [训练环境初始化](scripts/bootstrap-training.sh)、[CUDA 工具链](scripts/install-cuda-toolchain.sh)与 [xLLM 扩展构建](scripts/build-xllm.sh)
- [装箱探针](scripts/inspect-packing.py)、[五步与百步训练入口](scripts/run-pretraining-smoke.sh)和[有效目标数日志补丁](patches/xllm-record-target-count.patch)
- [发布权重回放](scripts/replay-hf.py)与 [Eval360 协议](docs/eval-protocol.md)

本地工作目录保留框架源码、复现脚本、配置和证据摘要。评估环境可按[安装与运行步骤](docs/eval-protocol.md)重新创建。本地预览可运行 `python3 -m http.server --directory docs/reading`，然后访问 `http://127.0.0.1:8000/`。
