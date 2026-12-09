# K2-Horizon-0.9B 官方基线复现与专家增强

[在线源码精读与实验日志](https://xinzhuwang-wxz.github.io/k2-horizon-lab/)

这个项目用官方源码和数据建立随机初始化的单卡基线，并用相同条件下的对照实验检验增强。日志随实验更新，记录选用的配置、源码入口、可核对证据和失败尝试。

## 复现入口

- [执行计划](docs/plan.md)
- [上游代码锁定表](docs/reading/evidence/upstream-lock.json)
- [上游恢复脚本](scripts/restore-upstream.py)
- [训练环境初始化](scripts/bootstrap-training.sh)、[CUDA 工具链](scripts/install-cuda-toolchain.sh)与 [xLLM 扩展构建](scripts/build-xllm.sh)
- [装箱探针](scripts/inspect-packing.py)、[五步与百步训练入口](scripts/run-pretraining-smoke.sh)和[有效目标数日志补丁](patches/xllm-record-target-count.patch)
- [发布权重回放](scripts/replay-hf.py)与 [Eval360 协议](docs/eval-protocol.md)

本地预览可运行 `python3 -m http.server --directory docs/reading`，然后访问 `http://127.0.0.1:8000/`。
