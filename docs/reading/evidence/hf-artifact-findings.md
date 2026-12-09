# 官方模型工件核对

核对日期 2026-12-09。[文件账本](hf-artifact-manifest.json)记录 1 个分支、36 个标签，以及模型卡的 SGLang 示例固定提交。共索引 1,280 条文件记录。重复出现的文件按各 revision 计数，下载量应按 payload SHA-256 去重。HF API 给出的 Git blob ID 标识仓库对象，LFS SHA-256 标识大文件实际内容，Xet hash 单独保存。账本中的 git_lfs_pointer_only 表示本地只有经过 Git blob 校验的指针。

## 我要下载哪一个版本

我把本次随机初始化和官方推理回放各自需要的文件钉到了不同的提交。预训练端点 tokenizer 的 BPE 模型与 main 一致，added_tokens 与 pad_token 配置有变动，因此复跑预训练使用 pretrain_600000 的 tokenizer 及特殊 token 配置。推理回放使用 main 或 README 示例给出的固定提交，并采用该提交自己的模板和模型配置。[预训练 tokenizer](https://huggingface.co/IFM/K2-Horizon-0.9B/blob/78aadbb59cd1aabaf29f549a9f0d2bf119411ba8/tokenizer_config.json) · [模型卡部署示例](https://huggingface.co/IFM/K2-Horizon-0.9B/blob/6b4f28e81b8a77c8b44465a93a452eea198d4ceb/README.md#L72)

| 用途 | Ref | Commit | 注意事项 |
| --- | --- | --- | --- |
| 随机初始化训练的 tokenizer | pretrain_600000 | 78aadbb59cd1aabaf29f549a9f0d2bf119411ba8 | 仅取 tokenizer 文件。模型权重不会参与初始化 |
| 中训练第一阶段端点配置参照 | mid_1_75000 | 6006a98f9305197a1f4a8c64e4ca1e9f8f12251f | 导出配置的 max_position_embeddings 为 40,960 |
| 中训练第二阶段端点配置参照 | mid_2_47684 | 7bf45b3582c2e0348c2cde47d5366588c357e771 | 导出配置的 max_position_embeddings 为 131,072 |
| 合并权重参照 | rl_rl-merged | 80ff53c554af345e8d18930ad2b5b9413d13a8f7 | 权重与 merge manifest 的固定参照 |
| MOPD 发布模型 | main | 6b4f28e81b8a77c8b44465a93a452eea198d4ceb | 一枚 2,156,600,968 字节 BF16 safetensors 分片，包含 YaRN 配置 |
| 模型卡 SGLang 示例 | 固定提交 | 9fa6faa55fe1c9eb008bb241cc6fb7e4536d0e91 | 此提交、main、rl-mopd_249 三者的权重分片 SHA-256 一致，需分别固定非权重文件 |

预训练、中训练第一阶段、中训练第二阶段的固定 HF 配置分别写入 8,192、40,960、131,072。模型卡阶段表的 32K 与第一阶段导出配置及技术报告的 40K 存在差异。技术报告解释了 40K 与 0.9B 较小词表的关系，并记录第一阶段前约 2,000 步的短程扩窗。HF 导出配置能核对发布端点；训练态真实序列长度仍需对照训练配置和日志。[预训练配置](https://huggingface.co/IFM/K2-Horizon-0.9B/blob/78aadbb59cd1aabaf29f549a9f0d2bf119411ba8/config.json) · [中训练第一阶段配置](https://huggingface.co/IFM/K2-Horizon-0.9B/blob/6006a98f9305197a1f4a8c64e4ca1e9f8f12251f/config.json#L23) · [中训练第二阶段配置](https://huggingface.co/IFM/K2-Horizon-0.9B/blob/7bf45b3582c2e0348c2cde47d5366588c357e771/config.json#L23) · [技术报告 §3.1.3](https://arxiv.org/html/2611.21003v1#S3.SS1.SSS3)

## 为什么要单独核对可续训的工件

原生 xLLM 的保存入口接收模型、优化器与训练状态。它分别保存分片模型与优化器，并为各 rank 写训练状态；恢复时检查 model_path、optim_path 和 training_state_path 是否存在。我在这批完整 HF 文件树中找到的是 safetensors 权重、索引、转换元数据与 tokenizer 等发布文件。没有在这些树中找到对应的原生优化器与 rank 训练状态。模型卡所指原生续训工件的公开位置和可下载状态仍待验证。模型卡链接了 W&B 项目，本次未验证具体 run 的配置和历史数据可下载性。[xLLM 保存源码](https://github.com/ifm-ai/xllm/blob/023d5e09652f3d89b2801a8d2879ce553e171024/xllm/checkpointing.py#L135) · [xLLM 恢复检查](https://github.com/ifm-ai/xllm/blob/023d5e09652f3d89b2801a8d2879ce553e171024/xllm/checkpointing.py#L268) · [模型卡工件说明](https://huggingface.co/IFM/K2-Horizon-0.9B/blob/6b4f28e81b8a77c8b44465a93a452eea198d4ceb/README.md#L164) · [官方 W&B 项目](https://wandb.ai/llm360/K2-Horizon-0.9B)

补查公开入口时，制品页返回浏览器校验，W&B 项目跳转到 Forge，但未显示可导出的 run 列表。本次以已校验的 Hugging Face refs、模型卡和技术报告为材料依据。官方训练日志的具体 run 和原生恢复状态仍需单独核对。 [公开入口访问回执](blackwell-public-artifact-access.json)

我锁定了 RL360 的公开提交，找到了 RL 训练栈、merge360 和 OPD 奖励接口。公开快速入门以 7B 为例，转换流程指定八卡，默认训练和 rollout 配置使用多节点。该提交的 recipes 目录未找到 0.9B 专家链和 MOPD 的精确运行配置。源码和已发布的专家模型提供了后续验证入口，仍需逐段核对原始数据、奖励、采样与教师配置。[公开运行配方和限制](https://github.com/ifm-ai/RL360/blob/72fb16a335f20a811c3a3067eb5f578b1bb59388/README.md#L48) · [merge360 源码目录](https://github.com/ifm-ai/RL360/tree/72fb16a335f20a811c3a3067eb5f578b1bb59388/src/merge360) · [OPD 奖励接口](https://github.com/ifm-ai/RL360/blob/72fb16a335f20a811c3a3067eb5f578b1bb59388/components/miles/miles/utils/ppo_utils.py#L54)
