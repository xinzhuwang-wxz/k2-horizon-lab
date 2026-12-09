# 中训练、专家链与合并执行图

两张 96 GiB Blackwell 卡可以分开推进随机初始化训练与发布模型回放。CPU 合并可与这两条 GPU 路径并行。预训练后的本地阶段继承本项目自己的 checkpoint。发布权重提供独立的结构、能力和合并对照。

## 阶段与证据

官方步数为阶段内计数。缩小规格是待验证设置。旧实例 RTX 4090 已完成五步 Swift 更新与一次续跑。新实例的数据搬运已校验文件哈希。中训练、各专家 RL 和 MOPD 依赖后续运行回执。 [Swift 训练回执](reading/evidence/swift-pilot.json) · [Swift 续跑回执](reading/evidence/swift-resume.json) · [新实例数据回执](reading/evidence/data-new-instance-transfer.json)

| 阶段 | 保留的父子关系与官方参照 | 本项目拟采用的缩小规格 | 当前证据与验证点 |
| --- | --- | --- | --- |
| Pretraining | 随机初始化，约 5.03T tokens，600,000 步，8,192 上下文 | 由独立基线确定中训练的起点 | 旧机 Swift 已验证更新和保存。新机产物单独记录 |
| 短程扩窗 | 从预训练末尾进入，论文另记约 2,000 步 | 本地预训练终点 → 4,096 × 8 步 | 父权重加载和 RoPE 参数已核对。待验证 GPU 运行 |
| Midtraining 1 | 短程扩窗 → 第一阶段，75,000 步，约 393B tokens。报告和导出配置为 40,960，模型卡阶段表为 32K | 4K 扩窗 → 8,192 × 16 步 | 固定 HF 配置，验证有效监督位置与新 checkpoint |
| Midtraining 2 | Midtraining 1 → 第二阶段，47,684 步，200B tokens，131,072 上下文 | 8K 中训练 → 16,384 × 16 步 | 128K 是官方发布上下文，16K 是当前实跑候选 |
| Math1 | Midtraining 2 → Math1，679 步 | 1 actor + 1 rollout，用短答案评分 | RL360 有 GRPO 和数学 reward 接口。0.9B 单节点待验证 |
| Code1 | Math1 → Code1，900 步 | 固定隔离环境的小样本编码任务 | 发布权重可回放，原作业数据、sandbox 与 flags 尚未锁定 |
| Math2a | Code1 → Math2a，239 步，参考 KL 关闭 | 延用冻结数学输入和验证切分 | 需区分低方差过滤和实际更新 |
| Math2b | Math2a → Math2b，281 步，模型卡给出参考 KL 0.001 | 锁定 reference checkpoint 后复测 | 参考 checkpoint 及损失口径待实证 |
| Code2 | Math2b → Code2，640 步 | 编码任务续接后保存可加载 HF 导出 | 后续 IF、STEM 和 merge 的共同起点 |
| IF / STEM | 从同一个 Code2 分叉，分别 1,500 / 500 步 | 用各自 verifier 跑一小段，保留共同初始化 | 需验证正负样本评分与各自的训练参数变化 |
| Merge | Code2 + IF + STEM → merged | CPU 拟合有效系数、执行 merge360、核对 BF16 | 有发布 merge manifest 和四个固定版本。这个复算与本地训练链独立 |
| MOPD | merged → 学生，由专家给出逐 token 信号，250 步 | 学生生成轨迹，经教师重打分后训练 1–2 批 | Miles 有 OPD 奖励计算。0.9B 原作业的教师路由和分组数据待核实 |

[技术报告 §3.1.3](https://arxiv.org/html/2611.21003v1#S3.SS1.SSS3) · [官方模型卡阶段表](https://huggingface.co/IFM/K2-Horizon-0.9B/blob/6b4f28e81b8a77c8b44465a93a452eea198d4ceb/README.md#L137) · [工件核对](reading/evidence/hf-artifact-findings.md)

## 原生 xLLM 缩小规格

一段一段运行 [stages-run-midtraining.sh](../scripts/stages-run-midtraining.sh)。调用者给出验证过的 xLLM checkout、对应的 torchrun、直接父 checkpoint、xLLM 文本目录、冻结 tokenizer 和新输出目录。用 `--dry-run` 核对实际命令，随后在已经分配的 GPU 上运行。

```bash
bash scripts/stages-run-midtraining.sh extend "$XLLM" "$TORCHRUN" \
  "$PARENT" "$TRAIN_JSONL" "$TOKENIZER" "$OUTPUT/extend" --dry-run
```

`--base_model_dir` 会读取模型分片。输出目录已有 checkpoint 时，启动流程优先执行恢复，因此阶段迁移使用新路径。这里把 `--reload_base_optim_state false` 固定在命令中，在当前 token 分布重新建立 AdamW 与 cosine 进度。目标 4K、8K、16K 均能被 `chunk_size=1024` 整除。RoPE base 为 1,000,000。两段中训练沿用报告的 peak LR 2e-4、5e-5 和 weight decay 0.10、0.06，将 warmup 缩为 2 步，cosine 末端设为 peak 的 1%。短程扩窗的 LR 为本地选择。开启逐层激活重算以控制显存。 [父模型装载](https://github.com/ifm-ai/xllm/blob/023d5e09652f3d89b2801a8d2879ce553e171024/train.py#L329-L376) · [RoPE buffer](https://github.com/ifm-ai/xllm/blob/023d5e09652f3d89b2801a8d2879ce553e171024/xllm/models/transformer.py#L53-L57) · [逐层重算](https://github.com/ifm-ai/xllm/blob/023d5e09652f3d89b2801a8d2879ce553e171024/xllm/models/transformer.py#L128-L140)

先用冻结的 TxT360 做流程诊断。主题迁移另用可追溯的长文、数学或对话档案，提交 manifest、许可证、有效监督位置和污染检查。DATA_NAVIGATOR 提供 PRism、LCQA 和 agentic_semantic_packing 的生成工具及部分样本。报告中的 0.9B 阶段精确混合比例仍需找到原始工件。 [数据路线](https://github.com/ifm-ai/DATA_NAVIGATOR/blob/69453f3d35664d36a8bcf28b514b6dc796387513/README.md)

每段先核对日志里的父 checkpoint、有效目标数、梯度与显存，再确认新 checkpoint 能加载。若短文填满更长窗口，文档之间仍保持注意力边界。长上下文能力需要用真正跨越远距离位置的冻结任务评估。

## 专家链启动条件

RL360 发布入口 `coding-overfit32.sbatch` 采用 Slurm、Ray、Miles、SMG 和 Harbor。公开配置为 7B coding overfit，其中 actor/rollout 默认需要 64/192 卡，另有 service node。减少到两个 rank 需要单节点提交路径和兼容依赖构建。两张卡可验证 1 actor + 1 rollout，或者验证 Miles 的 `--colocate` 与 offload 行为。0.9B 单节点训练命令需先通过相关组件验证。 [7B 公开配方](https://github.com/ifm-ai/RL360/blob/72fb16a335f20a811c3a3067eb5f578b1bb59388/recipes/README.md) · [Miles 卡数及 colocate](https://github.com/ifm-ai/RL360/blob/72fb16a335f20a811c3a3067eb5f578b1bb59388/components/miles/miles/utils/arguments.py#L144-L218)

1. 用 xBridges 将本地 Mid2 checkpoint 导出为 HF。对齐 28 层、1,536 残差宽度、32/8 查询与 KV 头、64 head dimension、5,120 FFN、单组 RMSNorm、64,256 词表和未共享的输入输出权重。用 Miles 工具转换 Megatron checkpoint，校验分片、训练步数索引和 HF 推理。
2. 先用算术题检验 reward。固定 8–16 个训练问题，每题采样 4–8 个短回复。记录生成 token、原始奖励、有效样本组、训练前后参数差与至少一个有限更新。所有回复同分时，先调整问题难度或检查校验器，增加卡数无法产生组内评分差异。
3. 有真实 Math1 更新后依次运行 Code1、Math2a、Math2b、Code2。编码任务使用隔离的 benign oracle 与 verifier。正解与错解均通过评分验收后，再让模型生成。在同一 Code2 后分开 IF 和 STEM，检查父 checkpoint 哈希一致。
4. MOPD 让合并模型生成片段，再请选定的领域教师重打分同一序列。核对学生和教师的 token 对齐、response mask、teacher hash、终止状态以及参数更新。对生成 token 定义 u = log p_teacher − log p_student，上游提供 u 和 u − expm1(u) 两种奖励。两模型概率相同时 u = 0，两种奖励均为 0。因为 exp(u) ≥ 1 + u，第二种奖励总是非正。公开 loss 可消费对齐后的 teacher_log_probs，完整教师路由及训练仍需验证。 [OPD 奖励公式](https://github.com/ifm-ai/RL360/blob/72fb16a335f20a811c3a3067eb5f578b1bb59388/components/miles/miles/utils/ppo_utils.py#L54-L73) · [损失中的响应长度对齐](https://github.com/ifm-ai/RL360/blob/72fb16a335f20a811c3a3067eb5f578b1bb59388/components/miles/miles/backends/training_utils/loss.py#L510-L527)

## 独立的官方权重合并复算

发布合并 manifest 给出 Code2、IF、STEM 与 `alpha=1.0`、`beta=0.5`。设两列 X 为 IF 相对于 Code2 的变化以及 STEM 相对于 Code2 的变化，y 为发布合并相对于 Code2 的变化。对残差平方 ‖Xw−y‖² 求梯度得到 2Xᵀ(Xw−y)，从而求解 (XᵀX)w=Xᵀy。每个张量确定性抽样后，按张量保留四分之一用于验证。舍入后的 y 并非连续值，浮点估计只能用来提出有效系数，再用独立张量上的 BF16 位模式验证。 [发布合并 manifest](https://huggingface.co/IFM/K2-Horizon-0.9B/blob/80ff53c554af345e8d18930ad2b5b9413d13a8f7/merge_manifest.json) · [任务算术实现](https://github.com/ifm-ai/RL360/blob/72fb16a335f20a811c3a3067eb5f578b1bb59388/src/merge360/methods.py#L76-L90)

[下载器](../scripts/stages-fetch-merge-inputs.py) 通过固定 manifest 取得四个快照并逐文件校验。[分析器](../scripts/stages-analyze-merge.py) 估计有效系数，再对比候选。如果验证得到 IF 系数 1、STEM 系数 0.5，merge360 用 `--weights 1 0.5 --scale 1.5` 表达。CLI 既先归一化相对权重为 2/3、1/3，又乘总尺度 1.5，因此两个有效系数分别是 1 和 0.5。

```bash
PYTHONPATH="$RL360/src" python -m merge360 task-arithmetic \
  --base "$BASE" --experts "$EXPERT_IF" "$EXPERT_STEM" \
  --weights 1 0.5 --scale 1.5 --output "$REPLAY"
PYTHONPATH="$RL360/src" python -m merge360 validate "$REPLAY" \
  --method task-arithmetic --tensor-count 255
python scripts/stages-analyze-merge.py "$BASE" "$EXPERT_IF" "$EXPERT_STEM" "$OFFICIAL_MERGE" \
  --full --replay "$REPLAY"
```

分别记录全部坐标和发布版确有变化的坐标的一致率，因为未变化坐标会抬高整体一致率。不同分片方式会影响文件哈希。数值复算比较同名张量的形状、dtype 和 BF16 位模式，能力评价另外固定同一评估器。

### 当前实测范围

先截取四个固定下载流都已收到的 1,048,576 个输出头 BF16 位置。用其中 786,432 个位置估计 IF、STEM 系数约为 0.999558、0.498587。对另外 262,144 个位置，直接使用 1 和 0.5 的候选逐位一致，包括其中发布合并发生变化的 16,432 处。用 0.5 和 0.5 时，变化位置的一致率为 67.86%。这是同一张量内的位置留出，独立张量仍需验证。 [前缀探针](reading/evidence/merge-prefix-probe.json)

再将收到的真实片段封装成一个单张量的测试夹具，运行锁定版本的 merge360 CPU 入口。相对权重与上面相同，验证器通过 1 个 BF16 张量。前缀 1,048,576 个位置逐位一致，包括 66,528 个变化位置，且重建与发布前缀的 SHA-256 相同。这些夹具只承载实际权值片段，无法当作模型使用。完整分片校验和全模型对照仍在单独推进。 [CPU 复算回执](reading/evidence/merge-prefix-cli-replay.json)

依次向分析器传入四个原始 shard 文件路径，并添加 `--prefix-tensor lm_head.weight`，可复查第一个实验。此模式接受仍在下载的分片，仅校验实际读取的字节范围，完整模式则使用校验通过的四个目录。完整下载后由 [stages-run-merge.sh](../scripts/stages-run-merge.sh) 串联读取、merge360 和全量检查。它先将结果写在独立目录中，检测到同配置的中断产物时用上游 `--resume`。

发布参照的全量读取和三位专家的全量合并可以分开执行。下载器用 `--only rl_code2 rl_if rl_stem` 先取三位专家，随后 `bash stages-run-merge.sh "$LAB" --experts-only` 验证完整输出结构。剩余的发布参照分片完成后，再以默认模式检查全部张量。每次网络中断都会读取服务端响应范围，先写临时文件，范围确认后才追加到已保存的前缀。

另取三个层内字节范围检查输出头以外的张量。四种快照均用固定 commit 请求，核对 HTTP 206、Content-Range、长度和每段 SHA-256。第 10 层输入 RMSNorm 与第 11 层 post-attention RMSNorm 各取完整的 1,536 项，二者均未发生发布合并变化。第 12 层 Q 投影取前 2,048 项，含 363 个发布变化位置。有效系数 1 和 0.5 在这 5,120 个位置全部逐位一致。这一结果加强了跨张量证据，范围仍限于实际验证的字节。 [层内范围回执](reading/evidence/merge-layer-range-probe.json)
