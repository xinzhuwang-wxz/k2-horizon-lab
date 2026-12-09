# 三教师 MOPD 的短程诊断

这个实验从已核验的合并权重启动。学生先为提示生成一段回复，领域教师再给学生已经选出的 token 打分。每个优化步处理数学、指令遵循和基础物理各一题，三题都从同一版学生采样，随后统一更新参数。另用初始合并模型采样固定的留出前缀，对比更新前后学生与教师的分布差异。

## 官方已公开的信息

技术报告 §1.1.5 说明 0.9B 在 Code2、指令遵循和 STEM 权重合并之后进行了多教师在策略蒸馏。该版报告第 6 节收尾于 §6.6。0.9B 模型附录补充了 `opd_domain` 路由、数学与代码教师回退、0.1 蒸馏权重、0.01 参考 KL 权重，以及学习率 `1e-7`。附录记载计划运行 500 步，发布检查点取第 249 步。当前公开 RL360 在针对每个回复 token 的 OPD 分支中读取教师 logprob，并提供 `logr` 和 `k3` 两种奖励。0.9B 的具体选择、参考 KL 估计器、数据与运行配置仍需对应原始配置才能确认。本诊断采用 `logr` 和自定义的可验算短程目标。 [技术报告](https://arxiv.org/html/2611.21003v1#S1.SS1) · [固定模型附录的训练来源](https://huggingface.co/IFM/K2-Horizon-0.9B/blob/6b4f28e81b8a77c8b44465a93a452eea198d4ceb/APPENDIX.md#L44-L69) · [训练权重与步数](https://huggingface.co/IFM/K2-Horizon-0.9B/blob/6b4f28e81b8a77c8b44465a93a452eea198d4ceb/APPENDIX.md#L352-L356) · [RL360 奖励实现](https://github.com/ifm-ai/RL360/blob/72fb16a335f20a811c3a3067eb5f578b1bb59388/components/miles/miles/utils/ppo_utils.py#L54-L73) · [响应长度对齐](https://github.com/ifm-ai/RL360/blob/72fb16a335f20a811c3a3067eb5f578b1bb59388/components/miles/miles/backends/training_utils/loss.py#L513-L527)

## 从生成到一次更新

1. 学生与参考模型从同一个合并目录独立加载。参考和三个教师均冻结。所有模型必须共享完整的 token 到 ID 映射。学生按数学→Code2、指令→IF、物理→STEM 的明确映射路由。夹具只接受已知领域。
2. 学生在整词表上以 temperature 1 采样，关闭高低概率截断。回复最多 24 token 或遇 EOS。评分时原样保留由学生生成的 token ID，教师和参考模型对同样的前缀进行前向。
3. 长度为 `P` 的提示与长为 `R` 的回复拼成 `[1,P+R]` 的输入。第 `P−1` 个位置预测首个回复 token，第 `P+R−2` 个位置预测末个回复 token。切片 `logits[0, P - 1 : -1]` 得到 `[R,V]`，随后用实际回复 ID 取出形状为 `[R]` 的 logprob。
4. 三题各按实际回复长度平均，再将三题的梯度等权累积。每步只做一次 AdamW 更新。FP32 学生可记录 `1e-7` 学习率下的实际权重变化，教师和参考模型同样用 FP32 保持比较口径。默认最多三步，可逐步观察数值和显存。

令 `q` 为学生分布，`t` 为领域教师分布，`r` 为冻结的初始合并分布。在给定回复前缀上，反向 KL 是 `Σₐ q(a) [log q(a) − log t(a)]`。对学生参数求导，第一项来自 `q(a)`，第二项来自 `log q(a)`。第二项的和是 `Σₐ ∇q(a) = ∇1 = 0`，余下 `Σₐ q(a) [log q(a) − log t(a)] ∇log q(a)`。

令动作 `a` 由当前学生抽样，将 `u = log t(a) − log q(a)` 与梯度计算分离。最小化 `−u log q(a)` 便得到该前缀上反向 KL 的单样本分数函数梯度。本地目标是 `0.1 × mean(−u log q(a)) + 0.01 × mean(KL(q ∥ r))`。参考 KL 用整词表逐 token 计算。前缀由学生滚动采出，评分不会反向穿过采样过程。这里推导的是逐前缀的估计。

一个两类算例中，学生概率为 0.5、0.5，教师为 0.8、0.2。抽到第一类时 `u = log(0.8/0.5) = log 1.6 > 0`，更新会提高第一类概率。抽到第二类时 `u = log(0.2/0.5) = log 0.4 < 0`，更新会压低第二类概率。提示内部和最后一个未使用的 logits 位置应当没有梯度。模型相同时，抽样 log ratio 和参考 KL 都为零。本算例已在新 AutoDL 的 CPU 上通过：两个梯度位置是 1 和 2，负奖励对应概率降至 0.471397，正奖励对应概率升至 0.514683，教师参数逐元素相同。 [可执行算例与运行代码](../scripts/stages-run-mopd.py) · [本项目原始提示夹具](../scripts/stages-mopd/prompts.json)

## 运行与读数

把脚本及相邻 `stages-mopd/prompts.json` 放在同一项目结构下。四个目录应为已验哈希的 HF 快照，`--student` 取校验通过的合并权重，三个教师分别取固定的公开检查点。运行环境复用可加载这些 K2 本地模型代码的 PyTorch 和 Transformers。单设备需同时容纳学生、三个教师、冻结参考及 AdamW 状态。

```bash
python scripts/stages-run-mopd.py --self-test

CUDA_VISIBLE_DEVICES=1 python scripts/stages-run-mopd.py \
  --student models/merge-rl_rl-merged \
  --code2 models/merge-rl_code2 \
  --if-teacher models/merge-rl_if \
  --stem models/merge-rl_stem \
  --output runs/mopd-probe-01 --steps 3 --max-new-tokens 24
```

运行输出包含配置和脚本、夹具哈希，逐 token 抽样概率，教师 log ratio，参考 KL，优化前梯度范数，与初始权重的逐参数差异，以及 Hugging Face safetensors 检查点。初始参考同时充当无更新对照。两个留出测量共用由初始参考抽出的固定 token 前缀，因此每一行的 KL 可以成对比较。少量自拟问题只能验证机制、掩码和更新。领域能力需要独立评测。检查点用于推理，涵盖模型与 tokenizer。
