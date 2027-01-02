# v1.11 · 缺失事实识别与训练对照

在 AutoDL 的 v1.10 环境中分开运行两项实验。A/C/D 固定模型比较，A0/A1 在相同模型上比较训练数据。两项互不依赖。实验只做 RETRIEVE 静态回放，禁止据此在 conv-47 上调参或选择探针得分最高的轮次。

## 一、A、C、D 冻结对照

```bash
cd /root/autodl-tmp/MRAgent
git pull --ff-only origin main
PY=/root/miniconda3/envs/mra/bin/python
"$PY" -m utility.retrieve_acd --check-only &&
"$PY" -u -m utility.retrieve_acd --download
```

`--check-only` 只核对数据、输入和统计逻辑，不加载模型。第一次用 `--download` 时，程序允许 Hugging Face 下载缺少的公开模型文件到 `/root/autodl-tmp/huggingface-cache/hub`。使用现有缓存时去掉该参数。完全离线时也可以直接指定两个含 config、tokenizer、safetensors 的模型目录。

```bash
"$PY" -u -m utility.retrieve_acd --c-model /path/to/bge-reranker-v2-m3 --d-model /path/to/Qwen2.5-3B-Instruct
```

沿用仓库的 torch、transformers 4.51 至 4.x、sentence-transformers 环境。模型依次加载，推理在本机完成。不调用远端推理或标注服务。可用 `--arms C D` 仅运行指定组。A 的默认权重位于 `result/utility/retrieve_v1_10/conv-47_seed7/P1/model.best_internal.pt`。移动过目录时通过 `--run` 指向含 P1 子目录的目录。

| 组 | 固定模型 | 分数 |
|---|---|---|
| A | v1.10 P1 第 11 轮，BGE-small + Utility | 原始 Δ |
| C | [BAAI/bge-reranker-v2-m3](https://huggingface.co/BAAI/bge-reranker-v2-m3) | 问题、历史及路径与候选构成文本对，使用原生相关性 logit |
| D | [Qwen2.5-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct) | 同一任务说明与可见字段，首个回答位置 Yes 减 No 的 logit |

三组都按分数严格大于零选入。C、D 未做本任务微调。尤其 C 学的是相关性，不能将其原生分数当作校准过的边际效用。只比较动作、排序、召回、保留率和基于真实标签的成本，不比较跨模型分值和 MAE。要同时看分数降序是否正确、两端动作是否都正确。对照改变了预训练、交互结构和监督，无法单独归因于参数规模。

A 沿用原有逐字段编码。C、D 按相同顺序读取问题、路径、带日期的证据和候选，不传 ID、金答案、标签或配对角色。超出 C、D 上下文直接报错，禁止静默截断。成本为预热后整批总用时、摊销毫秒和 PyTorch 峰值显存，含编码、不含模型下载与加载。A 复用 BGE 向量并批处理，C、D 逐例运行，不能把摊销时间直接当作在线单次延迟。

默认下载 `result/utility/retrieve_acd_v1/conv-47_ACD.zip`。每完成一组也会保存截至该组的包。包内 summary.json 和 scores.jsonl 使用相同顺序。查看以下分项，避免将重合行合并计算总体正确率。

- references 为 conv-47 的 807 条初始和 93 条历史 CONTENT，沿用冻结目标。q34 的两条可疑标签保留。
- observed 为 [67 次真实出现](RETRIEVE_GAP.md)。重点看 7 条已有部分答案、17 对先缺失后重复、12 组带干扰项，以及 2 对同义覆盖。18 次出现与内部回放有重合。
- fit_only 为原 225 对训练会话样本，P1 直接训练过。只作拟合诊断。conv-47 已参加选轮，不作独立泛化结论。

## 二、A0/A1 配对监督对照

这一步额外需要从本地上传 `data/utility/retrieve_lifecycle/history_contrasts_v1.zip` 到 AutoDL 仓库相同相对路径，无需解压。包内包含本地复核数据和原调度。继续读取 v1.10 已有的 references_v1、content_pairs_v1、v1_8/subqueries.jsonl 和开发集。检查通过后再训练。

```bash
cd /root/autodl-tmp/MRAgent
PY=/root/miniconda3/envs/mra/bin/python
"$PY" -m utility.train_history_contrasts --check-only &&
"$PY" -u -m utility.train_history_contrasts --seed 7 --epochs 16
```

两组均从 A 的同一份 P1 权重重新初始化优化器，学习率 1e-5。每轮按复核调度使用初始/历史 × EXPAND/CONTENT 各 1,728 条，另保留 87 条子问题和原 225 对辅助监督。16 轮轮换覆盖全部 8,286 条复核记录。A1 每轮追加 1,236 对，额外损失权重 0.10，分开计算正负符号和先后排序。两组的主样本顺序、优化步数和主任务随机流对齐。新增样本没有连续 Δ、关系或七因子标签。训练仅使用端点顺序作为符号监督。

默认下载 `result/utility/retrieve_history_controls_v1/conv-47_seed7_epochs16.zip`。结果含每轮的原版与修订版四切片、真实轨迹探针、旧训练配对和按来源分列的新训练配对，以及固定末轮的逐例预测。模型单独留在同名目录。可先用 `--epochs 1` 调试，不覆盖 16 轮结果。A0 与 A1 的差值用于估计新增配对效果，不应将 A 与 A1 的差别全部归给新配对。

## 配对数据审计

- 上传包 SHA256 为 `7a91265e70f911a0deb4f6c2ef9ee68aa141fbd3ba2653dfe59a6ba370b70601`。程序按内部文件摘要校验。保留旧标签和数据，主池采用已复核 v1.11 版本，不重新纳入第一项标记待复核的旧样本。
- coverage.csv 对应 8,823 条原记录。links.json 将 1,169 条主池、91 条历史配对集和 12 条子问题的 SELECT 逐一关联到对照。既有 SKIP 和 EXPAND 保持原动作。相同前后输入仅训练一次。来源及序号不进入模型。
- trace.jsonl 有 39 对，对应 50 个正例索引。来自 30、43、44 的真实工具返回。核对问题、LoCoMo 原文、轨迹图、baseline 节点、references_v1 改写和轮次开始前的可见状态。每对前后均有历史，前态有正例判断，后态原文确已可见。不同轮次允许其他证据和路径变化。26、41 的图版本差异不直接作为这类真实监督。
- counterfactual.jsonl 有 1,197 对。277 对沿用原已有历史，24 对复用同题同候选的正例历史。空历史正例优先采用同题已判无关的真实候选作为背景（838 对），没有合适背景时选同会话其他题已判无关的材料（58 对）。不使用同一原发言的兄弟节点作填充。背景含 1 至 4 条记录。负端只追加同一条带日期候选，不改变问题或路径。这些是弱监督，尤其跨题背景不能保证对目标题无关，未逐条人工复标。
- 原文精确重复占全部新增覆盖端。模型可能学会去重、长度或其他捷径。务必检查同义覆盖和应继续保留的案例，不用训练对分数替代真实语义判断。未触碰验证或测试数据。
- 本地原始资料齐备时运行 `python -m utility.build_history_contrasts` 可复建上传包。只写新的配对包，原训练集、审查记录、调度和旧检查点保持不变。
