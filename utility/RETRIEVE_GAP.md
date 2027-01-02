# RETRIEVE 缺失事实识别对照

目标是检验同一候选的效用是否随已知事实变化。已有部分答案时，应选入能补上缺口的候选，跳过已覆盖或无关的信息。全程固定 Δ > 0 才选入。只读 v1.10 已选 checkpoint，不训练、不选轮、不改标注。无需上传 v1.11 复核训练集。

## AutoDL

```bash
cd /root/autodl-tmp/MRAgent
git pull --ff-only origin main
PY=/root/miniconda3/envs/mra/bin/python
"$PY" -m utility.retrieve_gap --check-only &&
"$PY" -u -m utility.retrieve_gap
```

检查输入只需 CPU。正式运行使用原环境的本地 BGE 和 CUDA。沿用 v1.10 的 semantic_v1_3、history_v1_2、references_v1/internal.inputs 和 content_pairs_v1。若权重目录有变，在最后一行加 `--run /实际路径/conv-47_seed7`，其下应有 `R1/model.best_internal.pt` 和 `P1/model.best_internal.pt`。旧 results.zip 不含权重。

下载 `result/utility/retrieve_gap_v1/conv-47_seed7.zip`。重复运行替换该诊断包，可用 `--output` 指定其他 zip。包内 summary.json 汇总两组结果，R1.jsonl、P1.jsonl 保留每条样本的七组分数和关系预测。

## 先核对复现

固定 R1 第 13 轮与 P1 第 11 轮。二者使用同一个 v1.7 初始化，P1 多了 CONTENT 配对监督。先查 `models.<arm>.views.full.replay`。若原目录保留两份逐轮预测文件，这里有原输入和修订输入相对存档的最大分差与动作变化数。若动作不同先排查环境与输入差异。缺文件时相应键为空或缺失，仍可运行推理。

`matched_epochs` 还列出两组在第 11、13 轮的存档 History CONTENT 指标，控制训练轮数。新探针只跑已选权重，二者的差异同时受配对监督和选轮影响。原始输入应复现 R1 漏 11/24、P1 漏 9/24，两者均漏 4/10 关键证据。

## 读取每个 view

- `original` 和 `references` 各含同一批 conv-47 的 1,374 条、相同冻结目标。original 是旧选轮口径，references 对应修订 rewrite。保留原始四切片归属，掩码后也不重新分组。看 history_CONTENT 的漏选、误收、关键召回、正效用保留、3∶1 regret 和全收成本。critical_vs_nonpositive 只比较同组三选项中的关键正例与非正例。
- `observed` 是人工逐例对照 LoCoMo、原轨迹和 references_v1 后固定的 67 次出现。包含 21 条补缺，其中 partial 单列 7 条已有部分答案的案例。例如 q110 已知体检，缺疫苗；q114 已知收到号码，缺姓名；q42 已知相遇，缺时间。q46 只判断是否补充啤酒种类，不把 light beer 等同于特定酒种。另有 6 条同话题但无增益的信息。任务约束只用于诊断，不给这些记录推造 Δ 或关键等级。
- `exact` 在同题同候选的 17 对记录中，后一次历史都已含原文。简单原文去重也能拿满分。12 组有同状态新干扰项，`same_state` 做补缺与干扰项的比较，`triple_correct` 要求补缺选入、再次出现跳过、干扰项跳过三者同时成立。对照 `controls` 下的全收和原文去重。rank 统计分差超过 1e-6 的正确排序数，joint 统计两个动作均正确的对数。
- 另看 9 对真实初始候选与非逐字重复的后续返回。7 对仍有用，见 `nonexact_keep`。2 对应改为跳过，见 `nonexact_switch`。q10 已有三只狗的名字，再次提到其中两只无增益。q100 已通过免面试的描述获知组织给困难人群提供必需品。这两题需逐例看，不能据此估算总体泛化率。
- `fit` 是 v1.10 已有的 225 对训练会话样本。P1 直接训练过这些对，R1 也见过相关训练会话。看 SELECT_SELECT 21 对、SELECT_SKIP 49 对、SKIP_SKIP 155 对的联合正确率及三类等权均值。47 对明确 redundant 的分数降幅与 21 对应保留的降幅两两比较，前者更大计 1，平局计 0.5，得到 drop_auc。统一压低所有历史候选的基线是 0.5。

## 七种输入条件

| view | 干预 |
| --- | --- |
| full | 保留全部可见输入 |
| blank_evidence | 已选证据文本向量与两项可见证据相似度置零，保留数量、日期、角色和路径 |
| paths_only | 仅保留已探索路径作为状态 |
| evidence_only | 仅保留已选证据作为状态 |
| no_state | 移除历史和路径，保留问题和候选。相同问题和候选应给出相同分数 |
| without_visible_vectors | 仅清空证据文本向量，保留完整输入计算的两项相似度 |
| without_visible_cosines | 仅清空问题和候选各自对已选证据的最大相似度，保留证据文本向量 |

掩码用于观察模型响应，沿用真实决策时的目标，不作为新训练状态。零向量可能偏离训练分布，结合删除字段和自然前后对解读。

如果只在 exact 得分高，要优先检查重复检测。若 full 相对 blank_evidence 在补缺、非逐字覆盖和干扰项上同时改善，并在 93 条历史 CONTENT 上减少误判，才有证据支持模型利用了证据内容。若排序正确但动作常错，优先查效用分数校准。若 P1 仅在 fit 改善，需查监督迁移。一次负结果不足以判定模型容量上限。

conv-47 已参与选轮，WRITE 也见过该会话。67 次出现中 18 次与 references 内部回放输入相同，不合并计算独立样本量。此实验不触碰正式验证与测试集。原始资料齐备时可用 `python -m utility.build_retrieve_gap_fixture` 复建无标签输入。仅以轮次开始时的可见历史、此前路径、问题、候选和日期构造特征。节点 ID、题号、样本角色和判断均不传给模型。
