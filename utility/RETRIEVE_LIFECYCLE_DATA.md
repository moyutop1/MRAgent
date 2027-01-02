# RETRIEVE v1 配对数据

## v1.10 真实历史 CONTENT 配对实验

在已跑过 v1.9 的 AutoDL 仓库执行。新补充集随 Git 同步，沿用机器上已有的
v1.9 基础数据、本地 BGE 和 v1.7 refs A 检查点。默认权重路径见下节。

```bash
set -euo pipefail
cd /root/autodl-tmp/MRAgent
git pull --ff-only origin main
PY=/root/miniconda3/envs/mra/bin/python
args=(--v110 --seed 7 --epochs 16)
"$PY" -u -m utility.run_retrieve_v17 "${args[@]}" --check-only
"$PY" -u -m utility.run_retrieve_v17 "${args[@]}"
"$PY" -m zipfile -t result/utility/retrieve_v1_10/conv-47_seed7.results.zip
```

R1 和 P1 均从同一份 RETRIEVE 权重开始，两个操作的漏选倍率为 1。每轮共用
4,551 条主训练记录，按原顺序更新，保留原版 conv-47 选轮和修订版诊断。
预检走 P1，覆盖 R1 依赖与新增配对。P1 每轮另读一次
`data/utility/retrieve_lifecycle/content_pairs_v1/` 的 225 对真实 CONTENT 决策。
按 fit.pairs.json 的顺序匹配 fit.semantic.jsonl.gz 中前后两行，独立于主任务三元组。
fit.audit.jsonl.gz 和 manifest.json 仅供审计。仅使用 conv-30、43、44 的训练题。

每对取两端的回归、动作、因子、关系损失均值，另加前后效用差的 Smooth L1
损失。21 对持续保留、49 对转为跳过、155 对持续跳过，每类占总配对损失的三分之一。
辅助损失系数为 0.10。配对均匀分布在原有优化步骤中，不增加更新次数。检查
`P1/history.jsonl` 的 content_pairs 计数和损失，比较 epoch_comparison.csv
中的 history_RETRIEVE_CONTENT 漏选率、关键召回、效用保留、误放和四切片通过次数。
本次为本地初标，后端 Δ ≥ 0.30 的只有 1 对。尚未验证效果。

## v1.9 旧 RETRIEVE 权重与两种操作的漏选代价

沿用 v1.8 的 4,551 条每轮采样、子问题、原版选轮、修订版诊断和三轮检索。
固定 Δ > 0 放行。初始和带历史的 EXPAND 与 CONTENT 使用相同的漏选倍率。
当金标 g > 0 且预测 d ≤ 0 时，在原 Smooth L1 回归项上增加
`(倍率 − 1) × (L(d, g) − L(0, g))`。零点损失连续，取漏选侧梯度。
倍率只作用于漏选回归梯度，其他损失与 3∶1 评估代价保持原样。

| 组 | 初始化 | EXPAND / CONTENT 漏选倍率 |
|---|---|---|
| R1 | v1.7 refs A 的完整 RETRIEVE 权重 | 1 / 1 |
| R2 | 与 R1 相同的权重 | 2 / 2 |
| W2（可选） | 与 v1.8 B 相同的 WRITE v9 初始化 | 2 / 2 |

默认读取 AutoDL 上的 `result/utility/retrieve_v1_7_refs/conv-47_seed7/A/model.best_internal.pt`。
该次选中第 6 轮。用 `--retrieve-checkpoint /实际路径/model.best_internal.pt` 可指定其他
保留 conv-47、使用 latent_factors 头的兼容 v1.7 检查点。先校验模型结构、数据版本、
BGE 快照与字段顺序。记录原轮次和权重 SHA256，载入全部层并重新创建 AdamW。
原文件只读。下载的 results.zip 不含权重。若默认路径缺失，可在 AutoDL 仓库根目录
运行 `find result/utility -path '*/retrieve_v1_7*/conv-47_seed*/model.best_internal.pt'` 查找。

在已训练 v1.8 B 的 AutoDL 仓库执行。默认运行 R1、R2。如需 W2，运行前在
`args` 中追加 `--write-control`，WRITE 权重已移动时再追加 `--write-checkpoint` 和路径。

```bash
set -euo pipefail
cd /root/autodl-tmp/MRAgent
git pull --ff-only origin main
PY=/root/miniconda3/envs/mra/bin/python
args=(--v19 --seed 7 --epochs 16)
"$PY" -u -m utility.run_retrieve_v17 "${args[@]}" --check-only
"$PY" -u -m utility.run_retrieve_v17 "${args[@]}"
"$PY" -m zipfile -t result/utility/retrieve_v1_9/conv-47_seed7.results.zip
```

下载 `result/utility/retrieve_v1_9/conv-47_seed7.results.zip`。重跑需另选 `--output-root`。
比较 R1 与 R2 估计漏选惩罚的影响，比较 R2 与 W2 观察初始化差异。旧模型已接受过
RETRIEVE 训练，二者训练经历不同。conv-47 只作内部开发。检查 epoch_comparison.csv
中的 false_drop_rate（false_skip / positives）、误放、关键漏选、正效用保留和四切片
regret。检查点被选中不表示达标。要诊断实际三轮检索，另行执行以下命令，按需替换组名。

```bash
arm=R2
out=result/utility/retrieve_v1_9/conv-47_seed7/$arm
"$PY" -u -m utility.retrieve_loop --planner-dir "${PLANNER_DIR:?set PLANNER_DIR}" \
  --checkpoint "$out/model.best_internal.pt" --output "$out/rounds.jsonl"
```

## v1.8 B 组全参数微调

只运行 B。以 WRITE v9 的 `B_full_seed7/model.best_development.pt` 第 6 轮为起点。
保留原文件，复制兼容参数，重新初始化 RETRIEVE 的六类关系头和八维结构特征投影。
所有参数交给 AdamW，BGE 仅做特征编码。沿用 v1.7 的 latent_factors 效用头
（日志中的 head A）和 1 倍 EXPAND 漏选惩罚。启动器检查源模型的结构、训练记录、
数据划分和 BGE 路径并记录权重 SHA256。源权重缺失或不兼容会停止。

五个训练对话沿用 refs 的 11,511 条数据和原标签。另从第 2、3 轮真实导航意图及
当时可见的状态整理 20 个独立子问题，按原组和选项对齐 13 组 EXPAND、16 组
CONTENT。87 个新目标为本地单次语义判断，尚未独立复核。子问题只替换问题字段，
训练输入不含规划笔记和原问题拼接。每轮在原采样的 4,464 条之外各使用新组一次。
子问题样本仅占每轮约 1.9%，没有训练规划器。conv-47 已用于 WRITE 训练，
只作 RETRIEVE 内部开发。沿用原版选轮、修订版诊断。42/48 和 49/50 均不参与。

在已跑过 v1.7 refs 的 AutoDL 仓库保留原数据和 WRITE 权重。上传
`v1_8_data.zip` 至 `/root/autodl-tmp/`，只含子问题数据和 conv-47 的图与问题。
如权重移至其他位置，在 args 中加上 `--write-checkpoint` 和实际路径。

```bash
set -euo pipefail
cd /root/autodl-tmp/MRAgent
git pull --ff-only origin main
PY=/root/miniconda3/envs/mra/bin/python
"$PY" -m zipfile -e ../v1_8_data.zip .
args=(--v18-b --seed 7 --epochs 16)
"$PY" -u -m utility.run_retrieve_v17 "${args[@]}" --check-only
"$PY" -u -m utility.run_retrieve_v17 "${args[@]}"
"$PY" -m zipfile -t result/utility/retrieve_v1_8/conv-47_seed7.results.zip
```

下载 `result/utility/retrieve_v1_8/conv-47_seed7.results.zip`。它包含两种输入的逐轮
预测与指标。权重留在 `result/utility/retrieve_v1_8/conv-47_seed7/B/model.best_internal.pt`。
这一步只评估存档决策，不能推断多轮问答效果。

### 单独运行三轮检索

准备带有聊天模板的本地 Transformers 指令模型目录，设置环境变量 `PLANNER_DIR`。
以下命令使用选中的 B 权重和相同的本地 BGE 快照，离线处理 conv-47 的 150 题。

```bash
"$PY" -u -m utility.retrieve_loop --planner-dir "${PLANNER_DIR:?set PLANNER_DIR}"
```

初始问题计入三轮上限。每轮仅用当前问题检索 Top-10 Cue 并给候选打分。
每次 EXPAND 一个最高正效用路径，再逐个选择最高正效用节点，状态变化后重新打分。
路径缓存跨轮保留，未选节点可重判。整轮结束后才请规划器基于原目标、问题、
已选证据和实际展开的路径回答或提出下一问。整轮没有新增证据或达到三轮时不再搜索。
引用必须属于已选证据。另下载 `result/utility/retrieve_v1_8/conv-47_seed7/B/rounds.jsonl`，
其中保留检索轨迹与回答，未做答案正确性评判。

## 指代修订对照实验（冻结 v1.7 标签）

本轮只诊断 CONTENT 文本及可见历史变化对 RETRIEVE 的影响。训练时在内存中
按 group_id 和 option 对齐上一轮数据，保留 11,511 条原目标、采样和损失。
训练输入有 4,546 条变化。每轮用原版 conv-47 的 1,374 条选轮，并对修订版
同批候选单独评估，后者有 275 条输入变化。两版沿用原标签。新语境可能改变
真实边际效用，结果不能用于正式验收或替代重新标注。未运行动态多轮检索。

使用上轮已完成 --miss-ablation --balanced-content 的 AutoDL 仓库和 mra 环境。
保留 semantic_v1_3 的训练文件及 reviewed_pairs_v14.json、history_v1_2 的训练文件、
expand_positive_v1 和 content_balance_v1 的 fit.semantic.jsonl.gz。只需新增
data/utility/retrieve_lifecycle/references_v1/ 下的 fit.inputs.jsonl.gz 和
internal.inputs.jsonl.gz。保持压缩字节原样。脚本会校验文件与样本身份、时间、
历史路径和分组。已同步本次代码后，在仓库根目录执行以下命令。

```bash
set -euo pipefail
PY=/root/miniconda3/envs/mra/bin/python
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
args=(--miss-ablation --balanced-content --reference-replay --seed 7 --epochs 16)
"$PY" -u -m utility.run_retrieve_v17 "${args[@]}" --check-only
"$PY" -u -m utility.run_retrieve_v17 "${args[@]}"
"$PY" -m zipfile -t result/utility/retrieve_v1_7_refs/conv-47_seed7.results.zip
```

只下载 `result/utility/retrieve_v1_7_refs/conv-47_seed7.results.zip`。
epoch_comparison.csv 的 view 列区分 original 和 revised，selected 均指原版选中轮次。
每组 epoch_predictions.jsonl 给出原版逐轮预测，reference_epoch_predictions.jsonl
给出修订版逐轮预测。history.jsonl 同时记录两版。权重保存在各组目录，未打包。
重复实验请使用新的 --output-root，避免覆盖已存在的结果。

## 历史 CONTENT 补充与等量采样

沿用下节漏选实验的所有数据，另将本地
`data/utility/retrieve_lifecycle/content_balance_v1/fit.semantic.jsonl.gz`
原样上传至 AutoDL 仓库同名路径。保留 `expand_positive_v1` 下的同名文件。

```bash
git pull --ff-only origin main &&
/root/miniconda3/envs/mra/bin/python -m utility.run_retrieve_v17 --miss-ablation --balanced-content --check-only &&
/root/miniconda3/envs/mra/bin/python -m utility.run_retrieve_v17 --miss-ablation --balanced-content --seed 7 --epochs 16
```

每轮 CONTENT 有历史、无历史各 453 组，EXPAND 各 291 组。历史 CONTENT
每轮保留全部 260 个含正例组，轮换 193 个无正例组。较上一轮方案新增
35 个含正例组，多抽 116 个原有无正例组。按组加权使历史 CONTENT 的正例
样本权重占比保持 1/3。三臂仍只改变 EXPAND 漏选代价。每轮样本量增加，
比较旧结果时需考虑优化步数变化。选轮和验证沿用原始 conv-47 的 1,374 条。
下载 `result/utility/retrieve_v1_7_content/conv-47_seed7.results.zip`。

本地可在保留原轨迹、图、冻结数据和 `content_balance_v1/reviews.json` 时运行
`python -m utility.build_content_balance`。每组至少一个节点取自该轮实际工具返回，
另两个优先从同次返回选取，其次从同对话图选取。历史只用轮前可见节点和路径。
依据问题、原文、参考答案和已有证据单轮判读了 35 个训练组，得到 37 条正例，
其中 27 条关键正例。尚未独立复标。其余 477 个训练组和 238 个内部评估组
仅备后续标注。`pending`、`audit` 和 `review` 文件均不进入训练和选轮。

## EXPAND 漏选代价消融

在 AutoDL 仓库根目录执行。沿用下文的 v1.7 三个数据文件和
`data/utility/retrieve_lifecycle/expand_positive_v1/fit.semantic.jsonl.gz`。
`--miss-ablation` 自带正例补充和历史、无历史 1∶1 采样，单独使用该选项。

```bash
git pull --ff-only origin main &&
/root/miniconda3/envs/mra/bin/python -m utility.run_retrieve_v17 --miss-ablation --check-only &&
/root/miniconda3/envs/mra/bin/python -m utility.run_retrieve_v17 --miss-ablation --seed 7 --epochs 16
```

三组固定 v1.7-A。A、B、C 的漏选回归梯度分别为基线的 1、2、3 倍。
对有历史和无历史 EXPAND，真实 Delta 为正且预测值小于等于零时，
将预测值相对零点多出的 Smooth L1 损失乘以对应倍数。零点处损失连续，
恰好等于零按漏选计算梯度。其余回归项、分类、组内差分、辅助监督、
复核边距、CONTENT 目标和选轮规则不变。验证仍按同一 3∶1 损失检查四项。

下载 `result/utility/retrieve_v1_7_miss/conv-47_seed7.results.zip`。
在 `epoch_comparison.csv` 中核对 `arm`、`head`、`miss_ratio`，
比较两类 EXPAND 的漏选数、关键漏选数、正效用保留率、错误放行数及
相对全部放行的损失。检查 CONTENT 是否退化。

## 新增历史 EXPAND 正例

在原 v1.7 的三个本地文件之外，另上传
`data/utility/retrieve_lifecycle/expand_positive_v1/fit.semantic.jsonl.gz`
至 AutoDL 仓库的相同路径。SHA256 为
`44550da6300371fa4941bbba2fb5c513b4efd31e8ead2c333e19964e4afa15dc`。
保留原压缩字节。其余复核材料仅留本地。

先同步与核验。以下命令不会训练模型。

```bash
git pull --ff-only origin main &&
/root/miniconda3/envs/mra/bin/python -m utility.run_retrieve_v17 --positive-expand --check-only
```

准备好启动训练时执行

```bash
/root/miniconda3/envs/mra/bin/python -m utility.run_retrieve_v17 --positive-expand --seed 7 --epochs 16
```

下载 `result/utility/retrieve_v1_7_positive/conv-47_seed7.results.zip`。
该模式已包含 1∶1 采样，与下文 `--equal-expand` 对照互斥。

补充包只用五个拟合会话，共 35 道问题，每题一个真实轮前状态，
同一 Cue 下三个实际存在的 Tag。9 组的主路径在当轮调用，7 组在当轮
候选中可见、后续调用，19 组在当轮可见但轨迹未调用。对后两类用
匹配轨迹的归档图回放，考查当时若展开会新增什么。每组另两项为图中对照。
按改写文本逐项判断，包含 30 个单正例组和 5 个双正例组。使用参考信息
定向寻找机会，不能据此估计线上正例比例。判分来自本次单人次语义复核，
未经独立复标。conv-26/41 使用各自轨迹归档图，不参与 v1.4 前后配对。

本地 `python -B -m utility.build_expand_positive` 使用已完成的 `reviews.json`
重放归档，核对问题、轮前历史、路径可见性、节点集合及重复输入，生成补充包、
`audit.jsonl.gz` 和 `manifest.json`。新增行的 `seq` 指向轮开始，实际调用事件号
另存于审计文件。路径来源、展开结果、参考答案、判分与理由均不可作模型特征。
该补充包与先前待标注池存在交集，不要直接拼接两者。

已标注历史 EXPAND 池从 555 组增至 590 组，无历史 872 组。每轮双方各 291 组，
历史组包含所有 202 个含正例组和轮换的 89 个全非正组，共 249 条正例、106 条
关键正例。保留原 v1.7 历史 EXPAND 的加权正例比例 209/582，常规目标中
两类组权重分别约 1.259 和 0.412。维持原 43 项边距、CONTENT 采样、
阈值、选轮规则和 1,374 条 conv-47 验证记录。训练集总计 11,406 条，
每轮使用 4,011 条。检查 `run.json` 的补充包哈希和 `history.jsonl` 的
`training_mix.exposures.expand_history`。

## 历史与无历史 EXPAND 的 1∶1 对照

**立即可跑的采样对照**使用下文 v1.7 的三个已核验文件。在 AutoDL 仓库根目录执行

```bash
git pull --ff-only origin main &&
/root/miniconda3/envs/mra/bin/python -m utility.run_retrieve_v17 --equal-expand --check-only &&
/root/miniconda3/envs/mra/bin/python -m utility.run_retrieve_v17 --equal-expand --seed 7 --epochs 16
```

下载 `result/utility/retrieve_v1_7_equal/conv-47_seed7.results.zip`。核对各组
`history.jsonl` 内的 `training_mix.exposures` 和 `epoch_comparison.csv`。
保持原有 1,374 条内部验证记录、判定阈值与选轮规则。每轮无历史 EXPAND
291 组，历史 EXPAND 从 194 组增加到 291 组，轮内不重复。CONTENT 采样不变。
原来已每轮使用全部 167 个含正例的历史 EXPAND 组，新增 97 组均不含正例。
为保持该子集原来的加权正例比例，常规目标中含正例组权重为 1.5，
全非正组为 1.5 × 27/124，其他组权重为 1。另加的复核边距项沿用原计算。
每轮总行数从 3,720 增至 4,011，优化步数也会变化。此对照不会新增已标注正例。

**另行扩建的待标注池**由本地 `python -B -m utility.build_expand_balance` 生成。
依赖原始轨迹归档、LoCoMo 数据与 v1.3 训练文件。生成目录为
`data/utility/retrieve_lifecycle/expand_balance_v1/`。原有文件保持不变。

| 范围 | 原历史组 | 新增历史组 | 合计历史组 | 无历史组 | 历史问题数 |
| --- | ---: | ---: | ---: | ---: | ---: |
| fit 五个会话 | 555 | 317 | 872 | 872 | 304 → 375 |
| internal 单独的 conv-47 | 12 | 134 | 146 | 146 | 10 → 74 |

新增组使用一次真实导航调用及同一 Cue 下的两条图路径，固定同一轮前状态。
选样优先考虑有新节点、尚未走过的路径。重复访问保留实际历史，不指定正负。
每个范围的 `*.inputs.jsonl.gz` 包含原有和新增的 EXPAND 候选，均无标签。
只有 `operation` 和 `inputs` 可参与推理。新增组的 `*.audit.jsonl.gz` 用于检查
实际调用和节点 ID，`*.review.jsonl.gz` 仅供盲审，提供参考答案与各路径
实际可返回的带日期改写，不提供实际调用选项。不要把这两份文件当成模型输入。
须按 v1.3 语义独立复核 Delta、七因子和关系后才能用于训练或评估。
`manifest.json` 的新增 gold 来源统计在选样后计算。命中原发言 ID 不能证明
具体改写包含答案，也不能据此判定其他路径没有桥接价值。

## v1.7 效用头消融与路径证据

在 AutoDL 仓库根目录运行。以下命令依次完成数据核验、A/B/C 三组
RETRIEVE-only 训练和汇总。每组独立初始化，默认 seed 7、16 轮、
batch 60、hidden 384、6 个注意力头、学习率 0.0001。

```bash
git pull --ff-only origin main &&
/root/miniconda3/envs/mra/bin/python -m utility.run_retrieve_v17 --check-only &&
/root/miniconda3/envs/mra/bin/python -m utility.run_retrieve_v17 --seed 7 --epochs 16
```

需要原 AutoDL BGE 快照以及 `data/utility/retrieve_lifecycle/` 下的三个本地文件。

- `semantic_v1_3/train.semantic.jsonl.gz` 提供候选、问题、已有证据及监督。
- `semantic_v1_3/reviewed_pairs_v14.json` 提供 43 条已复核训练边距目标。
- `history_v1_2/train.semantic.jsonl.gz` 也可放在 `history_v1_2/release/`。
  只从旧版恢复决策前已经探索的 Cue–Tag 对。校验文件哈希、候选身份、
  问题、轮次、事件序号和对应的 CONTENT 文本。缺失时不能用空路径代替。

EXPAND 保留原有路径，CONTENT 在 2,259 条拟合候选和 75 条内部留出候选上
补回历史路径。这些候选原本均已有可见 Content。每个 Cue–Tag 绑定为一项，
已探索路径只说明曾经探索，不代表已经选中其内容。沿用 v1.3 标签，
未针对补充后的状态重新判分。主比较限于本次同输入的三个实验组。
conv-47 仅用于内部选轮，正式验证和测试不参与。

| 组 | 进入最后一个线性层的特征 | 默认维数 |
|---|---|---:|
| A | 融合隐藏表示、预测七因子 | 391 |
| B | 融合隐藏表示、预测七因子、六类预测关系概率 | 397 |
| C | 预测七因子、六类预测关系概率 | 13 |

三组使用同一套 v1.4-A 损失和 v1.5 选轮方式。关系概率来自模型 softmax，
不使用真实标签作为输入。动作始终按 delta > 0 决定。没有通过四项检查时，
保存的模型仅用于诊断。启动器拒绝覆盖旧运行，可用 `--output-root` 指定新目录。

下载 `result/utility/retrieve_v1_7/conv-47_seed7.results.zip`。先看
`epoch_comparison.csv` 中 selected=True 的四个分项，特别是
`history_RETRIEVE_EXPAND` 的 admitted、false_admit、critical_missed、
positive_retention 和 regret_3_to_1。passed_slices=4 表示四项均通过。
再看各组目录的 validation_metrics.json、validation_predictions.jsonl 和
epoch_predictions.jsonl，检查预测关系概率、七因子误差、动作与关系方向分歧。
history.jsonl 记录逐轮采样与选轮，run.json 和 train.log 用于核对配置。
权重保留在 AutoDL 的 `conv-47_seed7/{A,B,C}/model.best_internal.pt`。

## v1.5 关系监督、同状态排序与路径误放

在 AutoDL 仓库根目录运行一组 RETRIEVE-only 实验。沿用 v1.4-A 的
训练数据和索引，均放在 `data/utility/retrieve_lifecycle/semantic_v1_3/`
下，文件名为 `train.semantic.jsonl.gz` 和 `reviewed_pairs_v14.json`。
使用相同的本地 BGE 快照，重新初始化模型。conv-47 仍只用于内部选轮。

```bash
git pull --ff-only origin main &&
/root/miniconda3/envs/mra/bin/python -m utility.train_retrieve_v1 --arm rewrite --v15 --check-only &&
SEED=7 EPOCHS=16 bash utility/run_retrieve_v1.sh v15
```

下载 `result/utility/retrieve_v1_5/conv-47_seed7.results.zip` 即可。
包内含日志、run.json、history.jsonl、validation_metrics.json、
validation_predictions.jsonl 和 epoch_predictions.jsonl。最后一个文件
每行记录轮次及一条内部验证预测，便于重放选轮和相同放行数量下的排序。
模型权重留在 AutoDL。已存在同名运行目录时启动脚本会停止。

保留 A 组 43 条已核实历史关键正例的 0.02 边距、0.05 权重和原三元组。
不启用 B/C 的跨历史差分，不改变标签、网络结构、输入或 delta > 0 放行规则。
以下系数是首轮实验设置。

1. 辅助关系交叉熵中 partial、bridge 类权重分别为 1.5、2，其他类为 1。
2. 每个同问题、同操作、同状态三元组内，枚举所有标注正例与非正例的组合。
   令 g 为预测正例效用减预测负例效用，增加权重 0.15 的
   `softplus(-4g)/4`，对批内有效配对取平均。全正或全负组不产生排序项。
3. 每个含非正例的 EXPAND 组只取预测效用最高的非正例。对预测值的正部
   施加目标为零、beta 为 0.1 的 Smooth L1，按这些组平均，权重 0.05。
4. 优先选择通过 v1.4 四切片检查的轮次，再优先连续通过的轮数，最多计三轮。
   各轮取四切片关键召回与正效用保留率中的最低值，上限 0.95。按本轮值
   占 75%、最近至多三轮中的最低值占 25% 排序，越高越好。平局时依次
   最小化四切片中相对全部放行的最大 3:1 损失差、两操作平均 3:1 损失、
   整体 MAE，完全相同保留较早轮次。没有通过轮次时，仅保存诊断参考。

history.jsonl 同时记录新旧选轮排序值、关系分类计数及召回、负例误放率和
组内正负排序准确率（平分计半）。本次单组训练用于评估合并效果。可在相同
预测上单独比较两种选轮规则。正式验证、测试及 WRITE 联合训练仍未启动。

## v1.4 真实历史对照实验

沿用 v1.3 的模型结构、输入、训练文件、三元组采样、动作阈值和内部留出。
三个实验只增加下表中的训练监督。v1.3 原标签中复核有争议的记录仍在
原始三元组中。复核结果单独保存，不自动用复判分数覆盖历史版本。

| 实验 | 额外监督 |
|---|---|
| A | 已核实的有历史关键正例，增加权重 0.05 的平均 `relu(0.02 - predicted_delta)` |
| B | 同一问题、操作、候选在两个真实时点的效用差，增加权重 0.10、beta 0.1 的 Smooth L1 |
| C | 同时使用 A 与 B |

将本地 `data/utility/retrieve_lifecycle/review_v1_4/reviewed_pairs_v14.json`
单独传到 AutoDL 的 `data/utility/retrieve_lifecycle/semantic_v1_3/`，与下节
的 `train.semantic.jsonl.gz` 放在一起。只需额外传这个索引。训练入口校验两份
文件的 SHA256、训练分区、候选一致性、时序和标签。先在仓库根目录执行

```bash
git pull --ff-only origin main
PYTHON=/root/miniconda3/envs/mra/bin/python
"$PYTHON" -m utility.train_retrieve_v1 --arm rewrite --v14 C --check-only
for arm in A B C; do
  SEED=7 bash utility/run_retrieve_v1.sh "$arm" || break
done
```

结果分别保存到 `result/utility/retrieve_v1_4_{A,B,C}/`。对照为同 seed 的
v1.3 rewrite。A 的边距只进入训练损失。所有实验的放行规则仍是 delta > 0。
B/C 按操作分别将正转正、正转跳过的配对曝光调为 1:1，多数组逐轮轮换。
每对两个端点额外前向计算一次，只计算差分损失，不拼入三元组，也不增加
优化步数。每轮日志中的 fit_rows 只统计原有三元组，另报 pair_counts、
pair_distinct_groups、pair_exposures 和 margin_targets。配对按两端之差监督，
没有人为设定分差或强迫动作翻转。

本次索引中有 43 个边距样本、71 对真实决策。EXPAND 的正转正与正转
跳过分别有 7 和 15 对，每轮各取 7 对。CONTENT 分别有 5 和 44 对，每轮
各取 5 对。因此 B/C 每轮合计增加 24 对、48 条端点曝光。16 轮覆盖所有配对。
正转正只有 12 对，来自 conv-30/43。正转跳过还包括 conv-44。小样本对照
不能用于推断其他会话的效果。conv-26/41 的归档图与指定 baseline 存在版本
差异，两者都没有进入新增配对。v1.3 的原始三元组仍包含这两个会话。

新增监督仅使用五个拟合会话中经过核验的记录。检查真实轨迹的初始决策与
后续轮次决策、轮前可见节点和已探索路径，要求候选在两次都实际出现。
逐节点核对 `data/locomo/MRAgent_baseline` 的文本、来源、标签、时间及
关键词与原发言人组成的路径，核对 LoCoMo 原文与改写。排除历史有歧义、
原文不匹配或复判存在明显分歧的记录。没有以删除、插入、拼接或调换节点
的方式制造历史。轨迹使用 v1.3 的可见改写投影，原话只用于离线核实。

新实验选轮时，先检查 EXPAND 与 CONTENT 各自有、无历史的四个切片。
每个切片的关键召回、正效用保留率均至少 0.95，且 3:1 损失低于全部放行，
才记为 `slice_checks_pass=true`。同一档内按两操作平均 3:1 损失、整体
MAE 选择。若全程未通过，保存的最优轮只供诊断。比较时同时按原选轮规则
回看 history.jsonl，分开报告训练变化和选轮变化。四切片检查不替代关系、
校准、跨种子及跨会话评估。暂不进入联合训练。

## v1.3 按改写节点重新标注

通过 Git 同步训练代码。单独将本地
`data/utility/retrieve_lifecycle/semantic_v1_3/train.semantic.jsonl.gz`
放在 AutoDL 仓库的同一相对路径，保留压缩字节。文件 SHA256 为
`54b2fb770246bbad8e8a94a9f138e52b12ab969d27ea66f96c5514ecddca8ea4`。
在 AutoDL 仓库根目录运行以下命令。

```bash
git pull --ff-only origin main
/root/miniconda3/envs/mra/bin/python -m utility.train_retrieve_v1 --arm rewrite --check-only
SEED=7 bash utility/run_retrieve_v1.sh rewrite
```

保留 v1.2 的 4,225 组三元组、候选顺序和会话边界。五个拟合会话共
11,301 条，conv-47 内部留出 1,374 条。两部分分别按相同规则重标。
正式验证和测试未参与。新旧内部留出的输入和标签不同，跨版本指标不可直接
归因于训练方法。对照需要在相同的可见输入与标签上重新评测。

- CONTENT 只编码问题、候选改写文本及发言日期、当前可见的改写节点和日期。
  原始发言、同源兄弟节点、标签及参考答案均不能为当前节点补充事实。
  发言日期可用于消解相对时间，不能直接充当事件日期。
- EXPAND 编码问题、Cue 和 Tag、已见节点和已探索路径。路径可能返回的
  节点只供离线判断新增价值。所用节点取自当次轨迹匹配的归档图，不能保证
  下一次在线改写产生相同内容。无法唯一核实的历史引用不补全，由此有
  38 个拟合组和 1 个内部留出组转为空历史。
- 139 批 Codex 盲评覆盖全部 12,675 条。另有 594 条二审，包含关键标签
  翻转、短正例和有疑问的标注。对动作分歧及大幅分差逐条裁决。相同可见
  输入统一监督。仍可能存在语义误判。本地同目录的 `changes.csv`、
  `lineage.jsonl.gz`、`adjudication.csv`、`summary.json` 用于追溯。
- 原始拟合池的 4,407 条历史记录含 511 条正例。每轮保留全部 392 个
  含正例的历史组，轮换 104 个全跳过历史组和 744 个空历史组。共
  3,720 条，历史占 40%，历史正例 511/1,488，关键正例 249 条。
  每轮不重复抽组，默认 16 轮覆盖全部拟合组。内部留出不做重采样。

结果保存到 `result/utility/retrieve_v1_3_rewrite/`。损失、动作阈值和选轮规则
沿用 v1.2.1。优先核对 129 条内部留出历史样本的关键召回、正效用保留率、
分操作漏判和相对全部放行的效用损失。两种操作各有 10 条历史关键正例。
本阶段只运行 RETRIEVE，全部验收指标通过后再考虑联合训练。

## v1.2.1 历史样本配比实验

训练代码通过 Git 同步。AutoDL 只需单独准备一份标注数据。使用本地
`data/utility/retrieve_lifecycle/history_v1_2/release/train.semantic.jsonl.gz`，
放到 AutoDL 仓库的 `data/utility/retrieve_lifecycle/history_v1_2/`。
脚本也兼容保留 `release/` 子目录。两组都校验同一文件的 SHA256
`3ee9bacc6d3503b27bb4438790b82e2d5b2bca2ef38c521cb26243771307b57a`。

在 AutoDL 仓库根目录运行以下命令。

```bash
git pull --ff-only origin main
PYTHON=/root/miniconda3/envs/mra/bin/python
"$PYTHON" -m utility.train_retrieve_v1 --arm history --check-only
"$PYTHON" -m utility.train_retrieve_v1 --arm resample --check-only
SEED=7 bash utility/run_retrieve_v1_2_1_history.sh
SEED=7 bash utility/run_retrieve_v1_2_1_resample.sh
```

两组仅训练 RETRIEVE，固定留出 conv-47 的 1,374 条原始候选。
history 使用 11,301 条拟合池，每轮保留含正例的全部 409 个历史组，
轮换 135 个全跳过历史组和 816 个无历史组，轮内不重复。
resample 只用文件开头原 v1.1 的 8,820 条，其中 7,446 条拟合。
它重复抽取已有历史组，匹配主实验的操作和组内正例数，使用相同的无历史组。
两组的会话分布和关键正例数可能不同。

每轮实际训练 4,080 条，历史占 40%，其中正效用 561/1,632。
主实验每轮保留 209 条历史关键正例。默认 16 轮，每批 60 条，每轮 68 步。
结果分别写入 `result/utility/retrieve_v1_2_1_history/` 和
`result/utility/retrieve_v1_2_1_resample/`。检查 `history.jsonl` 的
`training_mix`、`history_RETRIEVE_EXPAND` 和 `history_RETRIEVE_CONTENT`，
重点看关键漏判、正效用保留率和 3、5、10 倍漏判代价。选轮规则仍沿用 v1.1，
选中轮次不代表可以进入联合训练。

## v1.1 语义标注训练

在 AutoDL 仓库根目录将 `train.semantic.jsonl.gz` 放在
`data/utility/retrieve_lifecycle/semantic_v1_1/`，保留发布时的压缩字节。
使用之前 WRITE v9 的 mra 环境和相同 BGE 快照，无需下载模型或调用 Judge。

```bash
/root/miniconda3/envs/mra/bin/python -m utility.train_retrieve_v1 --check-only
bash utility/run_retrieve_v1.sh
```

脚本只读训练集，对比 SHA256，并直接读取 v1.1 已修订的 SOURCE。
首轮从头初始化 RETRIEVE 模型，复用生命周期骨干，EXPAND 与 CONTENT
共用六类关系和相同的效用头。训练目标包含连续效用、正负方向、七因子、
关系分类和同组三个候选的效用差，允许同组多个正例或全部跳过。
每批 60 条，按完整三元组取样。推断时严格按 delta > 0 决定动作。

默认在原训练集内部整段留出 conv-47，其他五个会话共 7,446 条用于拟合。
内部验证 1,374 条，按两种操作平均的 3:1 效用损失最小选轮次，同分取
总体 MAE 更低者。3:1 只是首轮实验假设。报告同时包含全部准入的基线、
关键召回和分操作、分历史状态指标。这里没有使用正式验证会话 42/48
或测试会话 49/50，不能将内部指标当作最终测试成绩。

结果放在 `result/utility/retrieve_v1_1/conv-47_seed7/`，同级 results.zip
仅含日志、配置、逐轮指标及内部验证预测，权重留在 AutoDL。审查指标并
冻结轮次后，可用 `HOLDOUT=none EPOCHS=已确定的整数 bash utility/run_retrieve_v1.sh`
在全部 8,820 条上重新拟合，输出到 none_seed7。此流程不加载 WRITE 权重，
也不进行联合训练、在线检索或测试集评估。

## v1 弱监督构造

在仓库根目录执行 `python -m utility.build_retrieve_lifecycle_data`。程序直接读取
`data/utility/trace/locomo_retrieval_trajectory.tar.gz`、`data/dataset_locomo.json`
和 `utility/locomo_write_lifecycle_split_v6.json`，无需下载模型或调用 API。
默认输出目录为 `data/utility/retrieve_lifecycle/v1`，随机种子为 7。

| 文件 | 会话 | 非对抗题 | EXPAND 组 | CONTENT 组 | 总行数 |
|---|---|---:|---:|---:|---:|
| train.jsonl.gz | 26、30、41、43、44、47 | 836 | 1,062 | 1,878 | 8,820 |
| test.jsonl.gz | 49、50 | 314 | 409 | 777 | 3,558 |

每行一个操作候选。相邻三行共享 `group_id` 和决策前状态，组内顺序随机。
两份数据的两种操作均为 1 个 natural 配 2 个 constructed。类别 5 单独排除。
压缩包只含验证会话 48，未提供 42。两者都不用于训练或测试。
测试集衡量同一候选构造规则下的跨会话判别，不能外推线上自然比例下的
Precision 或停止阈值。不要用测试集调参。

## 读取

```python
import gzip
import json
from itertools import groupby

with gzip.open("train.jsonl.gz", "rt", encoding="utf-8") as f:
    for group_id, rows in groupby(map(json.loads, f), key=lambda r: r["group_id"]):
        batch = list(rows)
        operation = batch[0]["operation"]
        inputs = [row["inputs"] for row in batch]
        targets = [row["supervision"]["weak_label"] for row in batch]
        assert len(batch) == 3 and sum(targets) == 1
```

只将 `inputs` 用作模型特征，`operation` 用于显式路由。其他字段只用于分组、
审计或监督。切勿把整条 JSON 编码给模型。问题编号从 1 开始，`seq` 对应
原始轨迹事件。原图由会话编号和 `cache_sha256` 对应的文件名定位，
`manifest.json` 另记文件本身的 SHA256。`questions.jsonl` 记录逐题统计。

## 监督语义

- `natural` 为轨迹中实际展开或实际出现的候选，且来源匹配 QA 标注
  (`gold_origin`) 或教师最终引用 (`teacher_citation`)。后者可能来自答错的轨迹。
  `fine_pool` 包括教师看到但未保留的标注来源，不能解读为逐条模仿教师。
  标注对应原始发言，不能保证拆分后的每个原子事实都正确。每题每个来源至多
  选择一个自然 Content，优先显式引用、精筛保留、再比较词面重合。
- EXPAND 输入仅含当前问题、此前可见证据、已展开路径及一个 Cue–Tag。
  实际返回节点仅在 `audit` 中。路径须返回尚未见过的受支持来源。
  两个对照取自该 Cue 下未实际展开、未关联受保护来源的真实路径。
  无法配齐时跳过该组。初始辅助决策使用空证据状态，导航轮使用轮前
  可见的用户证据及工具观察，同轮并行调用互不可见。
- CONTENT 使用图中原始的 `cues/tag/text/raw_text/time`，分别映射为
  `cues/tag/content/source/time`。只有发言编号时，还要在观察中核对原文。
  对照优先来自同一步候选池，不足时从同会话原图补齐。排除参考证据、教师引用、
  精筛保留来源及已见证据。两个对照来自不同来源。
- `constructed_hard` 和 `constructed_other` 用启发式相关度选取，难度未经人工确认。
  `audit.in_trace_pool` 对 EXPAND 表示初始路径池或已执行路径，对 CONTENT
  表示该步实际候选池。共 270 个训练对照、99 个测试对照来自池外原图。
- `weak_label` 是弱监督二分类或组内排序目标。对照仍可能有用。严禁将 0/1
  当成连续边际效用或直接推导七维因子。正式效用训练需要独立 Judge。
  组内改变的是候选，并非同一候选的状态翻转。数据没有独立 STOP 标签。
