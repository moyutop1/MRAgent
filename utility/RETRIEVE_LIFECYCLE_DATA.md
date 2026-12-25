# RETRIEVE v1 配对数据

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
