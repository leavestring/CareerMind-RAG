# CareerMind · 大学生求职与成长助手

[English](README.md) · [简体中文](README.zh-CN.md)

CareerMind 是面向大学生的检索增强求职助手，支持对比实习与校招岗位、核对学历和到岗等条件、准备简历和面试。回答可以追溯到所用的招聘快照或求职资料。

## 工作原理

1. **建索引**。解析并清洗文档，沿段落和句子边界切分，保留有限重叠，用多语言 E5 生成向量，并将来源元数据与向量存入本地 Qdrant。
2. **规划查询**。根据意图路由，拆分多岗位或多考点问题，提取用户的岗位硬条件，按规则扩写查询。明确冲突的岗位会被排除，缺少条件的岗位标为待核实。
3. **召回与排序**。对原问题运行 BM25、向量召回，命中扩写规则时增加一路向量召回。用 RRF 合并候选，再进行 BGE 重排。最终排序使用归一化后的 BGE 分数和 RRF 分数，权重分别为 55% 和 45%。
4. **组装证据与回答**。在适用场景为命中子块补充有限长度的父上下文。生成或摘录带引用的答案，并核对引用和时长条件。

项目提供中文 Web 界面、CLI、批量文档导入和评测脚本。生成支持 Windows x64 上的本地 Qwen，也支持兼容 OpenAI 接口的服务。

## 快速开始

以下命令使用 Windows PowerShell 和 Python 3.13，在项目根目录执行。

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -X utf8 scripts\load_documents.py
.\.venv\Scripts\python.exe -X utf8 scripts\split_documents.py
.\.venv\Scripts\python.exe -X utf8 scripts\embed_chunks.py
.\.venv\Scripts\python.exe -X utf8 scripts\web_app.py
```

打开 [本地 CareerMind](http://127.0.0.1:8765)，可以提问 **「我学会计，在杭州，每周能到岗三天，运营和财务实习都能看。」**

- 公开演示包含 15 份带来源的短摘要。招聘资料是历史快照，投递前请核对企业原页。
- 首次建索引或检索重排会下载固定版本的模型文件。首次使用本地生成时，还会下载约 1.1 GB 的 Qwen 模型和 llama.cpp 运行时。
- API 模式会把问题和选中的证据发给配置的服务商。证据需要留在本机时可使用本地模型。
- 可在 Web 页面导入自己的资料，也可放入 `data/raw/` 后重新执行入库流程。

### CLI 和评测

```powershell
.\.venv\Scripts\python.exe -X utf8 scripts\ask.py "上海大学的大学生求职简历样例中，教育背景怎么排？"
.\.venv\Scripts\python.exe -X utf8 scripts\search_documents.py "杭州应届核算会计要求哪些专业？" --compare
.\.venv\Scripts\python.exe -X utf8 -m unittest discover -s tests
```

公开演示带有 4 道排序题和 12 道问答题。完成入库后可用[检索评测脚本](scripts/evaluate_retrieval.py)和[问答评测脚本](scripts/evaluate_answers.py)运行。重放历史消融需要对应的完整语料和题集。

## 迭代与实测对比

开发阶段的基准使用 46 份资料和 1,034 条向量。公开演示使用规模较小的语料。以下结果按所列对照方式和样本量解读。

### 16 道固定业务题的端到端验收

| 指标 | 朴素 RAG | 向量召回 + BGE | 当前流程 |
| --- | ---: | ---: | ---: |
| 端到端验收通过 | 3/16 | 3/16 | **16/16** |
| 有答案的题通过 | 3/12 | 3/12 | **12/12** |
| 资料不足题正确处理 | 0/4 | 0/4 | **4/4** |
| 命中预期证据规则 | 17/17 | 17/17 | 17/17 |

这批题检查必要事实、引用、岗位匹配状态和资料不足处理。三组都召回了预期证据，主要收益来自用这些证据完成更符合业务要求的回答。

### 排序和功能消融

| 改动 | 样本量 | 前 → 后 |
| --- | --- | --- |
| 首次加入 BGE 重排 | 首批语料上的 12 道排序题 | Hit@5 **10/12 → 11/12**，MRR@5 **0.683 → 0.686**。 |
| 多路召回与最终重排 | 16 道排序题 | 纯向量 → RRF + BGE 的 Hit@5 均为 **14/16**，MRR@5 **0.731 → 0.736**。同题下旧版向量 + BGE 为 **0.752**。 |
| 规则 Query 扩写 | 16 道排序题 | 开启扩写后 Hit@5 **15/16 → 14/16**，MRR@5 **0.7573 → 0.7365**。 |
| 规则路由与子查询拆分 | 6 道题，8 条证据规则 | 前五证据覆盖均为 **8/8**，按规则计的 MRR@5 **0.7708 → 0.7917**。 |
| 岗位条件预筛 | 3 道条件冲突专项题 | **0/3 → 3/3**，覆盖每周出勤、暑期规则和毕业届别冲突。 |
| 局部父上下文扩展 | 16 道问答题 | 两组均 **16/16**，有 **1/16** 道题触发扩展，总入选证据 **10,144 → 14,385 字符**。 |

[历史评测数据](benchmarks/historical-results.json) · [朴素基线对照脚本](scripts/evaluate_naive_baseline.py) · [Query 消融脚本](scripts/evaluate_query_optimization.py)
