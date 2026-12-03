# CareerMind · 大学生求职与成长助手

[English](README.md) · [简体中文](README.zh-CN.md)

CareerMind 是面向大学生的检索增强求职助手，支持对比实习与校招岗位、核对学历和到岗等条件、准备简历和面试。回答可以追溯到所用的招聘快照或求职资料。

## 数据集与技术文章

- [Hugging Face · CareerMind 求职 RAG 评测样例](https://huggingface.co/datasets/leavestring/careermind-job-rag-synthetic)：包含 8 篇合成资料、12 道带证据标注的中文评测题和双语数据集卡。这批样例不是下文历史实验的原始题集。
- [《检索到了，为什么还是答错？》](https://huggingface.co/datasets/leavestring/careermind-job-rag-synthetic/blob/main/careermind-rag-case-study.md)：中文正文附英文摘要，对比朴素 RAG、仅加 BGE 重排和完整业务流程。

## 招聘数据时效与周更

ChatGPT Dot 在云电脑上按周维护仓库招聘数据：复核雇主官方岗位页，并补充相关岗位。新增或修改的记录会重新走来源登记、摘要清洗、分块、E5 向量化与 Qdrant 建库，回归验证通过后才更新 GitHub。不提交生成的索引或模型权重。

明确询问「现在能投什么」时，CLI 和网页不调用生成模型，把最近 7 天经官方核验开放且符合条件的岗位，与「待核实线索」分开展示；已截止或关闭的岗位不进入这两类。普通 RAG 回答引用了未核实或已关闭的岗位快照，也会附上状态说明。用完整名称或岗位编号询问「这条还能投吗」时，当前按需核验试点支持库内指向 Apple 官方详情页的固定链接；无法确认就明确标为未核实。即时检查不会直接改共享语料，数据和索引由周更流程更新。

历史快照适合作为面试准备资料，不代表岗位当前可投。只有近期有雇主明确证据的岗位才按可投处理；网页打不开或信息不足标为「未核实」，不等于已关闭。明确过期且没有参考价值、也不被回归用例依赖的岗位可以从当前语料中移除；有价值的历史快照和固定评测题保留，不与当前招聘混用。

## 工作原理

1. **文档加载与清洗。** 可在网页导入文件，也可将文件放进 [`data/raw/`](data/raw/)。[文档加载器](scripts/load_documents.py) 支持 PDF、DOCX、Markdown、HTML、Jupyter Notebook 和 TXT，清洗正文，保留可用的来源、页码或单元格位置，再写入 `documents.jsonl`。扫描件需要先做 OCR。
2. **切分与入库。** 优先沿段落和句子边界切分，保留有限重叠，生成 `chunks.jsonl`。[Multilingual E5 Small](https://huggingface.co/intfloat/multilingual-e5-small) 将文档片段和查询编码为 384 维向量。本地 Qdrant 存储文档向量及来源元数据。
3. **查询与召回。** 按意图路由，拆分多岗位或多考点查询，按需预筛岗位硬条件。使用 BM25 和原始查询向量两路召回，命中规则时加入扩写查询的向量召回，随后用 RRF 合并候选。
4. **重排。** [BGE Reranker Base](https://huggingface.co/Xenova/bge-reranker-base) 对每组查询和候选片段打分。最终排序结合归一化后的 BGE 和 RRF 分数，权重分别为 55% 和 45%。
5. **带引用回答。** 按需为选中的片段补充父上下文，再根据证据组织答案并附上出处。生成可使用[本地 Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF)，也可使用兼容 OpenAI 接口的服务。

E5 和 BGE 通过 ONNX Runtime 在本地 CPU 上运行。仓库包含模型调用代码，固定版本的权重在首次使用时下载到 `models/` 缓存。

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

- 公开演示包含 18 份带来源的短摘要。投递前请核对企业原页。
- Windows x64 和 Linux x86_64 上首次使用本地生成时，会下载约 1.1 GB 的 Qwen 模型和 llama.cpp 运行时。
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

## 许可证

CareerMind-RAG 的原创代码采用 [MIT 许可证](LICENSE)。
第三方模型权重和原始资料遵循各自的条款，示例语料的出处见[来源清单](data/sources.json)。
