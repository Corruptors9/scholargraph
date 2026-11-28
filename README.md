# ScholarGraph

**Graph-Enhanced Retrieval and Question Answering for Scientific Literature**

面向科研文献的知识图谱增强检索与可溯源问答系统。基于 CSO、真实 Acemap 快照和开放论文全文，支持中英文问题、混合召回、图路径解释、年份及实体约束，以及带原文引用的 DeepSeek RAG。检索实验使用固定语料；生成结果和模型评阅均保存可校验的响应。

当前文献库包含 **799 篇论文、571 篇有可用摘要的论文、20 篇开放全文、1,891 个证据片段**，连接 **362 个 CSO 概念**。20 篇论文的摘要从原始 PDF 第一页抽取；8 条会议引文式“摘要”被排除为证据。原始 API 响应保持不变。

**当前实验没有证明图重排整体优于混合检索。** 系统提供可用的检索、证据图和引用问答，并保留对照、消融、负结果及不确定性。模型辅助标注与外部原始相关性判断分别报告。

## 运行与复现

下面的命令集中列出环境、演示、数据重建、评估和校验流程。Windows PowerShell 在仓库根目录执行；Linux/macOS 将 `.venv\Scripts\python.exe` 替换为 `.venv/bin/python`。

### 安装与启动

需要 Python 3.10+。首次安装会下载依赖和固定版本的多语言嵌入模型；模型保存在忽略的 `runtime/model_cache/`，没有提交数百 MB 的权重。已有 GPU PyTorch 可以复用，CPU 也能运行。

```powershell
python scripts/setup.py --download-model
$taskPython = ".\.venv\Scripts\python.exe"
& $taskPython app.py serve --port 8765
```

打开 `http://127.0.0.1:8765`。当前机器已经准备好环境与模型，也可双击 `run_demo.bat`。服务仅监听本机。

问答密钥在本地 `.env` 中配置。安装脚本只在文件不存在时从 `.env.example` 创建，不会覆盖已有配置。使用 `LLM_API_KEY`、`LLM_BASE_URL`、`LLM_MODEL`；当前验证的服务为 DeepSeek，模型为 `deepseek-flash`。密钥不会传给浏览器，不会写入响应快照，也不会提交 Git。更改配置后重启服务。

### 单条检索与问答

```powershell
& $taskPython app.py health
& $taskPython app.py search "dense passage retrieval" --method graph --output runtime/search.json
& $taskPython app.py search "papers on question answering by Danqi Chen since 2020" --method hybrid
& $taskPython app.py ask "Query2doc 如何利用大语言模型进行查询扩展？" --output runtime/answer.json
& $taskPython app.py ask "Compare Query2doc and locally trained word embeddings as query expansion methods." --output runtime/comparison.json
```

`ask` 默认优先重放与问题、证据、模型和提示词完全相同的保存响应，缺失时调用 API。`--llm-mode replay` 禁止 API 调用，缺少精确快照时明确报错；`--llm-mode live` 显式重新采集。没有证据时直接返回证据不足。

### 无模型下载的本地检索

仓库也包含独立的 LSA 投影与索引，不加载神经嵌入模型：

```powershell
python scripts/setup.py --minimal
$taskPython = ".\.venv\Scripts\python.exe"
& $taskPython app.py serve --encoder lsa --port 8765
& $taskPython app.py search "query expansion" --encoder lsa --method graph
```

LSA 是明确标注的备用编码器，与已报告的多语言 MiniLM 结果不同。主评估使用 `sbert`。问答页面勾选“使用保存的示例回答”，再点击示例按钮，可直接展示已保存的 MiniLM 问答，不调用 API；界面会标明其编码器与保存状态。重新对任意新证据生成回答仍需 API。

### 重建语料和索引

所有原始来源已包含在 `data/` 中，通常不需要重新下载：

```powershell
& $taskPython app.py build
& $taskPython app.py index --encoder sbert
& $taskPython app.py index --encoder lsa
& $taskPython app.py verify
```

只有开放 PDF 缺失时才运行下面的下载命令，再重建语料和索引。脚本只访问清单中固定的 20 篇 ACL 开放论文，保存原始字节、来源、许可和 SHA-256。

```powershell
& $taskPython scripts/collect_fulltext.py
```

### 复现评估与测试

使用已经完成的标注和模型响应重放，不产生 LLM 请求：

```powershell
& $taskPython app.py evaluate --qa --llm-mode replay
& $taskPython scripts/benchmark_cisi.py
& $taskPython scripts/check_all.py
```

如果希望重新采集模型评阅和问答，请先配置 API，并明确执行：

```powershell
& $taskPython app.py evaluate --label --qa --llm-mode live
```

该命令会产生 API 调用，并替换当前模型辅助标注和派生结果。标注是盲化的模型辅助评阅，不是人工金标准。`results/research/sbert/human_review_blind.csv` 隐藏方法和模型建议，留有 `human_grade` 列供独立复核；带模型建议的版本为 `human_review.csv`。

完成整张盲化复核表的 `human_grade`（0/1/2）后，可导入到单独的 `sbert_reviewed` 结果目录，不覆盖模型标注实验：

```powershell
& $taskPython app.py evaluate --human-labels results/research/sbert/human_review_blind.csv
```

CISI 原始压缩包与派生索引已包含。需要从原始包重新构建时：

```powershell
& $taskPython scripts/benchmark_cisi.py --build
```

只有原始压缩包缺失才附加 `--download`。索引重建不使用相关性判断；查询只使用 `.W` 文本，排除可能泄露相关文档的 `.X` 字段。

### 保留的初始接口实验

原始 `main.py` 流程保持兼容，其离线搜索和复现只使用 Python 标准库：

```powershell
python main.py benchmark --mode replay
python main.py benchmark-intent --mode replay
python scripts/verify_data.py
```

详细接口、缓存和 JSON 字段见 [初始检索文档](docs/LEGACY_SEARCH.md)。这组 12 个关键词与 7 个意图示例用于功能复现，不作为新的相关性评估。

## 方法

```mermaid
flowchart LR
  Q[自然语言问题] --> I[主题与约束解析]
  I --> H[BM25 与多语言向量召回]
  I --> G[CSO 受限图遍历]
  H --> R[固定预算融合与图重排]
  G --> R
  R --> E[带定位信息的证据片段]
  E --> A[带引用与原文引句的回答]
```

1. **固定语料与身份归并。** 从 57 份真实响应中合并规范化题名和年份相同的预印本等记录，保留所有 DOI/Acemap 别名及原始响应行。该启发式可能合并同名同年的不同作品，可通过来源记录审查。
2. **概念—论文—片段图。** 保留 CSO 的原始关系及 CSV 记录号；论文通过题名、摘要中的完整多词标签或主题字段与概念对齐。对齐是检索启发式，不解释为方法使用、因果或性能结论。片段保留论文 ID、页码/摘要位置、字符区间、来源文件和校验值。
3. **混合召回。** BM25 与固定版本多语言 MiniLM 分别召回，在相同的候选上限 80 下做 RRF。所有方法共享相同语料、意图和过滤条件。零分词项匹配不贡献 RRF 票。
4. **图增强。** 从完整概念标签或有明确阈值的嵌入匹配开始，最多两跳。近等价边双向、下位边正向；不把 `contributesTo` 用作扩展。关系衰减为 0.88/0.58，语义门槛为 0.20，最多 24 个概念。路径分数结合对齐置信度及概念文档频率修正。
5. **图重排。** `score = 0.85 × normalized_RRF + 0.15 × normalized_graph_score`。这些是预设权重，没有根据测试集调到正向结果。提供去图重排、去语义门控和仅一跳消融；去图重排使用与完整图方法相同的候选集合。
6. **证据与 RAG。** 选取最多 8 个片段、每篇最多 2 个、总计最多 14,000 字符。解释和比较问题保留论文概述。LLM 输出结构化陈述、来源 ID 和原文引句；不存在的引用及不匹配引句会拦截相应陈述。无证据或不足以回答时说明缺口。

这些字符串与位置检查只证明引用可追溯，不能代替语义蕴含验证。另行模型评阅和人工原文核验用于评估事实支持。

## 自然语言搜索意图理解

沿用规则式中英文意图解析，并增加任务识别和领域别名，供同一个本地语料检索器使用。支持年份、综述标题启发式、作者/机构元数据条件、数量和排序，以及“检索 / 解释 / 比较”任务。以固定参考年 2026 复现相对年份。

条件用于固定语料，无法代表 Acemap 全库；作者/机构匹配不提供身份消歧。中文主题映射和多语言编码不等于任意复杂语言理解。没有满足条件的论文时不会自动放宽条件。CISI 基准使用原始查询文本，不执行这些意图过滤。

## 评估与当前结果

**本地研究集：** 30 个预设检索问题（10 开发、20 测试）、8 种方法，合并各方法 Top-10、随机顺序后让 DeepSeek 评阅，保存 518 条建议相关性标签及理由。评阅输入不包含方法、排名或图分数；独立人工复核仍待完成。池化 nDCG/recall 只针对该判断池。

| 检索方法 | 本地测试 pooled nDCG@10 | CISI nDCG@10 |
| --- | ---: | ---: |
| BM25 | 0.8365 | 0.3049 |
| 多语言向量 | 0.5389 | 0.3184 |
| 混合检索 | 0.7350 | 0.3675 |
| 一跳扩展 | 0.7368 | 0.3675 |
| 图增强 | 0.7316 | 0.3611 |
| 去图重排 | 0.7350 | 0.3675 |
| 去语义门控 | 0.7296 | 0.3593 |
| 仅一跳图检索 | 0.7316 | 0.3611 |

**外部基准：** 使用格拉斯哥大学公开的 CISI 信息科学文献集，1,460 篇文档、全部 76 个有上游相关性判断的查询，未使用 LLM 生成标签。它与现代 Acemap 文献库的时代和主题分布不同，不能把其结果直接解释为 Acemap 全库质量。

图增强相对混合检索的 nDCG 差值：本地测试 **−0.0034**，95% 配对 bootstrap 区间 **[−0.0325, 0.0209]**；CISI **−0.0064**，区间 **[−0.0173, 0.0034]**。两者均未建立整体优势。局部改善与失败都保留；两跳深度在这些运行中未带来额外测得收益。

**问答：** 15 个预设问题，每种检索各生成一份（13 个可回答、2 个证据不足），共 30 份保存回答及独立提示词评阅。两种方法的模型评阅完整度均为 1.846/2，两个证据不足问题均正确拒答。评阅认为已展示陈述全部得到引用支持，但生成与评阅使用同一模型，且有程序拦截环节，不能将此解读为独立验证的 100% 事实准确率。

延迟为共同查询向量准备后的热排序时间，不包含模型加载、下载和 LLM 生成。区间反映查询抽样变化，不覆盖标签误差。当前自建问题、图对齐和问答参考维度由 AI 辅助整理，均提供复核入口。

## 数据与权重来源

- [CSO 3.5](https://cso.kmi.open.ac.uk/downloads)，CC BY 4.0；原始包及真实关系记录保留。
- Acemap `/work/search` 的 57 份真实快照，保留原始字节、请求参数、时间与 SHA-256。
- [ACL 开放材料许可](https://aclanthology.org/faq/copyright/)：20 篇 2016 年及以后 ACL 论文，原始 PDF 与作者、DOI、许可、下载信息保留在清单。
- [多语言 MiniLM 模型](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2)，固定 revision `e8f8c211226b894fcb81acc59f3b34ba3efd5f42`，Apache-2.0；模型不启用远程自定义代码。
- [CISI 原始集合](https://ir.dcs.gla.ac.uk/resources/test_collections/cisi/)，由格拉斯哥大学分发的公开研究基准；不额外主张其授权条款。

完整归属见 [NOTICE](NOTICE.txt)。图谱和引文不表示原作者认可本系统。论文作者等公开学术元数据保留；项目个人身份、密钥、课程报告和提交材料未纳入仓库。

## 文件与演示入口

| 路径 | 内容 |
| --- | --- |
| `app.py` / `scholargraph/` | 语料、索引、图检索、RAG、评估与本地服务 |
| `research_config.json` | 新系统参数，与初始 `config.json` 分开 |
| `web/` | 无外部 CDN 的检索、问答和实验界面 |
| `data/research/` | 论文、证据、图、全文、索引、建议标签与真实模型响应 |
| `data/benchmarks/cisi/` | 原始外部基准与派生索引 |
| `results/research/sbert/` | 排名、指标、人工复核表、配对问答 |
| `results/benchmarks/cisi/` | 上游相关性判断评估 |
| `acemap_kg/` / `main.py` | 保持兼容的初始 Acemap 查询流程 |
| `tests/` / `scripts/check_all.py` | 算法、引用、来源、缓存与复现检查 |

现场展示步骤及结果解读见 [Demo 指南](docs/DEMO.md)。
