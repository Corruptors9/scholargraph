# ScholarGraph

SJTU AI3602 2026 open project

**Graph-Enhanced Retrieval and Question Answering for Scientific Literature**

面向科研文献的知识图谱增强检索与可溯源问答系统。基于 CSO、真实 Acemap 快照和开放论文全文，支持中英文问题、混合召回、图路径解释、年份及实体约束，以及带原文引用的 DeepSeek RAG。检索实验使用固定语料；生成结果和模型评阅均保存可校验的响应。

当前文献库包含 **799 篇论文、571 篇有可用摘要的论文、20 篇开放全文、1,891 个证据片段**，连接 **362 个 CSO 概念**。20 篇论文的摘要从原始 PDF 第一页抽取；8 条会议引文式“摘要”被排除为证据。原始 API 响应保持不变。

默认文献搜索现使用 **BGE Cross-Encoder＋受限图加分**，参数仅由 10 个开发查询选择。主要提升来自对完整问题与论文内容的联合重排；图谱额外收益仍有限。初始实验、优化消融和负结果均保留，模型辅助判断与 CISI 原始相关性判断分别报告。

## 运行与复现

下面的命令集中列出环境、演示、数据重建、评估和校验流程。Windows PowerShell 在仓库根目录执行；Linux/macOS 将 `.venv\Scripts\python.exe` 替换为 `.venv/bin/python`。

### 安装与启动

需要 Python 3.10+。首次安装会下载依赖、固定版本的多语言嵌入模型和 BGE 重排模型；权重保存在忽略的 `runtime/model_cache/`、`runtime/reranker_cache/`。BGE 权重约 2.27 GB，没有提交到仓库。已有 GPU PyTorch 可以复用，CPU 也能运行。

```powershell
python scripts/setup.py --download-model --download-reranker
$taskPython = ".\.venv\Scripts\python.exe"
& $taskPython app.py serve --port 8765
```

打开 `http://127.0.0.1:8765`。当前机器已经准备好环境与模型，也可双击 `run_demo.bat`。服务仅监听本机。

问答密钥在本地 `.env` 中配置。安装脚本只在文件不存在时从 `.env.example` 创建，不会覆盖已有配置。使用 `LLM_API_KEY`、`LLM_BASE_URL`、`LLM_MODEL`；当前验证的服务为 DeepSeek，模型为 `deepseek-flash`。密钥不会传给浏览器，不会写入响应快照，也不会提交 Git。更改配置后重启服务。

### 单条检索与问答

```powershell
& $taskPython app.py health
& $taskPython app.py search "query expansion using large language models and generated pseudo documents" --method optimized --output runtime/search.json
& $taskPython app.py search "cross lingual extractive question answering benchmarks" --method cross_encoder
& $taskPython app.py search "dense passage retrieval" --method graph_guarded
& $taskPython app.py search "papers on question answering by Danqi Chen since 2020" --method hybrid
& $taskPython app.py ask "Query2doc 如何利用大语言模型进行查询扩展？" --output runtime/answer.json
& $taskPython app.py ask "Compare Query2doc and locally trained word embeddings as query expansion methods." --output runtime/comparison.json
```

`ask` 默认优先重放与问题、证据、模型和提示词完全相同的保存响应，缺失时调用 API。`--llm-mode replay` 禁止 API 调用，缺少精确快照时明确报错；`--llm-mode live` 显式重新采集。没有证据时直接返回证据不足。

`search` 默认 `optimized`，实际采用的方法和参数写入 JSON 的 `resolved_method`、`parameters`。可选 `weighted`、`graph_guarded`、`cross_encoder`、`graph_cross_encoder`，原有 `hybrid`、`graph` 等仍可直接比较。默认规则意图模式下，搜索在模型下载完成后不调用 LLM API；选择 LLM 意图增强会在缺少精确缓存时调用 API。CLI 的 `ask` 默认仍为原 `graph`，便于复现保存的问答；如需使用新排序选证据，显式传 `--method optimized`，其问答质量尚未重新评估。

### LLM 意图识别

复用现有 `.env` 中的 `LLM_API_KEY`、`LLM_BASE_URL`、`LLM_MODEL`，不需要额外配置。网页“意图理解”可选“规则匹配”或“LLM 增强”；“试一试”中新增 LLM 示例。命令行可以先检查解析，再实际检索或问答：

```powershell
& $taskPython app.py intent "麻烦找找 2020 年起 Danqi Chen 参与的问答研究，优先看最新的 5 篇" --mode llm
& $taskPython app.py search "麻烦找找 2020 年起 Danqi Chen 参与的问答研究，优先看最新的 5 篇" --intent-mode llm --output runtime/intent_search.json
& $taskPython app.py ask "能把 Query2doc 和基于本地训练词向量的查询扩展放在一起讨论一下异同吗？" --method optimized --intent-mode llm
```

`intent` 只输出解析，不执行检索或回答生成，默认使用 LSA 环境加载本地词表，无需神经模型权重。`--mode rules` 可查看规则对照。以下命令重放已保存的作者示例，不发出 API 请求：

```powershell
& $taskPython app.py intent "麻烦找找 2020 年起 Danqi Chen 参与的问答研究，优先看最新的 5 篇" --mode llm --llm-mode replay
& $taskPython app.py search "麻烦找找 2020 年起 Danqi Chen 参与的问答研究，优先看最新的 5 篇" --intent-mode llm --intent-llm-mode replay
```

意图响应支持 `auto`（优先精确缓存）、`live`（重新请求）、`replay`（只重放）。`search` 用 `--intent-llm-mode` 指定；`ask` 未单独指定时继承其 `--llm-mode`，因此 `ask --intent-mode llm --llm-mode replay` 同时禁止意图解析和回答生成的新请求，任一精确缓存缺失都会报错。保存的网页问答示例固定采用原规则解析；选择 LLM 增强会关闭保存示例模式。

### 无模型下载的本地检索

仓库也包含独立的 LSA 投影与索引，不加载神经嵌入模型：

```powershell
python scripts/setup.py --minimal
$taskPython = ".\.venv\Scripts\python.exe"
& $taskPython app.py serve --encoder lsa --port 8765
& $taskPython app.py search "query expansion" --encoder lsa --method graph
```

LSA 是明确标注的备用编码器，与已报告的多语言 MiniLM 结果不同。主评估使用 `sbert`。问答页面勾选“使用保存的示例回答”，再点击示例按钮，可直接展示已保存的 MiniLM 问答，不调用 API；界面会标明其编码器与保存状态。重新对任意新证据生成回答仍需 API。

优化配置在 MiniLM 上选择，不会静默套用到 LSA。LSA 请显式选择 `--method graph` 或 `hybrid`；网页会自动选择兼容方法。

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

搜索质量优化的全部特征、Cross-Encoder 分数与扩展标注已保存。下面的命令重放全部四阶段，重建对比汇总并验证，不产生 LLM 请求；重放实验无需重新下载 BGE 权重，交互式新搜索需要权重。

```powershell
& $taskPython scripts/optimize_search.py --stage all --llm-mode replay
& $taskPython scripts/analyze_optimization.py
& $taskPython scripts/check_all.py
```

首次从语料重新计算时按以下顺序运行；`--label` 只补齐缺少的盲化相关性判断，会调用已配置的 API。参数在开发阶段冻结，后续阶段不会调参。已存在且不一致的协议或配置会报错，应为新的研究实验另建副本，避免覆盖本次实验。

```powershell
& $taskPython app.py download-reranker
& $taskPython scripts/optimize_search.py --stage dev --label
& $taskPython scripts/optimize_search.py --stage regression --label
& $taskPython scripts/optimize_search.py --stage confirmation --label
& $taskPython scripts/optimize_search.py --stage cisi
& $taskPython scripts/analyze_optimization.py
```

保留的初始研究实验也可以独立重放：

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

### CISI 候选范围诊断

在同一固定 Cross-Encoder 下比较 80、200、500 和全库 1,460 篇候选，关闭图加分与检索先验。直接使用 CISI 原始判断，不调用 LLM，也不改变 Demo 默认配置。保存的分数足以离线重放，无需下载或加载模型：

```powershell
& $taskPython scripts/experiment_candidate_scope.py --mode replay
& $taskPython scripts/verify_candidate_scope.py
```

首次计算缺失分数使用下面的命令，需要已下载的嵌入与重排权重；已存在且输入一致的分数会复用，可中断后继续：

```powershell
& $taskPython scripts/experiment_candidate_scope.py --mode auto
```

四组候选严格嵌套：保留原实验的 80 篇，再按全库等权 RRF 顺序补充，依次取前 200、500 和全部文档。它检验的是在原候选上增加文档的效果，与分别重新设置召回预算的实验不同。每个查询—文档对只保留一个固定分数，四组共用；原 80 篇复用归档 logit，保证基线逐查询完全一致。协议、查询向量和新增原始分数见 `data/experiments/cisi_candidate_scope/`，逐查询 Top-10、指标、配对区间和校验清单见 `results/experiments/cisi_candidate_scope/`。校验脚本还复算新入榜与被挤出条目中的已知相关文献数，验证它们与 P@10 的变化一致。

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
5. **初始图重排。** 原 `graph` 为 `score = 0.85 × normalized_RRF + 0.15 × normalized_graph_score`，提供去重排、去门控和一跳消融。优化方法使用下面独立配置，保留原参数和结果。
6. **证据与 RAG。** 选取最多 8 个片段、每篇最多 2 个、总计最多 14,000 字符。解释和比较问题保留论文概述。LLM 输出结构化陈述、来源 ID 和原文引句；不存在的引用及不匹配引句会拦截相应陈述。无证据或不足以回答时说明缺口。

这些字符串与位置检查只证明引用可追溯，不能代替语义蕴含验证。另行模型评阅和人工原文核验用于评估事实支持。

### 本次搜索优化

- **加权融合：** 比较 BM25 权重 0.5、0.75、1.0，开发集选中 1.0，即在共同候选池内优先词项排序。它在外部 CISI 上退步，不能解释为通用最优权重。
- **图谱奖励去重：** 只把 `preferentialEquivalent` 归并为严格别名；重叠查询标签只保留较长种子，每个种子只取最强证据，再对种子求平均。`relatedEquivalent` 不直接合并为同一概念，同一分支重复标签不再累加奖励。
- **完整查询限定保护：** 对 LLM、伪文档、对话、跨语言、抽取式、医学、视频等明确限定检查正文匹配；缺少限定时关闭图奖励，不删除文本召回结果。比较问题允许单篇论文覆盖一侧。结合文档语义与词项覆盖限制加分，规则覆盖范围有限。
- **Cross-Encoder：** 固定版本 `BAAI/bge-reranker-v2-m3` 联合读取原问题和题名/真实摘要，最多 1,024 tokens。所有新方法共享同一个等权混合召回的 80 候选池及中英文术语处理。原始 logit 保存供复核；单调 sigmoid 仅用于分数融合，不作为校准概率。
- **公平消融与选择：** 先选词项融合和不含图的 Cross-Encoder 配置，再固定其参数选择图权重。当前 Cross-Encoder 不混入原排序先验，图权重选为 0.02。默认方法按开发集 nDCG 选择；不根据原测试、确认集或 CISI 改动参数。

原 `research_config.json` 保持不变。候选协议及小范围参数网格见 `optimization_config.json`；冻结的选择见 `search_profile.json`。每条优化搜索返回限定检查、图特征及原始重排分数，图路径仍可追踪至 CSO 原始关系。

## 自然语言搜索意图理解

提供默认的**规则匹配**与可选的 **LLM 增强**两种模式，供同一个本地语料检索器使用。支持主题、年份、综述标题启发式、作者/机构元数据条件、数量和排序，以及“检索 / 解释 / 比较”任务。以固定参考年 2026 复现相对年份。

LLM 增强先读取规则结果，再将口语化输入转换为结构化 JSON，补充规则遗漏的条件，并生成保留关键要求的英文检索主题。程序检查字段类型、年份和数量边界、实体名称是否出现在输入中，以及日期等条件的原文引句。规则已识别的条件继续保留；作者和机构条件补充合并。实体名称从主题检索词中移除，独立执行元数据过滤；只有实体要求、没有剩余主题时保留原检索文本。模型不负责选择论文、执行图遍历或直接生成排名。

一次请求只解析一次，优化方法、混合检索对照和后续问答共用该结构化意图。JSON 的 `intent_resolution` 记录实际使用的解析器、模型、精确响应缓存、条件引句、规则保留项和原始模型检索词。网页展示任务、检索主题及筛选标签，可展开解析细节。API `/api/search`、`/api/ask` 接受 `intent_mode: "llm"`；`POST /api/intent` 可单独预览，使用同样的 `query`、`intent_mode` 和可选 `intent_llm_mode` 字段。

API 不可用或模型输出校验失败时，在规则能够解析的前提下回退，并明确标注原因；`replay` 缺少有效缓存会报错。已知不支持的否定、排除或模型明确识别出的不可执行要求会提示错误。原文引句和结构校验不保证语义理解完全正确，实体名称仍不做身份消歧或名称翻译。

三个真实 API 功能示例与精确响应已保存于 `data/research/llm_intent_examples.json` 及其引用缓存：口语化作者条件补出 `Danqi Chen`，机构表达补出 `Stanford University` 与起始年 2019，“讨论异同”识别为比较任务。这些是功能检查，不是独立意图准确率或搜索质量评估。原有开发、回归、确认及 CISI 实验保持原解析协议；LLM 模式尚未重新做检索质量评估。历史 CLI/HTTP 入口保存在 `data/research/optimization/entrypoints_before_llm_intent/`，入口升级及原始哈希记录在优化结果校验清单中。

条件用于固定语料，无法代表 Acemap 全库；作者/机构匹配不提供身份消歧。中文主题映射和多语言编码不等于任意复杂语言理解。没有满足条件的论文时不会自动放宽条件。CISI 基准使用原始查询文本，不执行这些意图过滤。

## 评估与当前结果

### 搜索质量优化

以下各阶段在**同一扩展判断池内重算所有本地基线**。新增结果若未被原池评阅，会补充盲化判断；所有展示的 Top-10 均有标签。新增标注改变了理想排序的分母，因此不能拿本表的旧方法数值与下方初始实验跨池比较。

| 方法 | 原 20 问回归 nDCG@10 | 新增 20 问确认 nDCG@10 | CISI 76 问 nDCG@10 |
| --- | ---: | ---: | ---: |
| BM25 | 0.7850 | 0.6703 | 0.3049 |
| 原混合检索 | 0.6988 | 0.6089 | 0.3675 |
| 原图重排 | 0.6946 | 0.6111 | 0.3611 |
| 共同候选池＋补充术语归一化的等权融合 | 0.7232 | 0.6829 | 0.3675 |
| 开发集选择的融合 | 0.8285 | 0.7914 | 0.3049 |
| 融合＋去重及限定保护的图重排 | 0.8239 | 0.7906 | 0.3056 |
| Cross-Encoder | 0.9030 | 0.8254 | 0.4093 |
| Cross-Encoder＋受限图加分（默认） | **0.9093** | **0.8254** | **0.4093** |

默认方法相对原混合检索的平均 nDCG 差值：

- 原查询回归：**+0.2105**，95% 配对区间 **[0.1283, 0.3025]**，18 胜 / 1 平 / 1 负。
- 新增确认集：**+0.2166**，区间 **[0.1300, 0.3163]**，17 胜 / 3 平 / 0 负。20 个问题在开发实验前冻结，其中 2 个含不支持的否定表达，保留原问题并对所有方法记零，其余 18 个可解析。
- CISI：**+0.0417**，区间 **[−0.0014, 0.0853]**，47 胜 / 6 平 / 23 负。平均值提高约 11.4%，但区间仍包含零，尚不能确立稳定的总体优势。

**主要收益来自 Cross-Encoder，而非图谱本身。** 单独增加受限图奖励，在确认集和 CISI 的 nDCG 增量均为零；纯规则图优化也没有稳定超过对应融合基线。完整查询相关性重排比增加更多概念标签更有效；图结构目前主要提供可审查的关联线索。

10 个开发问题用于选择参数，开发分数存在选择偏差；原测试集已参与错误分析，按回归集解释。新增确认集仍为自建问题，本地扩展标签为 LLM 建议，尚待人工复核。CISI 使用原始上游判断，不使用模型标签。`results/optimization/*/human_review_blind.csv` 提供隐藏方法、排名、建议分数的复核入口；当前只导出，尚未接入原 `app.py evaluate --human-labels` 的八方法导入流程。

逐查询排名、全部开发配置、最优/最差案例、输入特征和哈希清单均保存在 `results/optimization/`；初始原始数据、原始标签和问答结果保持可独立复现。

具体案例中，Query2doc、跨语言抽取式 MLQA 和对话问答排序得到改善；`temporal reasoning and video question answering` 仍失败，新重排错误提升了图像 VQA，nDCG 从 0.7155 降至 0.5601。该最差回归案例完整保留，不能把平均改善理解为每个问题都更好。

### CISI 候选范围实验

在同一个固定 BGE Cross-Encoder 下，关闭图奖励与检索先验，对全部 76 个 CISI 查询比较四组严格嵌套的候选。原 80 篇的 6,080 个原始分数保留，新增计算 104,880 个查询—文档分数，合计覆盖全库 110,960 对。80 篇基线的全部 Top-10 与归档实验逐查询一致。

| 候选数 | 候选已知相关覆盖率 | 候选内理想 P@10 | 实际 nDCG@10 | 实际 P@10 |
| --- | ---: | ---: | ---: | ---: |
| 80 | 39.46% | 0.7750 | **0.4093** | **0.3579** |
| 200 | 61.68% | 0.8961 | 0.3958 | 0.3487 |
| 500 | 83.00% | 0.9421 | 0.3886 | 0.3395 |
| 全库 1,460 | 100.00% | 0.9500 | 0.3777 | 0.3303 |

各项按查询宏平均。覆盖率衡量候选中包含的原始已知相关文献比例；“理想 P@10”是假设能在该候选池内完美排序的诊断上限，没有用于实际排序。全库理想值仍小于 1，是因为部分查询的原始相关文献不足 10 篇。

相对 80 篇基线，nDCG@10 的平均变化与 95% 配对 bootstrap 区间为：200 篇 **−0.0135 [−0.0286, 0.0017]**，500 篇 **−0.0207 [−0.0383, −0.0037]**，全库 **−0.0316 [−0.0504, −0.0136]**。全库组有 **12 胜 / 28 平 / 36 负**；P@10 变化为 **−0.0276 [−0.0500, −0.0053]**。这些是已检查过的 CISI 集合上的探索性区间，未进行多重比较校正。

**扩池补回了相关文献，但当前重排模型未把这些机会转化为更好的前十名。** 全库组相对原 Top-10，合计新增 216 个查询—文档条目，其中 36 个列于原始相关集合、180 个未列入；同时有 57 个已知相关条目被挤出，净少 21 个，恰好解释 P@10 的下降。未列入原始相关集合不等于已证明语义不相关；本表按 CISI 原始评估约定计零。

局部收益仍存在：查询 15（信息服务与自动化图书馆的成本）nDCG 从 0.4690 升到 0.6722，P@10 从 0.3 升到 0.6。查询 95（布尔系统的加权与模糊集合）则从 0.2272 降到 0，原先的 3 个已知相关 Top-10 条目全部被挤出。三个最佳和三个最差案例均保存在 `case_studies.json`。

本实验支持继续研究排序如何保留精确词项与查询限定信息；单纯增加候选数没有带来整体改善。Demo 继续使用原开发集冻结的配置。全量离线重放已验证输出字节一致，独立校验重新计算了全部排名、指标、候选嵌套关系和配对区间。

### 保留的初始研究实验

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
- [BGE 多语言重排模型](https://huggingface.co/BAAI/bge-reranker-v2-m3)，固定 revision `953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e`，Apache-2.0；本地推理、禁用远程自定义代码，权重哈希见优化模型清单。
- [CISI 原始集合](https://ir.dcs.gla.ac.uk/resources/test_collections/cisi/)，由格拉斯哥大学分发的公开研究基准；不额外主张其授权条款。

完整归属见 [NOTICE](NOTICE.txt)。图谱和引文不表示原作者认可本系统。论文作者等公开学术元数据保留；项目个人身份、密钥、课程报告和提交材料未纳入仓库。

## 文件与演示入口

| 路径 | 内容 |
| --- | --- |
| `app.py` / `scholargraph/` | 语料、索引、图检索、RAG、评估与本地服务 |
| `research_config.json` | 新系统参数，与初始 `config.json` 分开 |
| `optimization_config.json` / `search_profile.json` | 冻结的优化网格与开发集选定配置 |
| `web/` | 无外部 CDN 的检索、问答和实验界面 |
| `data/research/` | 论文、证据、图、全文、索引、建议标签与真实模型响应 |
| `data/benchmarks/cisi/` | 原始外部基准与派生索引 |
| `data/experiments/cisi_candidate_scope/` / `results/experiments/cisi_candidate_scope/` | 固定重排模型下的候选范围诊断、分数与复现记录 |
| `results/research/sbert/` | 排名、指标、人工复核表、配对问答 |
| `results/benchmarks/cisi/` | 上游相关性判断评估 |
| `data/research/optimization/` / `results/optimization/` | 确认查询、扩展标注、真实重排分数、逐查询对照、案例和哈希 |
| `acemap_kg/` / `main.py` | 保持兼容的初始 Acemap 查询流程 |
| `tests/` / `scripts/check_all.py` | 算法、引用、来源、缓存与复现检查 |

现场展示步骤及结果解读见 [Demo 指南](docs/DEMO.md)。

“试一试”新增“两跳概念检索”：使用正常优化搜索展示 `text processing → text summarization → automatic summarization → 论文`，两条 CSO 关系的原始记录号为 1012、1014。图中按真实关系逐段绘制，零跳匹配合并为一个概念节点；多条路径可下拉切换。演示记录保存在 `data/research/multihop_demo.json`，不参与既有评估或参数选择。

安装了 Node.js 时，`scripts/check_all.py` 还会执行图路径展示的单元检查，也可单独运行 `node --test tests/test_graph_view.js`。没有 Node.js 时明确跳过这部分检查，本地演示运行本身仍只需 Python。
