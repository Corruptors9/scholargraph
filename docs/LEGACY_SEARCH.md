# ScholarGraph

**Graph-Enhanced Retrieval and Question Answering for Scientific Literature**

本仓库目前实现基于 CSO 3.5 和 Acemap 的知识图谱增强论文检索，包括领域子图抽取、概念匹配、一跳查询扩展、真实接口调用、结果去重、加权倒数排名融合，以及中英文自然语言搜索意图的规则解析。仓库包含完整图谱来源、真实 API 响应快照、复现结果和测试；RAG 问答为后续扩展方向，尚未实现。

## 运行与复现

### 环境准备

需要 Python 3.10 或更新版本。以下命令均在仓库根目录执行；检索、离线复现和测试仅用 Python 标准库，无需安装第三方依赖或配置 LLM API key。

### 离线复现与校验

仓库已包含原始图谱、真实 API 响应快照和结果，可直接执行：

```bash
python main.py benchmark --mode replay
python main.py benchmark-intent --mode replay
python scripts/verify_data.py
python -m unittest discover -s tests -p test_pipeline.py -v
python -m unittest discover -s tests -p test_intent.py -v
```

前两条分别复现 12 个关键词查询和 7 个意图示例，结果写入 `results/` 与 `results/intent/`。验证脚本重建子图、检查原始关系及 57 份响应的 SHA-256，并在临时目录复现、逐字节比较 24 份结果文件。最后一条执行 29 项算法、意图、约束、缓存和错误处理检查。

### 单条关键词查询

```bash
python main.py search "question answering" --mode replay --output runtime/example.json
```

终端展示增强结果的前 5 条，完整 JSON 写入指定文件。离线关键词快照覆盖 `data/queries.json` 的 12 个查询及其扩展词；未采集的查询会明确报告缺少快照。

### 意图预览与自然语言查询

先查看意图解析和 CSO 扩展计划，无需联网：

```bash
python main.py intent "帮我找最近三年的查询扩展综述" --reference-year 2026 --output runtime/intent_preview.json
```

以下自然语言查询已有真实响应快照，可以直接离线复现：

```bash
python main.py search "show survey papers on question answering since 2020" --mode replay --reference-year 2026 --output runtime/survey.json
python main.py search "top 5 most cited papers on recommender systems between 2020 and 2024" --mode replay --reference-year 2026 --output runtime/cited.json
python main.py search "papers on question answering by Danqi Chen since 2020" --mode replay --reference-year 2026 --output runtime/author.json
```

自然语言快照覆盖 `data/intent_queries.json` 的 7 个固定示例及其主题、扩展词。`--reference-year 2026` 固定相对年份的含义；解析规则、可用约束与 JSON 字段见[自然语言搜索意图理解](#自然语言搜索意图理解)。

### 在线查询与批量测试

按需选择单条查询或批量测试：

```bash
python main.py search "query expansion" --mode live --output runtime/live_query.json
python main.py search "show survey papers on question answering since 2020" --mode live --reference-year 2026 --output runtime/survey_live.json
python main.py benchmark --mode live
python main.py benchmark-intent --mode live
```

`live` 调用真实 Acemap API，新响应默认写入 `runtime/live_cache/`；两类批量结果分别写入 `runtime/live_results/`、`runtime/intent_results/`，保留版本化快照。`auto` 优先读已有快照，缺失时才在线请求。请求间隔至少 0.5 秒，超时 25 秒，对网络故障、429 或 5xx 最多重试 2 次，并显式设置 `User-Agent: ScholarGraph/1.0 (research prototype)`。失败或部分成功会在输出中记录。

### 重建数据与更新快照

离线子图可以从仓库提供的固定版 CSO 压缩包重新构建：

```bash
python main.py prepare
```

若原始压缩包缺失，先从官方地址重新下载，再构建子图；准备图谱时会核对固定 SHA-256：

```bash
python scripts/download_graph.py
python main.py prepare
```

只有需要重新采集并替换版本化快照时，才显式指定版本化数据与结果目录：

```bash
python main.py benchmark --mode live --cache-dir data/acemap_cache --output-dir results
python main.py benchmark-intent --mode live --cache-dir data/intent_cache --output-dir results/intent
```

在线索引和排名会变化，重新采集的结果可能与本次快照不同；更新后重新运行校验，并同步核对本文中的统计。

## 数据来源与版本

### 1. CSO 3.5 离线图谱

- 官方下载页：https://cso.kmi.open.ac.uk/downloads
- 固定版本：https://cso.kmi.open.ac.uk/download/version-3.5/CSO.3.5.csv.zip
- 关系定义：https://cso.kmi.open.ac.uk/schema/cso
- 许可：CC BY 4.0；详见 `NOTICE.txt` 和 `data/source/manifest.json`。
- 实际使用的原始压缩包已包含在 `data/source/`，SHA-256：
  `5b16a3902e90b704bc90536034665022b2b3d074c7bf3fbf4291e5d6cc0aae20`。

CSV 共 166,519 条记录。为覆盖信息检索领域的若干分支，预设四个种子概念：`information retrieval`、`query expansion`、`semantic search`、`search engines`。从种子沿 `superTopicOf` 的正向（上位到下位），以及 `relatedEquivalent` / `preferentialEquivalent` 的双向关系进行最多 3 跳 BFS；每次遍历计 1 跳。保留所选节点之间原有的四类概念关系。

所得子图为 **362 个概念、1,381 条关系**。关系包括：`superTopicOf` 641 条、`relatedEquivalent` 244 条、`preferentialEquivalent` 138 条、`contributesTo` 358 条。后者仅保留为配套图数据，不参与本次查询扩展。每条关系保存原始 CSV 的记录序号 `source_row`，未手工增加关系。`relatedEquivalent` 按 CSO 的近等价语义使用，不解释为严格同一实体。

原始压缩包已随仓库提供，支持离线重建子图。下载、重建与快照更新命令统一见[重建数据与更新快照](#重建数据与更新快照)。

### 2. Acemap 真实论文元数据

- API：https://acemap.info/api/v1/work/search
- 参数：`keyword`、`order=desc`、`page=1`；基础查询 `size=10`，自然语言主题／扩展候选 `size=50`。
- 原始返回结构：根对象的 `results` 为论文列表，`meta` 为分页信息。
- 基础基准快照采集时间：2026-11-21 08:25:04 至 08:25:36 UTC（北京时间 16:25:04 至 16:25:36）。
- 基础实验共 **35 个不同请求，均为 HTTP 200**。相同扩展词跨查询复用响应；新增意图实验另保存 21 个请求（7 个原句基线与 14 个主题／扩展查询），见 `data/intent_cache/manifest.json` 的实际采集时间及校验值。
- 此外保留原项目已有的 1 份 `optimization` 查询快照；缓存共 **57 份真实响应**，均参与来源和校验值检查。12 条基础基准实际使用其中 35 份，7 条意图示例使用 21 份。

`data/acemap_cache/` 包含实际使用的、未经内容改写的响应 JSON 字节，以及请求参数、URL、时间、返回条数和 SHA-256 清单。论文题名、DOI、年份、作者和概念均来自这些响应。API 未提供摘要时输出空字符串，不补写或生成摘要。

这些数据由本项目请求并汇总，随仓库提供，以支持离线复现。

## 方法

本节说明基础关键词检索流程；自然语言输入的主题提取、约束过滤和最终排序见下一节[自然语言搜索意图理解](#自然语言搜索意图理解)。

1. **概念匹配。** 对查询做 NFKC、大小写、标点和空格归一化，优先匹配完整 CSO 标签。完整匹配失败时寻找查询中最长的多词概念；若查询还带额外条件，则保留完整原查询，不用脱离上下文的概念替代它。完全未知的查询同样保留原词检索。
2. **有约束的一跳扩展。** 完整概念匹配时，仅沿近等价/首选等价关系，以及向下位概念的 `superTopicOf` 扩展，不向上位泛概念扩展。最多 3 个额外词，先选近等价词，再按与原概念的词元 Jaccard 重叠排序，最后按标签与来源序号稳定打破平局。每个扩展词附真实图谱边和遍历方向。
3. **调用 Acemap 并去重。** 原词与扩展词分别检索前 10 条。优先以规范化 DOI 去重，没有 DOI 时使用 Acemap ID，再以归一化题名和年份兜底。同一结果列表中重复的论文只贡献一次。
4. **加权倒数排名融合。**

   `score(d) = sum_s weight(s) / (60 + rank_s(d))`

   原查询权重 1.0，近等价扩展 0.9，下位概念扩展 0.65。未使用不同查询之间不一定可比的原始相关性分数。输出前 10 条及完整候选集，并保存每个分数的请求来源、原始排名与图谱依据。

主流程使用 Python 标准库：`csv` 解析图谱、`collections.deque` 做 BFS、`urllib.request` 请求接口、`hashlib` 校验数据、`json/csv` 输出结果。

## 自然语言搜索意图理解

新增的解析器使用**明确的规则、CSO 概念词典和少量中英主题别名**，不调用 LLM，不需要 API key。它支持下面这些可检查的查询结构，不承诺理解任意复杂问句。

例如，“帮我找最近三年的查询扩展综述”在参考年为 2026 时，会被解析为主题 `query expansion`、年份 2024-2026、综述类型和时间降序。`recent/latest/最近/最新` 没有显式年份时，默认最近 3 个日历年（包含参考年）；`--reference-year` 固定相对时间含义，默认使用运行时的当前年份。

自然语言检索默认对提取的主题及每个扩展词分别取前 **50 条**候选，再过滤、排序、截断。可用 `--intent-page-size 100` 调整每路候选数（1-100）。普通关键词仍按原来的 `config.page_size=10` 流程执行；`--no-intent` 可关闭解析，将整句按关键词处理。

| 意图字段 | 支持形式与执行方式 |
| --- | --- |
| 主题 | 去除 `find/show papers on/research results on/帮我找/关于` 等请求外壳，保留实质性限定词；13 个中文别名映射到查询扩展、语义检索等 12 类英文主题，完整列表见 `TOPIC_ALIASES` |
| 年份 | `since 2020` 包含 2020；`after 2020` 从 2021 起；`before 2024` 到 2023；`between 2020 and 2024` 包含两端；支持相应中文表达与 `last 3 years/近三年` |
| 综述 | `survey/review/overview papers/综述`，在返回论文**标题**中检测这些词；属于可解释启发式，可能漏掉标题未显式标注的综述 |
| 排序 | `recent/latest/按发表时间排序` 按时间降序；`most cited/高被引` 按被引次数降序，缺失值放末尾；否则使用加权 RRF |
| 数量 | `top 5/5篇` 指定增强输出条数，范围 1-100 |
| 作者／机构条件 | `by "Danqi Chen"/from "Stanford University"/作者为/机构为`，匹配已返回论文的作者与机构元数据；推荐给名字加引号，明确区分实体和方法描述 |

**执行边界：** 当前仍只调用 `/work/search`，时间、类型、作者和机构条件都在取回的候选集合上执行，未假定服务器支持这些过滤参数。作者和机构过滤不包含全库实体搜索、身份消歧或某作者当前任职机构的判定。年份缺失的论文在有年份条件时会被排除。没有满足全部条件的候选时，返回空的增强列表并说明原因，不自动放宽条件，也不据此断言 Acemap 全库没有相关论文。

未实现的否定／排除表达（如 `excluding music`）会明确报错，可改写为支持的正向条件或用 `--no-intent` 保留整句检索。任意中文主题的通用翻译不在当前规则解析器的能力范围内。

自然语言查询的 JSON 新增或明确区分以下字段：

| 字段 | 含义 |
| --- | --- |
| `intent` | 原句、提取主题、年份、类型、排序、实体条件、参考年、触发规则与说明 |
| `baseline` | 原自然语言整句直接查询 Acemap 的结果（默认前 10 条），不参与增强融合 |
| `baseline_filtered` | 上述结果按相同意图约束过滤、排序后的列表 |
| `topic_baseline` | 仅提取主题的查询前 10 条，未经意图过滤，便于分析主题提取的贡献 |
| `unfiltered_candidates` | 主题及 CSO 扩展取回、去重、按 RRF 融合后的全部候选；`in_topic_results` 标记是否来自主题查询 |
| `all_candidates` | 满足全部意图条件、按指定方式排序后的全部候选 |
| `enhanced` | `all_candidates` 的前 `top_k` 条，或意图中指定的 `top N` 条 |
| `filter_summary` | 过滤前后数量、每种排除原因及对应候选 ID、每路候选数与作用范围 |

`in_original_top_results` 在这些列表中统一表示是否出现在原句直接检索的结果中。时间／引用排序时，`score` 仍保存 RRF 分数，`fusion_rank` 保存过滤前融合排名；最终顺序以 `rank` 和 `ranking.final_sort` 为准。

同一候选可因多个条件不满足而被排除，因此 `rejection_counts` 的计数之和可能大于被排除候选总数。

7 个固定意图示例及预期解析字段在 `data/intent_queries.json`。真实响应在 `data/intent_cache/`，结果在 `results/intent/`。离线自然语言查询自动选择这组缓存；在线默认继续使用 `runtime/live_cache/`。意图示例固定参考年为 2026，功能检查不等于一般自然语言理解准确率或检索质量评估。

## 本次实测结果及指标含义

- 12 / 12 个常见或较长查询正常完成；10 个完整概念查询进行了图谱扩展，2 个较长查询保留完整原词。
- 每个查询的原始结果均为 10 条。按查询分别去重后，候选数量合计从 120 条增加为 **348 条**，新增 **228 条**；这些合计未跨查询去重。
- 对所有查询再统一去重，共 **322 篇**论文。
- 12 组增强 Top-10 共出现 **12 个**原查询前 10 条之外的条目（按查询累加）。
- `results/evaluation.csv`：逐查询完成状态、请求数、候选数等。
- `results/rankings.csv`：原始与增强结果的并排评阅数据。
- `results/queries/q01.json` 至 `q12.json`：包含原始结果、增强结果、完整候选、图谱路径和缓存请求 ID。
- `results/summary.json`：汇总指标及源文件校验值。

**这些是完成性与候选集扩展指标。** 未进行人工相关性标注，不将候选增加解释为召回率、精确率或 nDCG 提升；基线与增强的 API 请求预算也不同。近等价词、缩写和下位概念可能引入主题偏移。上述质量评估、预算对齐、扩展策略与重排改进作为后续工作。

新增 7 个意图功能示例全部通过预期字段、保留候选的约束满足性与排序检查，其中 6 个返回非空增强结果。第 2 个“近三年查询扩展综述”在本次 145 个取回候选中没有符合全部条件的论文，因此保留空结果。详见 `results/intent/summary.json`。这些检查不提供人工相关性金标准，也不把原句搜索返回 0 条视作增强结果质量提升的证明。

## 目录

```text
main.py                       命令行入口
config.json                   领域、版本、权重、请求参数
requirements.txt              主程序无需第三方依赖
README.md                     运行与方法说明
NOTICE.txt                    数据来源、归属与修改说明
acemap_kg/                    图谱、接口、排序实现
data/source/                  固定版 CSO 原始压缩包与来源清单
data/graph.json               抽取的离线领域子图
data/acemap_cache/            实际使用的 Acemap 响应与来源清单
data/queries.json             固定的 12 个评测查询
data/intent_cache/            意图实验的 21 个真实响应与来源清单
data/intent_queries.json      固定的 7 个意图示例与预期字段
results/                      实际结果与逐查询指标
results/intent/               意图解析、过滤与排序的实测结果
scripts/                      数据下载与来源、复现校验脚本
tests/                        29 项算法、意图、缓存与约束回归检查
```
