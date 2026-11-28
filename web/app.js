"use strict";
const $ = (id) => document.getElementById(id);
const names = {bm25:"BM25", dense:"向量检索", hybrid:"原混合检索", expansion:"一跳概念扩展", graph:"原图谱增强", graph_no_rerank:"移除图重排", graph_no_gate:"移除语义门控", graph_onehop:"仅一跳图检索", pool_hybrid:"共同候选池 · 等权融合", weighted:"开发集选择的融合", graph_guarded:"去重与限定保护的图重排", cross_encoder:"Cross-Encoder", graph_cross_encoder:"Cross-Encoder + 受限图加分", optimized:"优化检索（开发集选择）"};
let currentTab = "search", currentResult = null, currentExperiment = null;
const savedExamples = new Map();
const number = (n) => Number(n || 0).toLocaleString();
function element(tag, cls, text) { const node = document.createElement(tag); if (cls) node.className = cls; if (text !== undefined) node.textContent = text; return node; }
function message(text, error = false) { $("message").textContent = text; $("message").className = "message" + (error ? " error" : "") + (text ? "" : " hidden"); }
async function api(path, data) { const r = await fetch(path, data ? {method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify(data)} : undefined); const body = await r.json(); if (!r.ok) throw new Error(body.error || "请求失败"); return body; }
function safeLink(url, label) { try { const parsed = new URL(url); if (!["https:","http:"].includes(parsed.protocol)) return element("span", "", label); const a = element("a", "", label); a.href = parsed.href; a.target = "_blank"; a.rel = "noopener noreferrer"; return a; } catch { return element("span", "", label); } }
function switchTab(tab) {
  currentTab = tab; message("");
  document.querySelectorAll(".nav-item").forEach(n => n.classList.toggle("active", n.dataset.tab === tab));
  $("breadcrumb").textContent = {search:"文献检索", ask:"证据问答", experiments:"实验对照"}[tab];
  $("page-title").replaceChildren(...({search:["让文献之间的联系，","成为研究的线索。"], ask:["让每一个回答，","都有可追溯的依据。"], experiments:["用同一把尺子，","检验图谱带来的变化。"]}[tab].flatMap((t,i) => i ? [document.createElement("br"),document.createTextNode(t)] : [document.createTextNode(t)])));
  $("page-description").textContent = {search:"探索相关论文、查看图谱路径，并回到原文验证每一条证据。", ask:"基于检索到的论文片段作答，点击引用查看出处、页码与支撑引句。", experiments:"比较检索与问答表现，同时保留失败案例、不确定性和标注来源。"}[tab];
  $("query-area").classList.toggle("hidden", tab === "experiments");
  $("compare-control").classList.toggle("hidden", tab !== "search");
  $("saved-control").classList.toggle("hidden", tab !== "ask");
  $("submit").replaceChildren(document.createTextNode(tab === "ask" ? "生成回答 " : "检索文献 "), element("span", "", "↗"));
  ["search-view","answer-view","experiments-view"].forEach(id => $(id).classList.add("hidden"));
  $("empty").classList.toggle("hidden", tab === "experiments");
  if (tab === "experiments") { $("experiments-view").classList.remove("hidden"); loadExperiments(); }
}
document.querySelectorAll(".nav-item").forEach(n => n.addEventListener("click", () => switchTab(n.dataset.tab)));
document.querySelectorAll("[data-query]").forEach(n => n.addEventListener("click", () => { const saved = savedExamples.get(n.dataset.case); $("query").value = currentTab === "ask" && saved ? saved.question : n.dataset.query; $("saved-answer").checked = currentTab === "ask" && Boolean(saved && saved.available); if ($("saved-answer").checked && !["graph","hybrid"].includes($("method").value)) $("method").value = "graph"; $("query").focus(); }));
$("query").addEventListener("input", () => { $("saved-answer").checked = false; });
function evidenceCard(source, quotes = []) {
  const card = element("article", "evidence-item"); card.id = "source-" + source.citation_id;
  const head = element("div", "evidence-head"); head.append(element("span", "source-badge", source.citation_id), element("span", "location", source.source_type === "fulltext" ? "全文 · 第 " + source.page + " 页" : source.page ? "摘要 · 第 " + source.page + " 页" : "摘要"));
  card.append(head, element("h4", "", source.title));
  if (quotes.length) quotes.forEach(q => card.append(element("div", "quote", "“" + q + "”")));
  const details = element("details"); details.append(element("summary", "", "展开完整证据片段"), element("p", "evidence-text", source.text)); card.append(details);
  const links = element("div", "evidence-links"); if (source.url) links.append(safeLink(source.url, "论文来源 ↗"));
  if (source.page) links.append(safeLink(location.origin + "/api/paper/" + source.paper_id + "/pdf#page=" + source.page, "查看保存的全文 ↗")); card.append(links); return card;
}
function svgElement(tag, attrs = {}, text) { const node = document.createElementNS("http://www.w3.org/2000/svg", tag); Object.entries(attrs).forEach(([k,v]) => node.setAttribute(k,v)); if (text !== undefined) node.textContent = text; return node; }
function drawGraph(paper) {
  const svg = $("graph"); svg.replaceChildren();
  const paths = paper.graph_paths || [], links = paths.length ? paths.slice(0,3) : (paper.concept_links || []).slice(0,3);
  if (!links.length) { svg.append(svgElement("text",{x:40,y:110},"该论文主要由文本匹配取回，未形成概念路径。")); $("graph-detail").textContent = "图谱并不覆盖所有论文；保留文本检索结果。"; return; }
  links.forEach((link,i) => { const y = 48 + i * 72; const label = link.label || (link.paper_alignment || {}).label || "concept"; const seed = link.seed ? link.seed.split("/").pop().replaceAll("_"," ") : "主题匹配";
    svg.append(svgElement("line",{x1:92,y1:y,x2:287,y2:y,class:"edge"}),svgElement("line",{x1:305,y1:y,x2:485,y2:120,class:"edge"}));
    svg.append(svgElement("circle",{cx:80,cy:y,r:10,fill:"#e5f1ed",stroke:"#74aa9d"}),svgElement("circle",{cx:295,cy:y,r:9,fill:"#edf3f6",stroke:"#9bb5c2"}));
    svg.append(svgElement("text",{x:20,y:y+26,class:"node-title"},seed.slice(0,26)),svgElement("text",{x:225,y:y+26,class:"node-title"},label.slice(0,29)));
    svg.append(svgElement("text",{x:143,y:y-9,class:"edge-title"},link.hops === undefined ? "标签 / 词组对齐" : link.hops === 0 ? "原概念" : link.hops + " 跳 CSO 关系"));
  });
  svg.append(svgElement("circle",{cx:495,cy:120,r:14,fill:"#168477"}),svgElement("text",{x:462,y:154,class:"node-title"},"所选论文"));
  const rows = paths.flatMap(p => (p.edges || []).map(e => e.source_row));
  $("graph-detail").textContent = rows.length ? "CSO 原始关系记录：" + [...new Set(rows)].join("、") + "。概念路径解释取回原因；论文中的具体结论以右侧原文为准。" : "论文与概念的关联来自题名、摘要或主题标签匹配，属于检索线索。";
}
function renderSearch(result) {
  $("empty").classList.add("hidden"); $("answer-view").classList.add("hidden"); $("search-view").classList.remove("hidden");
  $("result-count").textContent = result.results.length;
  $("search-meta").textContent = names[result.resolved_method || result.method] + " · " + result.candidate_count + " 个候选 · " + result.latency_ms + " ms · " + (result.encoder === "sbert" ? "多语言语义索引" : "LSA 备用索引");
  const chips = $("intent-chips"); chips.replaceChildren(); const intent = result.intent;
  if (intent.year_from || intent.year_to) chips.append(element("span","chip", "年份 " + (intent.year_from || "不限") + " — " + (intent.year_to || "不限")));
  intent.authors.forEach(a => chips.append(element("span","chip","作者 " + a))); intent.institutions.forEach(a => chips.append(element("span","chip","机构 " + a)));
  const papers = $("papers"); papers.replaceChildren();
  function select(paper, button) { document.querySelectorAll(".paper-card").forEach(n => n.classList.remove("selected")); button.classList.add("selected"); drawGraph(paper); $("evidence").replaceChildren(); const evidence = result.evidence.filter(s => s.paper_id === paper.paper_id); $("evidence-count").textContent = evidence.length + " 个片段"; evidence.forEach(s => $("evidence").append(evidenceCard(s))); if (!evidence.length) { $("evidence").append(element("p", "small-note", "该论文未进入当前问答证据预算，或只有元数据。")); if (paper.url) $("evidence").append(safeLink(paper.url,"打开论文来源 ↗")); if (paper.fulltext_pages) $("evidence").append(safeLink(location.origin + "/api/paper/" + paper.paper_id + "/pdf","查看保存的全文 ↗")); } }
  result.results.forEach((paper, i) => { const card = element("button","paper-card"); card.type = "button"; const top = element("div","paper-top"); top.append(element("span","rank",String(paper.rank).padStart(2,"0")), element("span","",String(paper.year || "年份未知"))); if (paper.fulltext_pages) top.append(element("span","tag","全文可用")); card.append(top,element("h3","",paper.title)); card.append(element("p","paper-authors",paper.authors.slice(0,4).map(a => a.name).join(" · ") + (paper.authors.length > 4 ? " et al." : ""))); card.append(element("p","paper-snippet",paper.abstract || "原始数据未提供摘要。")); const tags = element("div","paper-tags"); paper.concept_links.slice(0,3).forEach(l => tags.append(element("span","tag secondary-tag",l.label))); if (paper.graph_paths.length) tags.append(element("span","tag","图谱路径 " + paper.graph_paths.length)); card.append(tags); card.addEventListener("click", () => select(paper,card)); papers.append(card); if (i === 0) select(paper,card); });
  if (!result.results.length) { papers.append(element("div","panel","当前文献库中没有满足所有条件的论文。可检查条件或更换问题。")); $("graph").replaceChildren(); $("evidence").replaceChildren(); }
  $("comparison").classList.toggle("hidden",!result.comparison); $("baseline-list").replaceChildren(); if (result.comparison) result.comparison.results.forEach(p => $("baseline-list").append(element("li","",p.title)));
}
function renderAnswer(result) {
  $("empty").classList.add("hidden"); $("search-view").classList.add("hidden"); $("answer-view").classList.remove("hidden");
  $("answer-meta").textContent = names[result.method] + " · " + (result.generation.model || "未调用模型") + " · " + (result.generation.recorded_demo ? "保存的示例 · " + result.encoder : result.generation.replayed ? "保存的模型响应" : "本次生成") + " · " + result.sources.length + " 个证据片段";
  $("answer").replaceChildren(); $("sources").replaceChildren(); $("limitations").replaceChildren();
  if (!result.answer.answerable) $("answer").append(element("p","claim","当前证据不足以给出有依据的回答。"));
  result.answer.claims.forEach(claim => { const p = element("p","claim",claim.text + " "); claim.citations.forEach(sid => { const b = element("button","citation","[" + sid + "]"); b.addEventListener("click",() => { document.querySelectorAll(".evidence-item").forEach(n => n.classList.remove("highlight")); const source = $("source-" + sid); if (source) { source.classList.add("highlight"); source.scrollIntoView({behavior:"smooth",block:"center"}); } }); p.append(b); }); $("answer").append(p); });
  result.sources.forEach(source => { const quotes = result.answer.claims.flatMap(c => c.quotes.filter(q => q.source_id === source.citation_id).map(q => q.quote)); $("sources").append(evidenceCard(source,[...new Set(quotes)])); });
  $("citation-count").textContent = result.sources.length + " 个来源片段";
  if (result.answer.limitations.length) { $("limitations").append(element("strong","","证据范围与局限")); const list = element("ul"); result.answer.limitations.forEach(t => list.append(element("li","",t))); $("limitations").append(list); }
}
$("query-form").addEventListener("submit",async event => { event.preventDefault(); const query = $("query").value.trim(); if (!query) return; const mode = currentTab; $("submit").disabled = true; message(mode === "ask" ? "正在检索论文、选择证据并生成带引用的回答…" : "正在检索文献与概念关联路径…"); try { currentResult = await api(mode === "ask" ? "/api/ask" : "/api/search",{query,method:$("method").value,compare:$("compare").checked,saved:$("saved-answer").checked}); if (currentTab === mode) { message(""); (mode === "ask" ? renderAnswer : renderSearch)(currentResult); } } catch(error) { message(error.message,true); } finally { $("submit").disabled = false; } });
document.querySelectorAll(".export-button").forEach(n => n.addEventListener("click",() => { if (!currentResult) return; const url = URL.createObjectURL(new Blob([JSON.stringify(currentResult,null,2)],{type:"application/json"})); const a = element("a"); a.href = url; a.download = "scholargraph-result.json"; a.click(); URL.revokeObjectURL(url); }));
async function loadExperiments() { try { currentExperiment = await api("/api/experiments"); renderExperiments(); renderOptimization(); } catch(error) { message(error.message,true); } }
function renderOptimization() {
  const panel = $("optimization-summary");
  if (!panel) return;
  panel.replaceChildren();
  const split = $("optimization-split").value;
  const data = ((currentExperiment || {}).optimization || {})[split];
  if (!data) { panel.append(element("p","small-note","该阶段尚未运行。")); return; }
  const descriptions = {dev:"开发集用于参数选择，数值包含选择偏差。", regression:"原测试问题已用于错误分析，这里作为回归检查。", confirmation:"新增问题在参数选择前冻结；为自建确认集，尚待独立人工复核。", cisi:"使用 CISI 原始相关性判断，全部 76 个有判断的查询；未用于调参。"};
  panel.append(element("p","",data.queries + " 个查询 · 默认方法：" + names[data.selected_default]), element("p","small-note",descriptions[split]));
  if (data.supported_queries < data.queries) panel.append(element("p","small-note",data.supported_queries + " 个查询可解析；其余包含当前规则不支持的否定表达，保留原问题并对所有方法记零分。"));
  if (split !== "cisi") panel.append(element("p","small-note","所有方法用同一扩展标注池重算；所有展示的 Top-10 均已评阅。模型建议不是人工金标准，与下方初始实验的绝对数值不直接比较。"));
  const table = element("table");
  const head = element("tr"); ["方法","nDCG@10","P@10","MRR@10"].forEach(t => head.append(element("th","",t))); table.append(head);
  ["bm25","dense","hybrid","graph","pool_hybrid","weighted","graph_guarded","cross_encoder","graph_cross_encoder"].forEach(method => {
    const m = data.aggregates[method]; if (!m) return;
    const tr = element("tr",method === data.selected_default ? "graph-row" : "");
    [names[method] + (method === data.selected_default ? " · 默认" : ""),m.pooled_ndcg10.toFixed(4),m.precision10_grade2.toFixed(4),m.mrr10_grade2.toFixed(4)].forEach(t => tr.append(element("td","",t))); table.append(tr);
  });
  const wrapper = element("div","table-panel"); wrapper.append(table); panel.append(wrapper);
  [["optimized_vs_hybrid","默认方法 − 原混合检索"],["graph_cross_encoder_vs_cross_encoder","仅增加图加分的变化"]].forEach(([key,title]) => {
    const pair = data.paired[key];
    panel.append(element("p","",title + "：" + (pair.mean_delta>=0 ? "+" : "") + pair.mean_delta.toFixed(4) + "；95% 配对区间 [" + pair.ci95.map(v=>v.toFixed(4)).join(", ") + "]；胜 / 平 / 负 " + [pair.wins,pair.ties,pair.losses].join(" / ") + "。"));
  });
}
function renderExperiments() { const data = currentExperiment; if (!data || data.pending) { message("评估结果尚未生成。完成评估命令后即可在这里查看。 "); return; } const split = $("split").value; const results = data.aggregates[split] || {}; $("metric-bars").replaceChildren(); $("metric-table").replaceChildren(); $("paired").replaceChildren(); $("qa-summary").replaceChildren(); $("external-summary").replaceChildren(); Object.entries(results).forEach(([method,m]) => { const row = element("div","bar-row"); const track = element("div","bar-track"); const bar = element("div","bar-fill" + (method === "graph" ? " graph" : "")); bar.style.width = Math.max(0,Math.min(100,m.pooled_ndcg10*100)) + "%"; track.append(bar); row.append(element("span","",names[method]),track,element("span","bar-value",m.pooled_ndcg10.toFixed(3))); $("metric-bars").append(row); const tr = element("tr",method === "graph" ? "graph-row" : ""); [names[method],m.pooled_ndcg10.toFixed(4),m.precision10_grade2.toFixed(4),m.mrr10_grade2.toFixed(4),m.latency_ms.toFixed(1)+" ms"].forEach(v => tr.append(element("td","",v))); $("metric-table").append(tr); }); const pair = data.graph_vs_hybrid[split]; if (pair && pair.queries) { $("paired").append(element("div","paired-value" + (pair.mean_delta<0 ? " negative" : ""),(pair.mean_delta>=0 ? "+" : "")+pair.mean_delta.toFixed(4)),element("div","paired-detail","Δ pooled nDCG@10 · " + pair.queries + " 个问题"),element("p","paired-detail","95% 配对 bootstrap 区间 ["+pair.ci95.map(v => v.toFixed(4)).join(", ")+"]"),element("p","paired-detail","胜 / 平 / 负："+pair.wins+" / "+pair.ties+" / "+pair.losses),element("p","small-note","区间反映查询抽样变化，未包含模型标注误差。")); } if (data.qa) { $("qa-summary").append(element("h3","","带引用问答对照")); Object.entries(data.qa).forEach(([method,m]) => $("qa-summary").append(element("p","",names[method]+"："+m.questions+" 个问题；已展示陈述的模型评阅支持率 "+(m.citation_precision_llm_judged*100).toFixed(1)+"%；答案完整度 "+m.mean_completeness_answerable.toFixed(2)+" / 2；无答案问题正确拒答 "+m.appropriate_abstentions+" / "+m.reference_unanswerable+"。"))); $("qa-summary").append(element("p","small-note","同一供应商模型承担生成和盲化评阅，可能存在偏好相关性；引用支持率需结合完整度、被拦截陈述和人工复核一起解读。")); } if (data.external_benchmark) { const external = data.external_benchmark; const panel = $("external-summary"); panel.append(element("h3","","CISI · 独立上游相关性判断"), element("p","",external.papers + " 篇信息科学文档，全部 " + external.evaluated_queries + " 个有相关性判断的查询；未使用模型生成标签。")); const table = element("table"); const head = element("tr"); ["方法","nDCG@10","P@10","Recall@10"].forEach(v => head.append(element("th","",v))); table.append(head); Object.entries(external.aggregates).forEach(([method,m]) => { const tr = element("tr",method === "graph" ? "graph-row" : ""); [names[method],m.ndcg10.toFixed(4),m.precision10.toFixed(4),m.recall10.toFixed(4)].forEach(v => tr.append(element("td","",v))); table.append(tr); }); panel.append(table); const p = external.graph_vs_hybrid; panel.append(element("p","","图谱增强 − 混合检索：" + p.mean_delta.toFixed(4) + "，95% 区间 [" + p.ci95.map(v => v.toFixed(4)).join(", ") + "]。"), element("p","small-note","历史信息科学文献的外部迁移实验，不代表 Acemap 全库相关性；与本地模型评阅结果分开解释。")); } }
$("split").addEventListener("change",renderExperiments);
$("optimization-split").addEventListener("change",renderOptimization);
api("/api/status").then(data => {
  $("method").value = data.default_search_method;
  if (data.encoder !== "sbert") ["optimized","weighted","graph_guarded","cross_encoder","graph_cross_encoder"].forEach(value => { const option = $("method").querySelector('option[value="' + value + '"]'); if (option) option.disabled = true; });
}).catch(() => {});
api("/api/status").then(data => { $("stat-papers").textContent=number(data.stats.papers); $("stat-fulltext").textContent=number(data.stats.papers_with_fulltext); $("stat-chunks").textContent=number(data.stats.chunks); $("stat-concepts").textContent=number(data.stats.concepts); $("model-status").textContent=(data.encoder === "sbert" ? "Multilingual MiniLM" : "LSA offline index")+" · "+(data.llm_configured ? data.llm_model+" 已配置" : "问答 API 尚未配置"); }).catch(error => message(error.message,true));

api("/api/examples").then(data => data.examples.forEach(item => savedExamples.set(item.id,item))).catch(() => {});
