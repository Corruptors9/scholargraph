"use strict";
function graphPathModel(link, labels = {}) {
  const target = link.concept_id || (link.paper_alignment || {}).concept_id;
  if (!target) throw new Error("路径缺少概念 ID");
  const edges = link.edges || [], ids = [link.seed || target], steps = [];
  for (const edge of edges) {
    if (!["forward", "reverse"].includes(edge.traversal) || !Number.isInteger(edge.source_row) || edge.source_row <= 0) throw new Error("路径缺少方向或来源记录");
    if (edge.traversal === "reverse" && !["relatedEquivalent", "preferentialEquivalent"].includes(edge.relation)) throw new Error("不支持逆向遍历下位关系");
    const from = edge.traversal === "reverse" ? edge.target : edge.source;
    const to = edge.traversal === "reverse" ? edge.source : edge.target;
    if (from !== ids[ids.length - 1] || ids.includes(to)) throw new Error("概念路径不连续或包含环");
    ids.push(to); steps.push({...edge, from, to});
  }
  if (ids[ids.length - 1] !== target || (link.hops !== undefined && link.hops !== steps.length)) throw new Error("路径终点或跳数与真实关系不符");
  const label = id => { if (id === target && link.label) return link.label; if (labels[id]) return labels[id]; try { return decodeURIComponent(id.split("/").pop()).replaceAll("_", " "); } catch { return id; } };
  return {nodes: ids.map(id => ({id, label: label(id)})), edges: steps, hops: steps.length,
    kind: link.seed ? "query_path" : "paper_alignment", seed_alignment: link.seed_alignment,
    paper_alignment: link.paper_alignment || link};
}
function graphLabelLines(text, limit = 48) {
  const lines = []; let line = "";
  for (const word of String(text).split(/\s+/)) {
    if (line && line.length + word.length + 1 > limit) { lines.push(line); line = ""; }
    line = line ? line + " " + word : word;
  }
  if (line) lines.push(line);
  return lines;
}
if (typeof module !== "undefined" && module.exports) {
  module.exports = {graphPathModel, graphLabelLines};
} else {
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
document.querySelectorAll("[data-query]").forEach(n => n.addEventListener("click", () => { if (n.dataset.method) { switchTab("search"); $("method").value = n.dataset.method; } const saved = savedExamples.get(n.dataset.case); $("query").value = currentTab === "ask" && saved ? saved.question : n.dataset.query; $("saved-answer").checked = currentTab === "ask" && Boolean(saved && saved.available); if ($("saved-answer").checked && !["graph","hybrid"].includes($("method").value)) $("method").value = "graph"; $("intent-mode").value = n.dataset.intentMode || "rules"; if (n.dataset.intentMode === "llm") $("saved-answer").checked = false; $("query").focus(); }));
$("query").addEventListener("input", () => { $("saved-answer").checked = false; });
$("intent-mode").addEventListener("change", () => { if ($("intent-mode").value === "llm") $("saved-answer").checked = false; });
$("saved-answer").addEventListener("change", () => { if ($("saved-answer").checked) $("intent-mode").value = "rules"; });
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
  const svg = $("graph"), picker = $("graph-path"), detail = $("graph-detail");
  const paths = paper.graph_paths || [], links = paths.length ? paths : (paper.concept_links || []).slice(0,4);
  const labels = Object.fromEntries((currentResult.concept_paths || []).map(p => [p.concept_id,p.label]));
  const models = []; picker.replaceChildren(); picker.onchange=null;
  links.forEach(link => { try { models.push(graphPathModel(link,labels)); } catch { /* Incomplete records must not become invented graph edges. */ } });
  picker.disabled = !models.length;
  if (!models.length) { svg.replaceChildren(svgElement("text",{x:20,y:60},"该论文暂无可展示的完整概念路径。")); svg.setAttribute("viewBox","0 0 580 110"); svg.setAttribute("aria-label","暂无完整概念路径"); detail.textContent = "文本检索仍可能取回该论文；没有概念路径不代表论文不相关。"; return; }
  models.forEach((model,i) => { const option = element("option","",(i+1) + " · " + (model.kind === "paper_alignment" ? "论文标签对齐" : model.hops === 0 ? "直接匹配（0跳）" : model.hops + "跳 CSO 关系") + " · " + model.nodes[model.nodes.length-1].label); option.value = String(i); picker.append(option); });
  function renderPath() {
    const model = models[Number(picker.value) || 0]; svg.replaceChildren(); detail.replaceChildren();
    const relationNames = {superTopicOf:"下位主题",relatedEquivalent:"近等价",preferentialEquivalent:"首选等价"};
    const alignmentNames = {metadata_label:"元数据主题对齐",title_exact_phrase:"题名词组对齐",abstract_exact_phrase:"摘要词组对齐"};
    const nodes = model.nodes.map((node,i) => ({...node,caption:model.kind === "paper_alignment" ? "论文关联概念" : model.hops === 0 ? "查询与论文共同概念" : i === 0 ? "查询种子" : i === model.nodes.length-1 ? "论文关联概念" : "中间概念"}));
    nodes.push({id:paper.paper_id,label:"所选论文",caption:"论文",paper:true});
    let y = 34; const positions = nodes.map(node => { const lines = graphLabelLines(node.label); const position = {...node,y,lines}; y += Math.max(102,62+lines.length*20); return position; });
    svg.setAttribute("viewBox","0 0 580 " + (positions[positions.length-1].y+58));
    svg.setAttribute("aria-label",model.hops + "跳概念关联：" + model.nodes.map(n=>n.label).join(" → ") + " → 所选论文");
    const defs=svgElement("defs"), marker=svgElement("marker",{id:"graph-arrow",viewBox:"0 0 10 10",refX:8,refY:5,markerWidth:6,markerHeight:6,orient:"auto-start-reverse"}); marker.append(svgElement("path",{d:"M 0 0 L 10 5 L 0 10 z",fill:"#8ab9ac"})); defs.append(marker); svg.append(defs);
    positions.forEach((node,i) => {
      if (i) { const previous=positions[i-1], edge=model.edges[i-1]; let text=alignmentNames[model.paper_alignment.method] || "论文概念对齐";
        if (edge) text=(relationNames[edge.relation] || edge.relation) + (edge.traversal === "reverse" ? " · 反向遍历" : "") + " · CSO " + edge.source_row;
        svg.append(svgElement("line",{x1:38,y1:previous.y+14,x2:38,y2:node.y-16,class:"edge","marker-end":"url(#graph-arrow)"}),svgElement("text",{x:78,y:(previous.y+node.y)/2+10,class:"graph-edge-label"},text));
      }
      const circle=svgElement("circle",{cx:38,cy:node.y,r:11,fill:node.paper?"#168477":"#e5f1ed",stroke:"#74aa9d"}); circle.append(svgElement("title",{},node.paper?paper.title:node.id));
      svg.append(circle,svgElement("text",{x:78,y:node.y-12,class:"graph-node-caption"},node.caption));
      const label=svgElement("text",{x:78,y:node.y+10,class:"graph-node-label"}); node.lines.forEach((line,j)=>label.append(svgElement("tspan",{x:78,dy:j?20:0},line))); svg.append(label);
    });
    const count=model.kind === "paper_alignment" ? "仅显示论文标签对齐，没有查询扩展路径。" : model.hops === 0 ? "直接匹配同一概念，0跳 CSO 关系。" : model.hops + "跳 CSO 关系；最后的论文对齐边不计入 CSO 跳数。";
    detail.append(element("p","graph-path-summary",count));
    model.edges.forEach((edge,i)=>detail.append(element("p","graph-path-summary",model.nodes[i].label + " → " + model.nodes[i+1].label + "（" + (relationNames[edge.relation] || edge.relation) + (edge.traversal === "reverse" ? "，反向遍历" : "") + "；CSO 第 " + edge.source_row + " 条）")));
    detail.append(element("p","small-note","概念路径用于解释检索关联；论文结论请核对原文证据。"));
  }
  picker.onchange=renderPath; renderPath();
}
function renderIntent(intent, descriptionId, chipsId) {
  const description = $(descriptionId), chips = $(chipsId); description.replaceChildren(); chips.replaceChildren();
  if (!intent) return;
  const resolution = intent.intent_resolution || {}, generation = resolution.generation || {};
  const source = resolution.used === "llm" ? "LLM 增强 · " + generation.model + (generation.replayed ? " · 保存的解析" : " · 本次识别") : resolution.fallback ? "LLM 暂不可用，已回退规则解析" : "规则匹配";
  const task = {search:"检索", explain:"解释", compare:"比较"}[intent.task] || intent.task;
  description.append(element("p","",source + " · 任务：" + task),element("p","","检索主题：" + intent.retrieval_query));
  if (resolution.message) description.append(element("p","",resolution.message));
  const details = element("details"); details.append(element("summary","","查看意图解析"));
  details.append(element("pre","intent-json",JSON.stringify({topic:intent.topic,retrieval_query:intent.retrieval_query,task:intent.task,year_from:intent.year_from,year_to:intent.year_to,authors:intent.authors,institutions:intent.institutions,document_type:intent.document_type,sort_by:intent.sort_by,limit:intent.limit,intent_resolution:intent.intent_resolution},null,2))); description.append(details);
  if (intent.year_from || intent.year_to) chips.append(element("span","chip", "年份 " + (intent.year_from || "不限") + " — " + (intent.year_to || "不限")));
  intent.authors.forEach(a => chips.append(element("span","chip","作者 " + a))); intent.institutions.forEach(a => chips.append(element("span","chip","机构 " + a)));
  if (intent.document_type) chips.append(element("span","chip","综述标题匹配"));
  if (intent.limit) chips.append(element("span","chip","前 " + intent.limit + " 篇"));
  if (intent.sort_by !== "relevance") chips.append(element("span","chip",intent.sort_by === "publication_date_desc" ? "按发表时间排序" : "按引用数排序"));
}
function renderSearch(result) {
  $("empty").classList.add("hidden"); $("answer-view").classList.add("hidden"); $("search-view").classList.remove("hidden");
  $("result-count").textContent = result.results.length;
  $("search-meta").textContent = names[result.resolved_method || result.method] + " · " + result.candidate_count + " 个候选 · " + result.latency_ms + " ms · " + (result.encoder === "sbert" ? "多语言语义索引" : "LSA 备用索引");
  renderIntent(result.intent,"intent-description","intent-chips");
  const papers = $("papers"); papers.replaceChildren();
  function select(paper, button) { document.querySelectorAll(".paper-card").forEach(n => n.classList.remove("selected")); button.classList.add("selected"); drawGraph(paper); $("evidence").replaceChildren(); const evidence = result.evidence.filter(s => s.paper_id === paper.paper_id); $("evidence-count").textContent = evidence.length + " 个片段"; evidence.forEach(s => $("evidence").append(evidenceCard(s))); if (!evidence.length) { $("evidence").append(element("p", "small-note", "该论文未进入当前问答证据预算，或只有元数据。")); if (paper.url) $("evidence").append(safeLink(paper.url,"打开论文来源 ↗")); if (paper.fulltext_pages) $("evidence").append(safeLink(location.origin + "/api/paper/" + paper.paper_id + "/pdf","查看保存的全文 ↗")); } }
  result.results.forEach((paper, i) => { const card = element("button","paper-card"); card.type = "button"; const top = element("div","paper-top"); top.append(element("span","rank",String(paper.rank).padStart(2,"0")), element("span","",String(paper.year || "年份未知"))); if (paper.fulltext_pages) top.append(element("span","tag","全文可用")); card.append(top,element("h3","",paper.title)); card.append(element("p","paper-authors",paper.authors.slice(0,4).map(a => a.name).join(" · ") + (paper.authors.length > 4 ? " et al." : ""))); card.append(element("p","paper-snippet",paper.abstract || "原始数据未提供摘要。")); const tags = element("div","paper-tags"); paper.concept_links.slice(0,3).forEach(l => tags.append(element("span","tag secondary-tag",l.label))); if (paper.graph_paths.length) tags.append(element("span","tag","图谱路径 " + paper.graph_paths.length)); card.append(tags); card.addEventListener("click", () => select(paper,card)); papers.append(card); if (i === 0) select(paper,card); });
  if (!result.results.length) { papers.append(element("div","panel","当前文献库中没有满足所有条件的论文。可检查条件或更换问题。")); $("graph").replaceChildren(); $("graph").setAttribute("aria-label","暂无符合条件的论文路径"); $("graph-path").replaceChildren(); $("graph-path").disabled=true; $("graph-path").onchange=null; $("graph-detail").textContent="当前没有符合条件的论文。"; $("evidence").replaceChildren(); $("evidence-count").textContent="0 个片段"; }
  $("comparison").classList.toggle("hidden",!result.comparison); $("baseline-list").replaceChildren(); if (result.comparison) result.comparison.results.forEach(p => $("baseline-list").append(element("li","",p.title)));
}
function renderAnswer(result) {
  $("empty").classList.add("hidden"); $("search-view").classList.add("hidden"); $("answer-view").classList.remove("hidden");
  $("answer-meta").textContent = names[result.method] + " · " + (result.generation.model || "未调用模型") + " · " + (result.generation.recorded_demo ? "保存的示例 · " + result.encoder : result.generation.replayed ? "保存的模型响应" : "本次生成") + " · " + result.sources.length + " 个证据片段";
  renderIntent(result.retrieval && result.retrieval.intent,"answer-intent-description","answer-intent-chips");
  $("answer").replaceChildren(); $("sources").replaceChildren(); $("limitations").replaceChildren();
  if (!result.answer.answerable) $("answer").append(element("p","claim","当前证据不足以给出有依据的回答。"));
  result.answer.claims.forEach(claim => { const p = element("p","claim",claim.text + " "); claim.citations.forEach(sid => { const b = element("button","citation","[" + sid + "]"); b.addEventListener("click",() => { document.querySelectorAll(".evidence-item").forEach(n => n.classList.remove("highlight")); const source = $("source-" + sid); if (source) { source.classList.add("highlight"); source.scrollIntoView({behavior:"smooth",block:"center"}); } }); p.append(b); }); $("answer").append(p); });
  result.sources.forEach(source => { const quotes = result.answer.claims.flatMap(c => c.quotes.filter(q => q.source_id === source.citation_id).map(q => q.quote)); $("sources").append(evidenceCard(source,[...new Set(quotes)])); });
  $("citation-count").textContent = result.sources.length + " 个来源片段";
  if (result.answer.limitations.length) { $("limitations").append(element("strong","","证据范围与局限")); const list = element("ul"); result.answer.limitations.forEach(t => list.append(element("li","",t))); $("limitations").append(list); }
}
$("query-form").addEventListener("submit",async event => { event.preventDefault(); const query = $("query").value.trim(); if (!query) return; const mode = currentTab; $("submit").disabled = true; message(($("intent-mode").value === "llm" ? "正在识别搜索意图；" : "") + (mode === "ask" ? "正在检索论文、选择证据并生成带引用的回答…" : "正在检索文献与概念关联路径…")); try { currentResult = await api(mode === "ask" ? "/api/ask" : "/api/search",{query,method:$("method").value,intent_mode:$("intent-mode").value,compare:$("compare").checked,saved:$("saved-answer").checked}); if (currentTab === mode) { message(""); (mode === "ask" ? renderAnswer : renderSearch)(currentResult); } } catch(error) { message(error.message,true); } finally { $("submit").disabled = false; } });
document.querySelectorAll(".export-button").forEach(n => n.addEventListener("click",() => { if (!currentResult) return; const url = URL.createObjectURL(new Blob([JSON.stringify(currentResult,null,2)],{type:"application/json"})); const a = element("a"); a.href = url; a.download = "scholargraph-result.json"; a.click(); URL.revokeObjectURL(url); }));
async function loadExperiments() { try { currentExperiment = await api("/api/experiments"); renderOptimization(); } catch(error) { message(error.message,true); } }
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
  if (split !== "cisi") panel.append(element("p","small-note","所有方法用同一扩展标注池重算；所有展示的 Top-10 均已评阅。模型建议不是人工金标准，与历史初始实验的绝对数值不直接比较。"));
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
  if (data.encoder !== "sbert") document.querySelectorAll("[data-requires-sbert]").forEach(button => { button.disabled=true; button.title="该示例使用已验证的 MiniLM 优化检索配置"; });
}).catch(() => {});
api("/api/status").then(data => { $("stat-papers").textContent=number(data.stats.papers); $("stat-fulltext").textContent=number(data.stats.papers_with_fulltext); $("stat-chunks").textContent=number(data.stats.chunks); $("stat-concepts").textContent=number(data.stats.concepts); $("model-status").textContent=(data.encoder === "sbert" ? "Multilingual MiniLM" : "LSA offline index")+" · "+(data.llm_configured ? data.llm_model+" 已配置" : "问答 API 尚未配置"); }).catch(error => message(error.message,true));

api("/api/examples").then(data => data.examples.forEach(item => savedExamples.set(item.id,item))).catch(() => {});
}
