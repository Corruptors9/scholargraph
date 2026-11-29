"use strict";
const assert = require("node:assert/strict");
const fs = require("node:fs");
const crypto = require("node:crypto");
const path = require("node:path");
const test = require("node:test");
const {graphPathModel, graphLabelLines} = require("../web/app.js");
const root = path.join(__dirname,"..");
const read = name => JSON.parse(fs.readFileSync(path.join(root,name),"utf8"));
const example = read("data/research/multihop_demo.json");
const graph = read("data/graph.json");
const labels = Object.fromEntries(graph.nodes.map(n=>[n.id,n.label]));

test("a zero-hop match and a paper-only alignment each use one concept node", () => {
  const id = example.path.seed;
  const direct = graphPathModel({seed:id,concept_id:id,label:labels[id],hops:0,edges:[]},labels);
  assert.deepEqual(direct.nodes.map(n=>n.id),[id]);
  assert.equal(direct.edges.length,0);
  assert.equal(direct.hops,0);
  const aligned = graphPathModel({concept_id:id,label:labels[id],method:"metadata_label"},labels);
  assert.equal(aligned.nodes.length,1);
  assert.equal(aligned.kind,"paper_alignment");
});

test("the demo reconstructs three distinct concepts from two real CSO records", () => {
  const model = graphPathModel(example.path,labels);
  assert.deepEqual(model.nodes.map(n=>n.label),["text processing","text summarization","automatic summarization"]);
  assert.equal(new Set(model.nodes.map(n=>n.id)).size,3);
  assert.equal(model.hops,2);
  assert.deepEqual(model.edges.map(e=>e.source_row),[1012,1014]);
  for (const edge of model.edges) {
    assert.ok(graph.edges.some(raw=>["source","target","relation","source_row"].every(k=>raw[k]===edge[k])));
  }
  const papers = fs.readFileSync(path.join(root,"data/research/papers.jsonl"),"utf8").trim().split(/\r?\n/).map(line=>JSON.parse(line));
  const paper = papers.find(p=>p.paper_id===example.paper_id);
  assert.ok(paper);
  assert.equal(paper.title,example.paper_title);
  assert.ok(paper.concept_links.some(link=>link.concept_id===example.path.concept_id && link.method===example.path.paper_alignment.method));
});

test("reverse equivalence follows the actual traversal direction", () => {
  const edge = graph.edges.find(e=>e.relation==="preferentialEquivalent" && e.source!==e.target);
  const model = graphPathModel({seed:edge.target,concept_id:edge.source,hops:1,edges:[{...edge,traversal:"reverse"}]},labels);
  assert.deepEqual(model.nodes.map(n=>n.id),[edge.target,edge.source]);
  assert.equal(model.edges[0].source_row,edge.source_row);
});

test("missing edges, disconnected chains and reversed hierarchy cannot invent paths", () => {
  assert.throws(()=>graphPathModel({...example.path,edges:[]},labels));
  assert.throws(()=>graphPathModel({...example.path,edges:[...example.path.edges].reverse()},labels));
  const edge = example.path.edges[0];
  assert.throws(()=>graphPathModel({seed:edge.target,concept_id:edge.source,hops:1,edges:[{...edge,traversal:"reverse"}]},labels));
});

test("the visible example uses the recorded query and ordinary optimized method", () => {
  const html = fs.readFileSync(path.join(root,"web/index.html"),"utf8");
  assert.ok(html.includes('data-query="'+example.query+'" data-method="'+example.method+'" data-requires-sbert'));
  assert.ok(html.includes('id="graph-path"'));
  assert.equal(example.observed_rank,1);
  assert.ok(example.observed_graph_feature>0);
  for (const [name,expected] of Object.entries(example.inputs_sha256)) {
    assert.equal(crypto.createHash("sha256").update(fs.readFileSync(path.join(root,name))).digest("hex"),expected);
  }
});

test("wrapping preserves full concept labels rather than truncating identical prefixes", () => {
  const text = "cross language information retrieval with multiple distinct concepts";
  const lines = graphLabelLines(text,30);
  assert.ok(lines.length>1);
  assert.equal(lines.join(" "),text);
});
