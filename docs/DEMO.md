# ScholarGraph demonstration guide

The application uses a frozen research corpus. Network/API availability is not required for ordinary local search after the embedding model is cached. `--encoder lsa` provides a model-download-free retrieval alternative. The saved QA JSON files are independently inspectable even without API access.

## A five-minute walkthrough

1. Start the application with the command in the README and open `http://127.0.0.1:8765`.
2. In **文献检索**, try `dense passage retrieval`. Compare the graph-enhanced and hybrid rankings. Select a paper, inspect its concept links, and open the original PDF at the cited page.
3. Try `papers on question answering by Danqi Chen since 2020`. Explain that the conditions operate on this fixed corpus and publication metadata, not an exhaustive author search.
4. In **证据问答**, use `Query2doc 如何利用大语言模型进行查询扩展？`. Click a citation and inspect the original quote. The method's pseudo-document generation should be grounded in the paper overview, with implementation details supported only when present in the selected passages.
5. Try `Compare Query2doc and locally trained word embeddings as query expansion methods.`. Show evidence from both papers and any stated limitations. Do not infer universal superiority from different experiments.
6. Try `What exact accuracy will DPR achieve on our private unpublished campus dataset?`. The assistant should abstain because the corpus contains no evidence about that private dataset.
7. In **实验对照**, compare the held-out local queries, graph ablations, and the independent CISI benchmark. Show confidence intervals and negative results as well as individual successes.

## What changed after the initial prototype

- A frozen, deduplicated scholarly corpus and a concept–paper–passage graph replaced per-question live API dependence for the research experiments.
- BM25 and multilingual dense retrieval are fused under a shared candidate cap. Graph traversal supplies a bounded, auditable reranking feature with relation/hop weights and a semantic gate.
- Open-paper abstracts are extracted from page one when available; bibliographic strings in the API's abstract field are flagged and excluded as evidence.
- A JSON-based generation pipeline requires source IDs and exact supporting quotes. Invalid citations or quotes withhold the affected statements. These checks establish traceability, not semantic entailment.
- Fixed queries, blind pooled assessment, paired bootstrap intervals, graph ablations, external upstream relevance judgments, and source/response checksums make the results reviewable.

## Results to discuss candidly

- The graph feature does not establish an overall improvement over the hybrid baseline. Both the local test-query experiment and external CISI comparison have mean nDCG differences slightly below zero, with paired intervals spanning zero.
- The local pool uses LLM-assisted judgments and awaits independent human review. Inspect the review sheet before making stronger relevance claims.
- The QA judge is the same provider/model family as the generator. Its apparent citation support rate must be interpreted with completeness, withheld claims and direct evidence inspection.
- The two-hop variant matches the one-hop result in these aggregate runs: increasing graph depth did not produce a measured advantage here.
- Historical CISI information-science abstracts are a separate transfer benchmark, not a relevance gold standard for the Acemap corpus.

## Material locations

- `results/research/sbert/summary.json`: local retrieval and paired QA summary.
- `results/research/sbert/human_review.csv`: suggested labels with a blank human-grade column.
- `results/research/sbert/qa/`: saved answers, source passages and separate judgments.
- `results/benchmarks/cisi/summary.json`: independent upstream-qrels experiment.
- `data/research/corpus_manifest.json`: corpus counts and source hashes.
- `data/research/fulltext_manifest.json`: attribution and PDF checksums.

The repository omits course reports, personal information and API credentials. Keep any course-specific AI-use documentation in a separate local delivery folder.
