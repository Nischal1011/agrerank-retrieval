# Analysis code for the arXiv extended version

This folder contains the scripts behind the statistical supplement (Appendices A–I) of the extended version of
"Consensus-Anchored Expansion for Noise-Resilient Re-ranking" (SIGIR 2026, DOI 10.1145/3805712.3809634).
Table 11 of the paper maps each script to the tables and figures it produces. The `out/` folder holds the
resulting CSV and JSON files, so the numbers in the paper can be checked without re-running the pipeline.

## Requirements

Python 3.12 with `numpy`, `scipy`, `pandas`, `statsmodels`, `matplotlib`, `pytrec_eval`, `rank_bm25` and
`sentence-transformers` (cross-encoder `cross-encoder/ms-marco-MiniLM-L-12-v2`).

## Inputs

- **TREC DL 2021 and 2022.** Relevance judgments from `ir_datasets` (`msmarco-passage-v2/trec-dl-2021` and
  `trec-dl-2022`), read from `~/.ir_datasets`. Candidate pools are the per-query `.npz` caches written by
  `src/reranker_eval/agre_rank_with_baselines.py` to `cache/<dataset>_k<k>/` (BM25 top-k from Pyserini,
  candidate and query embeddings from `text-embedding-3-large`).
- **Diagnostic corpus.** `data/qqset.json` (100 queries), `data/master_in_embedding_order.jsonl` with its
  embeddings, `data/noisy_corpus_10k.jsonl` with its embeddings, and cached query embeddings in
  `data/qset_embeddings/openai-large/`.

Cross-encoder scores are cached in `out/*.pkl` on first use; these caches are not included and are rebuilt
automatically.

## Running

Run the scripts from this folder, for example:

```
python reproduce_trec.py        # scaling, sensitivity and ablation (Table 10)
python eval_stats.py            # significance tests and mixed model (Table 17)
python stats_additions.py       # markers in Table 2, Proposition H.2, diagnostic paired tests
python figures.py               # supplementary figures
```
