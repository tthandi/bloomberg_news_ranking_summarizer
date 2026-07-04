# Bloomberg News Ranking and Summarizer

A public-facing reconstruction of a CS 410 final project on financial news ingestion, retrieval, and extractive summarization.

This repository packages the surviving Bloomberg news dataset, the original preprocessing notebook, and a cleaned Python pipeline into a standalone project that is easy to browse and run on GitHub.

## What It Does

The pipeline supports five core stages:

1. ingest a recovered Bloomberg JSON corpus
2. clean and normalize scraped article text
3. load articles into a shared searchable document format
4. rank relevant articles with a BM25-style retriever
5. generate short extractive summaries from top-ranked results

## Why This Repo Exists

The original course workspace contained:

- the Bloomberg dataset
- the preprocessing notebook
- the final report
- several related homework implementations

It did not contain one clean, preserved final-project repository. This repo is the reconstructed project view: the ranking and summarization pipeline has been rebuilt from the surviving artifacts and cleaned into a standalone package.

## Repository Layout

```text
bloomberg-news-ranking-summarizer/
  README.md
  requirements.txt
  data/
    raw/
      bloomberg_train_set.json
    processed/
      bloomberg_articles.csv
    stopwords.txt
  notebooks/
    CS410_FinalProject_Crawler.ipynb
  outputs/
    retrieval_examples.md
    summary_examples.md
    ranked_results.json
  scripts/
    build_bloomberg_csv.py
    smoke_test_preprocess.py
    demo_retrieval.py
    demo_summary.py
    run_pipeline.py
  src/
    news_pipeline/
      ingest_bloomberg.py
      preprocess.py
      retrieval/
      summarization/
```

## Quick Start

From the repository root:

```bash
python3 scripts/build_bloomberg_csv.py
python3 scripts/smoke_test_preprocess.py
python3 scripts/demo_retrieval.py
python3 scripts/demo_summary.py
python3 scripts/run_pipeline.py "evergrande debt payment dollar note"
```

## Key Outputs

- `outputs/retrieval_examples.md`: side-by-side binary-overlap and BM25 retrieval examples
- `outputs/summary_examples.md`: query-backed extractive summary examples
- `outputs/ranked_results.json`: one end-to-end pipeline run in machine-readable form

## Implementation Notes

- The ingestion layer removes HTML, normalizes whitespace, strips common scrape artifacts, and deduplicates repeated sentences.
- The retrieval layer includes a simple binary-overlap baseline and a stronger BM25-style ranker.
- The summarization layer is intentionally lightweight and extractive: deterministic sentence splitting, query-aware sentence scoring, and greedy redundancy filtering.

## Included Data

- `data/raw/bloomberg_train_set.json`: recovered source dataset, 7,018 articles
- `data/processed/bloomberg_articles.csv`: processed corpus used by the retrieval and summarization pipeline

## Provenance

This is a reconstruction project, not a claim that the contents are the untouched original final submission.

Suggested honest framing:

> Reconstructed implementation of a CS 410 final project on financial news ingestion, ranking, and summarization, based on the surviving dataset, notebook, and report.

## Limitations

- Some Bloomberg scrape artifacts still survive in difficult articles.
- Summaries are extractive, not generative.
- Long analyst quote chains and market roundup formatting can still reduce summary quality on certain documents.

## Requirements

The packaged pipeline uses Python’s standard library only. A `requirements.txt` file is included for repository completeness, but no third-party installation is required for the current workflow.
