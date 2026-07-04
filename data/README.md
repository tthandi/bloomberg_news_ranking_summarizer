# Data Notes

This directory includes both the recovered raw dataset and the processed corpus used by the pipeline.

- `raw/bloomberg_train_set.json`: original recovered article export
- `processed/bloomberg_articles.csv`: generated from the raw JSON by `scripts/build_bloomberg_csv.py`
- `stopwords.txt`: stopword list used during token normalization

The processed CSV is checked in so the retrieval and summarization demos can run immediately after cloning the repository.
