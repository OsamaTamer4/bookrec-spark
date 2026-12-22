# BookRec: book recommendations with Apache Spark

AID 411 Big Data course project, Fall 2026.

BookRec builds four recommendation models on 6 million real book ratings, evaluates them on the same train/test split, and shows the results in a Streamlit dashboard.

## Run it

You need **Python 3.10 to 3.13**, **Java 17 or 21** ([Adoptium](https://adoptium.net), tick "Set JAVA_HOME" in the installer), about 5 GB of free disk space and 8 GB of RAM.

```bash
git clone https://github.com/OsamaTamer4/bookrec-spark.git
cd bookrec-spark

python -m venv .venv
.venv\Scripts\activate             # Windows
source .venv/bin/activate          # macOS and Linux

pip install -r requirements.txt
python scripts/setup_windows.py    # Windows only, once
python scripts/check_setup.py      # tells you if something is missing
```

Then run the pipeline and open the dashboard:

```bash
python run_pipeline.py --quick     # 10% of the users, about 4 minutes
python run_pipeline.py             # all ratings, about 15 minutes
streamlit run dashboard/app.py
```

The first run downloads the dataset (93 MB), so it needs an internet connection. Later runs work offline. Times were measured on a small machine with 2 CPU cores and 8 GB of RAM.

<details>
<summary>Other useful commands</summary>

```bash
python run_pipeline.py --only als evaluate    # run selected stages
python run_pipeline.py --from als             # continue from a stage
python run_pipeline.py --only benchmark       # scalability experiment
python run_pipeline.py --only tune_als        # grid search for ALS
python -m pytest                              # tests
```
</details>

<details>
<summary>Problems and fixes</summary>

| Problem | Fix |
|---|---|
| `JAVA_GATEWAY_EXITED` or "Java not found" | Install Java 17, then open a new terminal |
| `HADOOP_HOME` or `winutils` error on Windows | `python scripts/setup_windows.py` |
| `UnsupportedOperationException: getSubject` | Your Java is too new. Use 17 or 21 |
| Out of memory, or the laptop gets very slow | Close other programs, or use `--quick` |
| Nothing works on your laptop | Clone and run the same commands in Google Colab, with `!` before each one |
</details>

## Dataset

[goodbooks-10k](https://github.com/zygmuntz/goodbooks-10k) (CC BY-SA 4.0), collected from Goodreads.

| File | Rows | Content |
|---|---|---|
| `ratings.csv` | 5,976,479 | user, book, rating from 1 to 5 |
| `books.csv` | 10,000 | title, author, year, language |
| `book_tags.csv` | 999,912 | how many readers gave a tag to a book |
| `tags.csv` | 34,252 | tag names |

## Pipeline

```mermaid
flowchart LR
    A[CSV files] --> B[ingest<br>Parquet] --> C[clean] --> D[explore]
    C --> E[split<br>80/20]
    E --> M1[popularity] & M2[item_cf] & M3[als] & M4[content]
    C -- tags --> M4
    M1 & M2 & M3 & M4 --> F[evaluate] --> G[Streamlit<br>dashboard]
```

All processing uses Spark DataFrames, with no Python UDFs, so the work stays inside Spark's optimized engine. Every stage reads and writes Parquet, which means any stage can run again on its own. Pandas appears only in the dashboard, to display finished results.

## Models

| Model | How it works |
|---|---|
| Popularity | Recommends the books that most readers liked. The reference point |
| Item-based CF | Cosine similarity between books, based on readers who liked both |
| ALS | Spark MLlib matrix factorization, trained on stars (explicit) and on likes (implicit) |
| Content-based | TF-IDF of reader tags and author, compared with cosine similarity |

## Results

| Model | RMSE | MAE | Precision@10 | Recall@10 | NDCG@10 | Coverage |
|---|---|---|---|---|---|---|
| Popularity baseline | 0.9540 | 0.7625 | 0.0731 | 0.0485 | 0.0894 | 0.4% |
| Item-based CF | 0.8098 | 0.6222 | 0.2659 | 0.1801 | 0.3204 | 31.6% |
| ALS (explicit ratings) | 0.8085 | 0.6376 | 0.0114 | 0.0088 | 0.0111 | 34.8% |
| ALS (implicit likes) | - | - | 0.2708 | 0.1805 | 0.3188 | 17.9% |
| Content-based (TF-IDF) | 0.8102 | 0.6141 | 0.1551 | 0.1053 | 0.1882 | 77.8% |

A book is relevant when the reader rated it 4 or 5. RMSE and MAE use the whole test set. Ranking metrics use the same 10,000 randomly chosen readers for every model. Coverage is the share of the catalog that appears in at least one list.

**Why the best models win.** Item-based CF and implicit ALS lead because both learn from what thousands of readers liked together. Explicit ALS predicts stars about as well as CF but ranks badly: it only sees ratings that exist, so it never learns that obscure books are unlikely to be read. Content-based ranks third, but it recommends the most varied books and also works for books without ratings.

## Project structure

```
run_pipeline.py            runs all stages in order
bookrec/
  config.py  spark.py      settings and Spark session
  ingest.py                download, CSV to Parquet
  benchmark.py             scalability experiment
  prep/                    cleaning, exploration, train/test split
  models/                  the four models
  evaluation/              metrics and model comparison
dashboard/                 Streamlit app
scripts/                   setup helpers
tests/                     tests for the metrics, cleaning and split
```

## Team

| Name | Part |
|---|---|
| | Setup, ingestion and scalability |
| | Cleaning, exploration and split |
| | Popularity and ALS |
| | Item-based CF and content-based |
| | Evaluation and dashboard |
