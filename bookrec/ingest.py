"""Stage 1: download the raw CSV files and store them as Parquet.

Schemas are written by hand instead of using inferSchema, because inferring
forces Spark to read every file twice and can guess the wrong type.
"""
import shutil
import urllib.request

from pyspark.sql import functions as F

from bookrec import config
from bookrec.spark import timed, write

SCHEMAS = {
    "ratings": "user_id INT, book_id INT, rating INT",
    "tags": "tag_id INT, tag_name STRING",
    "book_tags": "goodreads_book_id INT, tag_id INT, count INT",
    "books": """book_id INT, goodreads_book_id INT, best_book_id INT, work_id INT,
                books_count INT, isbn STRING, isbn13 STRING, authors STRING,
                original_publication_year DOUBLE, original_title STRING, title STRING,
                language_code STRING, average_rating DOUBLE, ratings_count INT,
                work_ratings_count INT, work_text_reviews_count INT, ratings_1 INT,
                ratings_2 INT, ratings_3 INT, ratings_4 INT, ratings_5 INT,
                image_url STRING, small_image_url STRING""",
}


def download():
    """Fetch each file once. A file with the wrong size is downloaded again."""
    config.RAW.mkdir(parents=True, exist_ok=True)
    for name, size in config.RAW_FILES.items():
        target = config.RAW / name
        if target.exists() and target.stat().st_size == size:
            print(f"    {name}: already here")
            continue
        print(f"    {name}: downloading {size / 1e6:.0f} MB ...", flush=True)
        partial = target.with_suffix(".part")
        with urllib.request.urlopen(f"{config.DATA_URL}/{name}", timeout=60) as src, \
                open(partial, "wb") as dst:
            shutil.copyfileobj(src, dst)
        if partial.stat().st_size != size:
            raise IOError(f"{name} is incomplete. Check your connection and run again.")
        partial.replace(target)


def read_csv(spark, name):
    return (
        spark.read.option("header", True)
        .option("quote", '"').option("escape", '"')     # titles contain commas and quotes
        .schema(SCHEMAS[name])
        .csv((config.RAW / f"{name}.csv").as_posix())
    )


def run(spark):
    download()
    for name in SCHEMAS:
        df = read_csv(spark, name)
        if name == "ratings" and config.MODE == "quick":
            # Keep whole users, never random rows, so each history stays complete.
            bucket = F.pmod(F.xxhash64("user_id", F.lit(config.SEED)), F.lit(100))
            df = df.where(bucket < config.QUICK_USER_PERCENT)
        with timed(f"{name} -> Parquet"):
            write(df, f"raw/{name}")
