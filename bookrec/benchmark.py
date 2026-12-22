"""Extra stage: how does processing time grow with the data, and what do Parquet
and more CPU cores give us?

    python run_pipeline.py --only benchmark

Experiments
  1. data size   10%, 25%, 50% and 100% of the users
  2. format      the same query on CSV and on Parquet
  3. cores       the same work with 1, 2, 4 ... cores
"""
import os
import time

from pyspark.sql import functions as F

from bookrec import config
from bookrec.ingest import read_csv
from bookrec.models import als, item_cf
from bookrec.prep.split import split
from bookrec.spark import get_spark, read, save_json

SIZES = (10, 25, 50, 100)


def seconds(action, repeat=1):
    """Best of `repeat` runs: the best run is the one least disturbed by other programs."""
    best = float("inf")
    for _ in range(repeat):
        start = time.perf_counter()
        action()
        best = min(best, time.perf_counter() - start)
    return round(best, 2)


def force(df):
    """Spark is lazy. Writing to 'noop' computes every row without saving anything."""
    df.write.format("noop").mode("overwrite").save()


def data_size(spark):
    ratings, rows = read(spark, "ratings"), []
    bucket = F.pmod(F.xxhash64("user_id", F.lit(99)), F.lit(100))
    # The smallest size runs twice and the first run is thrown away: at the start the
    # Java engine is still compiling the code, which would make that point too slow.
    for i, percent in enumerate((SIZES[0],) + SIZES):
        part = ratings.where(bucket < percent).cache()
        row = {"percent": percent, "ratings": part.count()}       # count() also fills the cache
        row["split"] = seconds(lambda: [force(df) for df in split(part)])
        row["als_train"] = seconds(lambda: als.make_als(False, **als.EXPLICIT).fit(part))
        row["item_cf"] = seconds(lambda: force(item_cf.fit(part)))
        part.unpersist()
        if i > 0:
            rows.append(row)
            print("   ", row, flush=True)
    return rows


def file_format(spark):
    query = {
        "Average of one column": lambda df: df.agg(F.avg("rating")).collect(),
        "Group by book": lambda df: force(df.groupBy("book_id").agg(F.avg("rating"))),
    }
    csv, parquet = read_csv(spark, "ratings"), read(spark, "raw/ratings")
    if config.MODE == "quick":
        print("    note: in quick mode Parquet holds fewer rows, so skip this comparison")
        return []
    rows = [{"query": name, "csv": seconds(lambda: run(csv), 3), "parquet": seconds(lambda: run(parquet), 3)}
            for name, run in query.items()]
    size = lambda path: round(sum(f.stat().st_size for f in path) / 1e6, 1)
    rows.append({"query": "File size (MB)", "csv": size([config.RAW / "ratings.csv"]),
                 "parquet": size((config.LAKE / "raw" / "ratings").glob("*.parquet"))})
    for row in rows:
        print("   ", row, flush=True)
    return rows


def cpu_cores():
    """Each setting needs a new SparkSession, because the core count is fixed at start."""
    available, tries, n = os.cpu_count(), [], 1
    while n < available:
        tries.append(n)
        n *= 2
    rows = []
    for n in tries + [available]:
        spark = get_spark(cores=n)
        ratings = read(spark, "ratings").cache()
        ratings.count()
        rows.append({"cores": n, "seconds": seconds(lambda: force(ratings.groupBy("user_id", "book_id").agg(
            F.max("rating"), F.xxhash64("user_id", "book_id"))), 3)})
        print("   ", rows[-1], flush=True)
        spark.stop()
    return rows


def run(spark):
    print("    1. data size")
    result = {"cpu_count": os.cpu_count(), "data_size": data_size(spark)}
    print("    2. CSV or Parquet")
    result["file_format"] = file_format(spark)
    spark.stop()
    print("    3. CPU cores")
    result["cpu_cores"] = cpu_cores()
    save_json("benchmark", result)
