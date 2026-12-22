"""Creates the SparkSession and a few small helpers shared by every stage."""
import json
import os
import sys
import time
from contextlib import contextmanager

import psutil
from pyspark.sql import SparkSession

from bookrec import config


def driver_memory_gb():
    """In local mode the driver does all the work, so give it about 55% of the RAM."""
    total = psutil.virtual_memory().total / 1024 ** 3
    return max(2, min(10, int(total * 0.55)))


def get_spark(app="BookRec", cores="*"):
    # Spark on Windows needs winutils.exe; scripts/setup_windows.py puts it here.
    hadoop = config.ROOT / "tools" / "hadoop"
    if os.name == "nt" and (hadoop / "bin" / "winutils.exe").exists():
        os.environ["HADOOP_HOME"] = str(hadoop)
        os.environ["PATH"] = str(hadoop / "bin") + os.pathsep + os.environ["PATH"]
    os.environ["PYSPARK_PYTHON"] = sys.executable
    os.environ.setdefault("SPARK_LOCAL_IP", "127.0.0.1")

    spark = (
        SparkSession.builder.master(f"local[{cores}]").appName(app)
        .config("spark.driver.memory", f"{driver_memory_gb()}g")
        .config("spark.driver.host", "127.0.0.1")
        .config("spark.sql.shuffle.partitions", "32")      # the default (200) is for clusters
        .config("spark.sql.adaptive.enabled", "true")      # merges small partitions at runtime
        .config("spark.serializer", "org.apache.spark.serializer.KryoSerializer")
        .config("spark.ui.showConsoleProgress", "false")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")
    return spark


def read(spark, name):
    """Read one of the project's Parquet tables."""
    if not (config.LAKE / name).exists():
        raise FileNotFoundError(
            f"Table '{name}' does not exist yet ({config.MODE} mode). "
            "Run the earlier stages first: python run_pipeline.py"
        )
    return spark.read.parquet(config.table(name))


def write(df, name, partitions=None):
    """Write a DataFrame as Parquet, replacing any older version."""
    if partitions:
        df = df.coalesce(partitions)
    df.write.mode("overwrite").parquet(config.table(name))


def save_json(name, obj):
    config.OUT.mkdir(parents=True, exist_ok=True)
    (config.OUT / f"{name}.json").write_text(json.dumps(obj, indent=2), encoding="utf-8")


def load_json(name, default=None):
    path = config.OUT / f"{name}.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default


@contextmanager
def timed(label):
    """Print how long a block took. Usage: with timed("x") as t: ...; t["seconds"]"""
    result, start = {}, time.perf_counter()
    yield result
    result["seconds"] = round(time.perf_counter() - start, 1)
    print(f"    {label}: {result['seconds']}s", flush=True)
