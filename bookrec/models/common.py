"""Steps shared by all models."""
from pyspark.sql import Window
from pyspark.sql import functions as F

from bookrec import config
from bookrec.spark import load_json, save_json, write


def top_k_unseen(scores, seen, k=config.K):
    """Best k books per user, after removing books the user already rated in train."""
    order = Window.partitionBy("user_id").orderBy(F.desc("score"), "book_id")
    return (
        scores.join(seen.select("user_id", "book_id"), ["user_id", "book_id"], "left_anti")
        .withColumn("rank", F.row_number().over(order))
        .where(F.col("rank") <= k)
        .select("user_id", "book_id", "rank")
    )


def save_recs(model, recs):
    write(recs, f"recs/{model}", 1)


def save_preds(model, preds):
    """Ratings live between 1 and 5, so predictions are clipped to that range."""
    clipped = F.least(F.greatest(F.col("prediction"), F.lit(1.0)), F.lit(5.0))
    write(preds.select("user_id", "book_id", "rating", clipped.alias("prediction")),
          f"preds/{model}", 4)


def save_time(model, train_seconds, recommend_seconds):
    times = load_json("model_times", {})
    times[model] = {"train_seconds": train_seconds, "recommend_seconds": recommend_seconds}
    save_json("model_times", times)
