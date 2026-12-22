"""Evaluation metrics, written with Spark DataFrames.

A test book is RELEVANT when the user rated it 4 or 5. For one user:

  Precision@K = relevant books in the top K / K
  Recall@K    = relevant books in the top K / all relevant books of the user
  NDCG@K      = DCG / best possible DCG, where a hit at rank r is worth 1 / log2(r + 1),
                so a hit at the top of the list is worth more than one at the bottom

The final value is the mean over all evaluation users. A user with no hits, or
with no recommendations at all, counts as 0.
"""
from pyspark.sql import functions as F

from bookrec import config


def rating_metrics(preds):
    error = F.col("prediction") - F.col("rating")
    r = preds.agg(F.sqrt(F.avg(error * error)).alias("rmse"), F.avg(F.abs(error)).alias("mae")).first()
    return {"rmse": r["rmse"], "mae": r["mae"]}


def per_user_ranking(recs, test, users, k=config.K):
    """One row per evaluation user with precision, recall and ndcg."""
    relevant = test.where(F.col("rating") >= config.LIKED).join(F.broadcast(users), "user_id") \
        .select("user_id", "book_id")
    hits = (
        recs.where(F.col("rank") <= k).join(relevant, ["user_id", "book_id"])
        .groupBy("user_id")
        .agg(F.count("*").alias("hits"), F.sum(1 / F.log2(F.col("rank") + 1)).alias("dcg"))
    )
    # Best case: the first min(K, relevant) positions are all hits.
    ideal = F.expr(f"aggregate(sequence(1, least({k}, n_relevant)), 0D, (s, r) -> s + 1 / log2(r + 1))")
    return (
        relevant.groupBy("user_id").agg(F.count("*").cast("int").alias("n_relevant"))
        .join(hits, "user_id", "left").fillna(0, ["hits", "dcg"])
        .select("user_id", "n_relevant",
                (F.col("hits") / k).alias("precision"),
                (F.col("hits") / F.col("n_relevant")).alias("recall"),
                (F.col("dcg") / ideal).alias("ndcg"))
    )


def ranking_metrics(recs, test, users, k=config.K):
    return per_user_ranking(recs, test, users, k) \
        .agg(*[F.avg(c).alias(c) for c in ("precision", "recall", "ndcg")]).first().asDict()
