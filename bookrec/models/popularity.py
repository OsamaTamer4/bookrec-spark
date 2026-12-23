"""Model 1: popularity baseline. Everyone gets the same books.

Ranking   books ordered by how many people liked them (rated 4 or 5)
Rating    damped mean: a book with few ratings is pulled towards the global mean,
          so one lucky 5-star rating cannot put a book on top

          prediction(i) = (sum of ratings of i + D * global mean) / (count of i + D)
"""
from pyspark.sql import functions as F

from bookrec import config
from bookrec.models.common import save_preds, save_recs, save_time, top_k_unseen
from bookrec.spark import read, timed, write

DAMPING = 25


def fit(train):
    mean = train.agg(F.avg("rating")).first()[0]
    return train.groupBy("book_id").agg(
        F.sum((F.col("rating") >= config.LIKED).cast("int")).alias("likes"),
        ((F.sum("rating") + DAMPING * mean) / (F.count("*") + DAMPING)).alias("damped_mean"),
    ), mean


def run(spark):
    train, test = read(spark, "train"), read(spark, "test")
    with timed("train") as t_train:
        stats, mean = fit(train)
        write(stats, "popularity", 1)
    stats = read(spark, "popularity")

    with timed("recommend") as t_rec:
        users = read(spark, "eval_users")
        seen = train.join(F.broadcast(users), "user_id")
        # Nobody has read more than `longest` books, so this many candidates is always enough.
        longest = seen.groupBy("user_id").count().agg(F.max("count")).first()[0]
        top = stats.orderBy(F.desc("likes"), "book_id").limit(longest + config.K) \
            .select("book_id", F.col("likes").alias("score"))
        save_recs("popularity", top_k_unseen(users.crossJoin(F.broadcast(top)), seen))

    preds = test.join(F.broadcast(stats), "book_id", "left") \
        .withColumn("prediction", F.coalesce("damped_mean", F.lit(mean)))
    save_preds("popularity", preds)
    save_time("popularity", t_train["seconds"], t_rec["seconds"])
