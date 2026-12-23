"""Scoring shared by the two neighbour models (item CF and content-based).

Both models end up with the same kind of table:

    neighbours: book_id, similar_id, sim      the 50 most similar books per book

They only differ in where `sim` comes from: reader behaviour or book tags.
"""
from pyspark.sql import Window
from pyspark.sql import functions as F

from bookrec import config
from bookrec.models.common import top_k_unseen

BOOK_DAMPING, USER_DAMPING = 25, 10


def keep_top(pairs, n=config.NEIGHBOURS):
    """pairs has each couple once (a < b). Mirror it and keep the n best per book."""
    both = pairs.select(F.col("a").alias("book_id"), F.col("b").alias("similar_id"), "sim").unionAll(
        pairs.select(F.col("b").alias("book_id"), F.col("a").alias("similar_id"), "sim"))
    order = Window.partitionBy("book_id").orderBy(F.desc("sim"), "similar_id")
    return both.withColumn("n", F.row_number().over(order)).where(F.col("n") <= n).drop("n")


def recommend(neighbours, train, users, k=config.K):
    """score(user, book) = sum of the book's similarity to every book the user liked."""
    seen = train.join(F.broadcast(users), "user_id")
    liked = seen.where(F.col("rating") >= config.LIKED).select("user_id", F.col("book_id").alias("liked_id"))
    scores = (
        liked.join(F.broadcast(neighbours), F.col("liked_id") == F.col("similar_id"))
        .groupBy("user_id", "book_id").agg(F.sum("sim").alias("score"))
    )
    return top_k_unseen(scores, seen, k)


def baselines(train):
    """How far each book, and each user, sits above or below the global mean."""
    mean = train.agg(F.avg("rating")).first()[0]
    books = train.groupBy("book_id").agg(
        (F.sum(F.col("rating") - mean) / (F.count("*") + BOOK_DAMPING)).alias("book_bias"))
    users = train.join(F.broadcast(books), "book_id").groupBy("user_id").agg(
        (F.sum(F.col("rating") - mean - F.col("book_bias")) / (F.count("*") + USER_DAMPING)).alias("user_bias"))
    return mean, books, users


def predict(neighbours, train, test):
    """Start from the baseline, then correct it using the user's own ratings.

    base(u,i)       = mean + user_bias(u) + book_bias(i)
    prediction(u,i) = base(u,i) + sum( sim(i,j) * (rating(u,j) - base(u,j)) ) / (sum sim(i,j) + 1)

    j runs over the neighbours of i that u rated. The +1 keeps the correction
    small when there is little evidence.
    """
    mean, book_bias, user_bias = baselines(train)

    def with_base(df):
        return df.join(F.broadcast(book_bias), "book_id", "left") \
            .join(F.broadcast(user_bias), "user_id", "left") \
            .withColumn("base", mean + F.coalesce("user_bias", F.lit(0.0)) + F.coalesce("book_bias", F.lit(0.0))) \
            .drop("user_bias", "book_bias")

    target = with_base(test)
    history = with_base(train).select(
        "user_id", F.col("book_id").alias("similar_id"), (F.col("rating") - F.col("base")).alias("residual"))
    correction = (
        target.select("user_id", "book_id")
        .join(F.broadcast(neighbours), "book_id")
        .join(history, ["user_id", "similar_id"])
        .groupBy("user_id", "book_id")
        .agg((F.sum(F.col("sim") * F.col("residual")) / (F.sum("sim") + 1)).alias("correction"))
    )
    return target.join(correction, ["user_id", "book_id"], "left") \
        .withColumn("prediction", F.col("base") + F.coalesce("correction", F.lit(0.0)))
