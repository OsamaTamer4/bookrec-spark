"""Model 2: item-based collaborative filtering.

Two books are similar when the same readers liked both of them:

    sim(a, b) = readers who liked both / sqrt(likes of a * likes of b)      (cosine)
                * both / (both + SHRINK)                                    (shrinkage)

Shrinkage lowers the similarity of pairs that share only a few readers, because
a high cosine based on 3 people is mostly luck.

Why item-based and not user-based: there are 10,000 books but 53,000 users, so
comparing books needs about 28 times fewer pairs than comparing users.
"""
from pyspark.sql import functions as F

from bookrec import config
from bookrec.models.common import save_preds, save_recs, save_time
from bookrec.models.neighbours import keep_top, predict, recommend
from bookrec.spark import read, timed, write

SHRINK = 50
MIN_COMMON = 5       # ignore pairs with fewer common readers


def fit(train):
    liked = train.where(F.col("rating") >= config.LIKED).select("user_id", "book_id")
    likes = liked.groupBy("book_id").count()

    # Join every reader's liked books with themselves. a < b counts each pair once.
    a = liked.select("user_id", F.col("book_id").alias("a"))
    b = liked.select("user_id", F.col("book_id").alias("b"))
    common = a.join(b, "user_id").where("a < b") \
        .groupBy("a", "b").agg(F.count("*").alias("both")).where(F.col("both") >= MIN_COMMON)

    pairs = (
        common
        .join(F.broadcast(likes.select(F.col("book_id").alias("a"), F.col("count").alias("likes_a"))), "a")
        .join(F.broadcast(likes.select(F.col("book_id").alias("b"), F.col("count").alias("likes_b"))), "b")
        .select("a", "b", (F.col("both") / F.sqrt(F.col("likes_a") * F.col("likes_b"))
                           * F.col("both") / (F.col("both") + SHRINK)).alias("sim"))
    )
    return keep_top(pairs)


def run(spark):
    train, test = read(spark, "train"), read(spark, "test")
    with timed("similarities") as t_train:
        write(fit(train), "neighbours/item_cf", 1)
    neighbours = read(spark, "neighbours/item_cf")
    with timed("recommend") as t_rec:
        save_recs("item_cf", recommend(neighbours, train, read(spark, "eval_users")))
    with timed("predict ratings"):
        save_preds("item_cf", predict(neighbours, train, test))
    save_time("item_cf", t_train["seconds"], t_rec["seconds"])
