"""Stage 4: one 80/20 split that all four models share.

The split is made inside each user's history, so every user appears in both
train and test. Rows are ordered by a hash of (user, book, seed), not by rand():
the result is then identical on every laptop, whatever the number of cores.
"""
from pyspark.sql import Window
from pyspark.sql import functions as F

from bookrec import config
from bookrec.spark import read, write


def split(ratings, test_fraction=config.TEST_FRACTION, seed=config.SEED):
    """Return (train, test). They never share a (user, book) pair."""
    user = Window.partitionBy("user_id")
    order = user.orderBy(F.xxhash64("user_id", "book_id", F.lit(seed)), "book_id")
    marked = (
        ratings
        .withColumn("position", F.row_number().over(order))
        .withColumn("in_test", F.col("position") <= F.floor(F.count("*").over(user) * test_fraction))
        .drop("position")
    )
    train = marked.where(~F.col("in_test")).drop("in_test")
    test = marked.where(F.col("in_test")).drop("in_test")
    return train, test


def pick_eval_users(test, n=config.EVAL_USERS, seed=config.SEED):
    """A fixed random sample of users who liked at least one held-out book."""
    return (
        test.where(F.col("rating") >= config.LIKED).select("user_id").distinct()
        .orderBy(F.xxhash64("user_id", F.lit(seed)), "user_id").limit(n)
    )


def run(spark):
    train, test = split(read(spark, "ratings"))
    write(train, "train", 8)
    write(test, "test", 4)
    train, test = read(spark, "train"), read(spark, "test")
    write(pick_eval_users(test), "eval_users", 1)

    n_train, n_test = train.count(), test.count()
    overlap = train.join(test, ["user_id", "book_id"]).count()
    if overlap:
        raise ValueError(f"{overlap} ratings are in both train and test")
    print(f"    train {n_train:,} | test {n_test:,} ({n_test / (n_train + n_test):.1%}) | overlap 0")
    print(f"    users in the ranking evaluation: {read(spark, 'eval_users').count():,}")
