"""Model 3: ALS matrix factorization with Spark MLlib.

Two versions are trained, because the assignment measures two different things:

  als_explicit  learns the star ratings themselves -> good RMSE and MAE
  als_implicit  learns who liked what              -> good top-10 lists

Explicit ALS only sees the ratings that exist. It never learns that a book nobody
opened is probably not interesting, so it happily recommends obscure books.
Implicit ALS treats every missing pair as a weak "no", which fixes that.
"""
from pyspark.ml.recommendation import ALS
from pyspark.sql import functions as F

from bookrec import config
from bookrec.models.common import save_preds, save_recs, save_time, top_k_unseen
from bookrec.spark import read, timed

# Chosen by bookrec/models/tune_als.py on a validation set taken from train.
EXPLICIT = dict(rank=32, regParam=0.08, maxIter=10)
IMPLICIT = dict(rank=96, regParam=0.05, alpha=1.0, maxIter=10)


def make_als(implicit, **params):
    return ALS(userCol="user_id", itemCol="book_id",
               ratingCol="confidence" if implicit else "rating",
               implicitPrefs=implicit, nonnegative=False,
               coldStartStrategy="nan", seed=config.SEED,
               numUserBlocks=8, numItemBlocks=8, **params)


def liked_only(train):
    """Implicit input: 4 stars -> confidence 1, 5 stars -> confidence 2."""
    return train.where(F.col("rating") >= config.LIKED) \
        .select("user_id", "book_id", (F.col("rating") - 3).cast("float").alias("confidence"))


def recommend(model, users, seen, k=config.K):
    """Ask for extra books, because the ones already read are removed afterwards."""
    longest = seen.groupBy("user_id").count().agg(F.max("count")).first()[0]
    scores = (
        model.recommendForUserSubset(users, k + longest)
        .select("user_id", F.explode("recommendations").alias("r"))
        .select("user_id", "r.book_id", F.col("r.rating").alias("score"))
    )
    return top_k_unseen(scores, seen, k)


def run(spark):
    train, test = read(spark, "train").cache(), read(spark, "test")
    users = read(spark, "eval_users")
    seen = train.join(F.broadcast(users), "user_id").cache()
    mean = train.agg(F.avg("rating")).first()[0]

    for implicit, params in ((False, EXPLICIT), (True, IMPLICIT)):
        name = "als_implicit" if implicit else "als_explicit"
        with timed(f"{name} train") as t_train:
            model = make_als(implicit, **params).fit(liked_only(train) if implicit else train)
        with timed(f"{name} recommend") as t_rec:
            save_recs(name, recommend(model, users, seen))
        if not implicit:      # implicit scores are preferences, not stars: no RMSE for them
            preds = model.transform(test).withColumn(
                "prediction", F.coalesce(F.nanvl("prediction", F.lit(mean)), F.lit(mean)))
            save_preds(name, preds)
        save_time(name, t_train["seconds"], t_rec["seconds"])
