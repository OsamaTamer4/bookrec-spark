"""Stage 9: score every model with the same users, the same test set and the same code."""
import csv

from pyspark.sql import functions as F

from bookrec import config
from bookrec.evaluation.metrics import per_user_ranking, rating_metrics
from bookrec.spark import load_json, read, save_json

MODELS = {
    "popularity": "Popularity baseline",
    "item_cf": "Item-based CF",
    "als_explicit": "ALS (explicit ratings)",
    "als_implicit": "ALS (implicit likes)",
    "content": "Content-based (TF-IDF)",
}


def beyond_accuracy(recs, popularity, n_books):
    """Two extra views that accuracy hides: variety, and how obvious the books are."""
    r = recs.join(F.broadcast(popularity), "book_id", "left").agg(
        F.countDistinct("book_id").alias("different"), F.avg("popularity_rank").alias("rank")).first()
    return {"coverage": r["different"] / n_books, "avg_popularity_rank": r["rank"]}


def by_activity(per_user, history):
    """NDCG for users with short, medium and long reading histories."""
    group = F.when(F.col("n_train") < 75, "short (under 75)") \
        .when(F.col("n_train") < 100, "medium (75-99)").otherwise("long (100+)")
    rows = per_user.join(history, "user_id").groupBy(group.alias("group")) \
        .agg(F.avg("ndcg").alias("ndcg"), F.count("*").alias("users")).collect()
    return {r["group"]: {"ndcg": round(r["ndcg"], 4), "users": r["users"]} for r in rows}


def export_for_dashboard(spark):
    """Small Parquet files, so the dashboard starts without Spark."""
    out = config.OUT / "dashboard"
    users = read(spark, "eval_users")
    recs = None
    for name in MODELS:
        r = read(spark, f"recs/{name}").withColumn("model", F.lit(name))
        recs = r if recs is None else recs.unionByName(r)
    tables = {
        "books": read(spark, "books").join(read(spark, "popularity").select("book_id", "likes"), "book_id", "left"),
        "recs": recs.orderBy("user_id"),
        "train_history": read(spark, "train").join(F.broadcast(users), "user_id").orderBy("user_id"),
        "test_likes": read(spark, "test").where(F.col("rating") >= config.LIKED)
                      .join(F.broadcast(users), "user_id").orderBy("user_id"),
        "similar_item_cf": read(spark, "neighbours/item_cf").orderBy("book_id"),
        "similar_content": read(spark, "neighbours/content").orderBy("book_id"),
    }
    for name, df in tables.items():
        df.coalesce(1).write.mode("overwrite").parquet((out / name).as_posix())


def run(spark):
    test, users = read(spark, "test").cache(), read(spark, "eval_users").cache()
    history = read(spark, "train").join(F.broadcast(users), "user_id") \
        .groupBy("user_id").agg(F.count("*").alias("n_train")).cache()
    popularity = read(spark, "popularity").orderBy(F.desc("likes"), "book_id").select("book_id") \
        .withColumn("popularity_rank", F.monotonically_increasing_id() + 1).cache()
    n_books = read(spark, "books").count()
    times = load_json("model_times", {})

    table, segments = [], {}
    for name, label in MODELS.items():
        recs = read(spark, f"recs/{name}")
        per_user = per_user_ranking(recs, test, users).cache()
        row = {"model": name, "label": label, "rmse": None, "mae": None}
        if (config.LAKE / "preds" / name).exists():
            row.update(rating_metrics(read(spark, f"preds/{name}")))
        row.update(per_user.agg(*[F.avg(c).alias(c) for c in ("precision", "recall", "ndcg")]).first().asDict())
        row.update(beyond_accuracy(recs, popularity, n_books))
        table.append({k: round(v, 4) if isinstance(v, float) else v for k, v in {**row, **times.get(name, {})}.items()})
        segments[name] = by_activity(per_user, history)

    save_json("comparison", table)
    save_json("segments", segments)
    with open(config.OUT / "comparison.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    export_for_dashboard(spark)
    show(table)


def show(table):
    k = config.K
    print(f"\n    {'Model':<25}{'RMSE':>8}{'MAE':>8}{f'P@{k}':>8}{f'R@{k}':>8}{f'NDCG@{k}':>9}{'Coverage':>10}")
    for r in table:
        stars = "".join(f"{r[m]:>8.4f}" if r[m] is not None else f"{'-':>8}" for m in ("rmse", "mae"))
        print(f"    {r['label']:<25}{stars}{r['precision']:>8.4f}{r['recall']:>8.4f}{r['ndcg']:>9.4f}{r['coverage']:>10.1%}")
