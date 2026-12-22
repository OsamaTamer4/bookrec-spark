"""Stage 3: exploratory analysis.

Spark does every aggregation. Only the small summaries are collected and saved
as JSON for the dashboard and the report.
"""
from pyspark.sql import functions as F

from bookrec.spark import read, save_json


def rows(df):
    return [r.asDict() for r in df.collect()]


def overview(ratings):
    r = ratings.agg(
        F.count("*").alias("ratings"),
        F.countDistinct("user_id").alias("users"),
        F.countDistinct("book_id").alias("books"),
        F.round(F.avg("rating"), 3).alias("mean_rating"),
        F.round(F.stddev("rating"), 3).alias("std_rating"),
    ).first().asDict()
    r["sparsity_percent"] = round(100 * (1 - r["ratings"] / (r["users"] * r["books"])), 2)
    return r


def activity(ratings, key):
    """Five-number summary of how many ratings each user (or book) has."""
    q = ratings.groupBy(key).count().agg(
        F.percentile_approx("count", [0.0, 0.25, 0.5, 0.75, 1.0], 10000)).first()[0]
    return dict(zip(["min", "q1", "median", "q3", "max"], q))


def long_tail(ratings):
    """What share of all ratings goes to the most popular x% of the books?"""
    counts = ratings.groupBy("book_id").count().orderBy(F.desc("count")).collect()
    total, n, running, out = sum(r["count"] for r in counts), len(counts), 0, []
    for i, r in enumerate(counts, 1):
        running += r["count"]
        if i % max(1, n // 100) == 0 or i == n:
            out.append({"books_percent": round(100 * i / n, 2),
                        "ratings_percent": round(100 * running / total, 2)})
    return out


def run(spark):
    ratings = read(spark, "ratings").cache()
    books, tags = read(spark, "books"), read(spark, "book_tags")

    per_user = ratings.groupBy("user_id").count()
    per_book = ratings.groupBy("book_id").agg(
        F.count("*").alias("ratings"), F.round(F.avg("rating"), 2).alias("mean_rating"))
    eda = {
        "overview": overview(ratings),
        "rating_distribution": rows(ratings.groupBy("rating").count().orderBy("rating")),
        "ratings_per_user": activity(ratings, "user_id"),
        "ratings_per_book": activity(ratings, "book_id"),
        "user_activity_histogram": rows(
            per_user.groupBy((F.floor(F.col("count") / 10) * 10).alias("ratings_from"))
            .agg(F.count("*").alias("users")).orderBy("ratings_from")),
        "long_tail": long_tail(ratings),
        "top_books": rows(per_book.join(books, "book_id").orderBy(F.desc("ratings"))
                          .select("title", "main_author", "ratings", "mean_rating").limit(15)),
        "top_tags": rows(tags.groupBy("tag").agg(F.countDistinct("book_id").alias("books"))
                         .orderBy(F.desc("books"), "tag").limit(20)),
        "books_per_decade": rows(
            books.where("year >= 1900").groupBy((F.floor(F.col("year") / 10) * 10).alias("decade"))
            .agg(F.count("*").alias("books")).orderBy("decade")),
        "popularity_vs_quality": round(per_book.stat.corr("ratings", "mean_rating"), 3),
    }
    save_json("eda", eda)
    o = eda["overview"]
    print(f"    {o['ratings']:,} ratings, {o['users']:,} users, {o['books']:,} books, "
          f"{o['sparsity_percent']}% of the matrix is empty")
