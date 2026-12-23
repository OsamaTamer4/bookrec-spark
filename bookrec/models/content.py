"""Model 4: content-based filtering with TF-IDF.

Each book becomes a "document" whose words are its reader tags plus its author.
A tag repeated by many readers appears several times, so it weighs more. Books
are compared by the cosine of their TF-IDF vectors. Ratings are not used here,
so a brand new book can be recommended as soon as it has tags.
"""
from pyspark.ml import Pipeline
from pyspark.ml.feature import IDF, CountVectorizer, Normalizer
from pyspark.ml.functions import vector_to_array
from pyspark.sql import Window
from pyspark.sql import functions as F

from bookrec.models.common import save_preds, save_recs, save_time
from bookrec.models.neighbours import keep_top, predict, recommend
from bookrec.spark import read, timed, write

VOCABULARY = 3000
TERMS_PER_BOOK = 30        # only the strongest terms, so common ones do not explode the join
AUTHOR_WEIGHT = 3


def documents(books, tags):
    """One row per book: an array of terms, each repeated log2(1 + count) times."""
    tag_words = tags.withColumn("times", F.ceil(F.log2(F.col("count") + 1)).cast("int")) \
        .select("book_id", F.expr("array_repeat(concat('tag:', tag), times)").alias("words"))
    author_words = books.select(
        "book_id", F.array_repeat(F.concat(F.lit("author:"), F.lower("main_author")), AUTHOR_WEIGHT).alias("words"))
    return tag_words.unionByName(author_words) \
        .groupBy("book_id").agg(F.flatten(F.collect_list("words")).alias("words"))


def tfidf(docs):
    """Long table (book_id, term, weight) with unit-length vectors."""
    model = Pipeline(stages=[
        CountVectorizer(inputCol="words", outputCol="tf", vocabSize=VOCABULARY, minDF=3),
        IDF(inputCol="tf", outputCol="tfidf"),
        Normalizer(inputCol="tfidf", outputCol="unit"),
    ]).fit(docs)
    weights = (
        model.transform(docs)
        .select("book_id", F.posexplode(vector_to_array("unit")).alias("term", "weight"))
        .where("weight > 0")
    )
    order = Window.partitionBy("book_id").orderBy(F.desc("weight"), "term")
    return weights.withColumn("n", F.row_number().over(order)) \
        .where(F.col("n") <= TERMS_PER_BOOK).drop("n")


def fit(books, tags):
    weights = tfidf(documents(books, tags)).cache()
    a = weights.select("term", F.col("book_id").alias("a"), F.col("weight").alias("wa"))
    b = weights.select("term", F.col("book_id").alias("b"), F.col("weight").alias("wb"))
    # Cosine of unit vectors = dot product = sum over the terms both books share.
    pairs = a.join(b, "term").where("a < b").groupBy("a", "b").agg(F.sum(F.col("wa") * F.col("wb")).alias("sim"))
    return keep_top(pairs)


def run(spark):
    train, test = read(spark, "train"), read(spark, "test")
    with timed("TF-IDF similarities") as t_train:
        write(fit(read(spark, "books"), read(spark, "book_tags")), "neighbours/content", 1)
    neighbours = read(spark, "neighbours/content")
    with timed("recommend") as t_rec:
        save_recs("content", recommend(neighbours, train, read(spark, "eval_users")))
    with timed("predict ratings"):
        save_preds("content", predict(neighbours, train, test))
    save_time("content", t_train["seconds"], t_rec["seconds"])
