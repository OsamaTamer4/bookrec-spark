"""Stage 2: turn the raw tables into clean ones.

ratings    valid, unique (user, book) pairs
books      the columns we need, with missing values handled
book_tags  tags that describe a book's content, without shelf noise
"""
from pyspark.sql import Window
from pyspark.sql import functions as F

from bookrec.spark import read, save_json, write

# On Goodreads a "tag" is really a shelf name. The most common shelves say what a
# reader DID with a book (to-read, owned, kindle, read-in-2015), not what the book
# is ABOUT, so they would make unrelated books look similar.
NOISE = "|".join([
    r"\d{4}",                                       # any year: read-in-2015, 2016-reads
    r"^[\d\W_]+$",                                  # only digits or symbols
    r"(^|-)(to|want|wanna|must|re|currently|have|not|un|still|never)-?(read|reading|buy|get|finish|finished)(-|$)",
    r"(^|-)(read|reads|reading|tbr|dnf|unread|reread|wish|wishlist|finished?|unfinished|abandoned|hold|maybe|someday|next|didn|gave-up|started)(-|$)",
    r"(^|-)(own|owned|have|bought|buy|borrowed|library|shelf|shelfari|bookshelf|bookcase|default|calibre|collection|lent|loaned)(-|$)",
    r"(^|-)(kindle|nook|ebooks?|e-books?|audio|audible|audiobooks?|audio-books?|paperbacks?|hardcovers?|hardbacks?|listened|epub|pdf|overdrive|ibooks)(-|$)",
    r"(^|-)(favou?rites?|faves?|favs?|\d-stars?|recommended|recommendations?|reviewed|review|best|top|loved|liked|rated|all-time|my|i)(-|$)",
    r"(^|-)(book-?clubs?|books-i|series|part-of-a-series|general|misc|other|stuff|english)$",
    r"^(books?|novels?|fiction|series|english|adult|mine|want|done|purchased|signed|scanned|home|meh|arc|netgalley)$",
])


def clean_ratings(raw):
    """Drop nulls and out-of-range values, then keep one rating per (user, book)."""
    valid = raw.dropna().where(F.col("rating").between(1, 5))
    return valid.groupBy("user_id", "book_id").agg(F.max("rating").alias("rating"))


def clean_books(raw):
    return raw.select(
        "book_id", "goodreads_book_id",
        F.trim("title").alias("title"),
        F.trim("authors").alias("authors"),
        F.trim(F.split("authors", ",")[0]).alias("main_author"),
        F.col("original_publication_year").cast("int").alias("year"),
        F.when(F.col("language_code").startswith("en"), "eng")      # en-US, en-GB, en-CA
         .otherwise(F.coalesce("language_code", F.lit("unknown"))).alias("language"),
        "average_rating", "ratings_count",
    ).dropDuplicates(["book_id"])


def clean_tags(book_tags, tags, books, keep=50):
    """Attach tag names, remove noise, and keep each book's strongest tags."""
    good = tags.select("tag_id", F.lower(F.trim("tag_name")).alias("tag")) \
        .where(~F.col("tag").rlike(NOISE) & (F.length("tag") > 2))
    named = (
        book_tags.where("count > 0")
        .join(F.broadcast(good), "tag_id")
        .join(F.broadcast(books.select("goodreads_book_id", "book_id")), "goodreads_book_id")
        .groupBy("book_id", "tag").agg(F.sum("count").alias("count"))
    )
    order = Window.partitionBy("book_id").orderBy(F.desc("count"), "tag")
    return named.withColumn("rank", F.row_number().over(order)) \
        .where(F.col("rank") <= keep).drop("rank")


def run(spark):
    raw = {n: read(spark, f"raw/{n}") for n in ("ratings", "books", "tags", "book_tags")}

    write(clean_books(raw["books"]), "books", 1)
    books = read(spark, "books")
    # A rating for a book we know nothing about cannot be used by the content model.
    ratings = clean_ratings(raw["ratings"]).join(F.broadcast(books.select("book_id")), "book_id")
    write(ratings.select("user_id", "book_id", "rating"), "ratings", 8)
    write(clean_tags(raw["book_tags"], raw["tags"], books), "book_tags", 1)

    before = {n: raw[n].count() for n in ("ratings", "books", "book_tags")}
    after = {n: read(spark, n).count() for n in ("ratings", "books", "book_tags")}
    missing = raw["books"].select(*[
        F.sum(F.col(c).isNull().cast("int")).alias(c)
        for c in ("original_publication_year", "language_code", "original_title", "isbn")
    ]).first().asDict()
    save_json("cleaning", {"rows_before": before, "rows_after": after, "missing_in_books": missing})
    for n in before:
        print(f"    {n}: {before[n]:,} -> {after[n]:,} rows")
