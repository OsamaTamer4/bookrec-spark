"""Checks for the data preparation. Run with:  python -m pytest"""
import pytest

from bookrec.prep.clean import NOISE, clean_ratings
from bookrec.prep.split import split
from bookrec.spark import get_spark


@pytest.fixture(scope="module")
def spark():
    return get_spark("tests")


def test_cleaning_removes_bad_and_duplicate_ratings(spark):
    raw = spark.sql("""SELECT * FROM VALUES (1, 10, 4), (1, 10, 5), (1, 11, 9), (2, 10, NULL), (2, 12, 3)
                       AS t(user_id, book_id, rating)""")
    rows = {(r.user_id, r.book_id, r.rating) for r in clean_ratings(raw).collect()}
    assert rows == {(1, 10, 5), (2, 12, 3)}


def test_split_is_80_20_disjoint_and_repeatable(spark):
    ratings = spark.sql("""SELECT u.id AS user_id, b.id AS book_id, 4 AS rating
                           FROM range(20) u CROSS JOIN range(50) b""")
    pairs = lambda df: {(r.user_id, r.book_id) for r in df.collect()}
    train, test = map(pairs, split(ratings))
    assert len(train) == 800 and len(test) == 200
    assert not train & test
    again = pairs(split(ratings.repartition(7))[1])      # other partitions, same split
    assert again == test


def test_noise_filter(spark):
    names = {"to-read": True, "read-in-2015": True, "kindle": True, "owned-books": True, "favorites": True,
             "fantasy": False, "historical-fiction": False, "young-adult": False, "science": False,
             "graphic-novels": False, "star-wars": False, "5-stars": True}
    for tag, noisy in names.items():
        assert spark.sql(f"SELECT '{tag}' AS tag").where(f"tag rlike r'{NOISE}'").count() == int(noisy), tag
