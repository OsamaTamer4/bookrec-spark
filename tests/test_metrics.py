"""Checks the metrics against values worked out by hand. Run with:  python -m pytest"""
from math import log2, sqrt

import pytest

from bookrec.evaluation.metrics import ranking_metrics, rating_metrics
from bookrec.spark import get_spark


@pytest.fixture(scope="module")
def spark():
    return get_spark("tests")


def test_rating_metrics(spark):
    preds = spark.sql("SELECT * FROM VALUES (4, 3.0D), (5, 5.0D), (2, 4.0D) AS t(rating, prediction)")
    result = rating_metrics(preds)
    assert result["rmse"] == pytest.approx(sqrt((1 + 0 + 4) / 3))
    assert result["mae"] == pytest.approx(1.0)


def test_ranking_metrics(spark):
    # User 1 liked books 10 and 11 (12 got 2 stars). The list hits at ranks 1 and 3.
    # User 2 liked book 20 and got no hit, so every metric is 0 for that user.
    test = spark.sql("""SELECT * FROM VALUES (1, 10, 5), (1, 11, 4), (1, 12, 2), (2, 20, 5)
                        AS t(user_id, book_id, rating)""")
    recs = spark.sql("""SELECT * FROM VALUES (1, 10, 1), (1, 12, 2), (1, 11, 3), (2, 30, 1)
                        AS t(user_id, book_id, rank)""")
    users = spark.sql("SELECT * FROM VALUES (1), (2) AS t(user_id)")
    result = ranking_metrics(recs, test, users, k=10)
    ndcg = (1 + 1 / log2(4)) / (1 + 1 / log2(3))
    assert result["precision"] == pytest.approx((2 / 10 + 0) / 2)
    assert result["recall"] == pytest.approx((2 / 2 + 0) / 2)
    assert result["ndcg"] == pytest.approx((ndcg + 0) / 2)
