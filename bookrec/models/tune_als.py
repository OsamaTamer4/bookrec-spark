"""Optional stage: grid search for the ALS settings.

    python run_pipeline.py --only tune_als

The validation set is cut out of TRAIN. Choosing settings on the test set would
leak information and make the final numbers look better than they are.
"""
from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.sql import functions as F

from bookrec import config
from bookrec.evaluation.metrics import ranking_metrics
from bookrec.models.als import liked_only, make_als, recommend
from bookrec.prep.split import pick_eval_users, split
from bookrec.spark import read, save_json, timed

EXPLICIT_GRID = [dict(rank=r, regParam=g, maxIter=10)
                 for r, g in ((32, 0.05), (32, 0.08), (32, 0.12), (16, 0.08))]
IMPLICIT_GRID = [dict(rank=r, regParam=0.05, alpha=a, maxIter=10)
                 for r, a in ((32, 1.0), (64, 0.3), (64, 1.0), (64, 10.0), (96, 1.0))]


def run(spark):
    fit_part, valid = (df.cache() for df in split(read(spark, "train"), seed=config.SEED + 1))
    users = pick_eval_users(valid, 2000).cache()
    seen = fit_part.join(F.broadcast(users), "user_id").cache()
    results = {"explicit": [], "implicit": []}

    rmse = RegressionEvaluator(metricName="rmse", labelCol="rating", predictionCol="prediction")
    for params in EXPLICIT_GRID:
        with timed(f"explicit {params}"):
            model = make_als(False, **params).fit(fit_part)
            score = rmse.evaluate(model.transform(valid).dropna())
        results["explicit"].append({**params, "rmse": round(score, 4)})
        print(f"      RMSE {score:.4f}")
    for params in IMPLICIT_GRID:
        with timed(f"implicit {params}"):
            model = make_als(True, **params).fit(liked_only(fit_part))
            score = ranking_metrics(recommend(model, users, seen), valid, users)["ndcg"]
        results["implicit"].append({**params, "ndcg": round(score, 4)})
        print(f"      NDCG@{config.K} {score:.4f}")
    save_json("als_tuning", results)
    print("    best explicit:", min(results["explicit"], key=lambda r: r["rmse"]))
    print("    best implicit:", max(results["implicit"], key=lambda r: r["ndcg"]))
