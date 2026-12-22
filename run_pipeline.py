"""Runs the whole project, from raw data to model comparison.

    python run_pipeline.py                  all 6M ratings
    python run_pipeline.py --quick          10% of users, for a live demo
    python run_pipeline.py --only als evaluate      re-run selected stages
    python run_pipeline.py --from als               continue from a stage
    python run_pipeline.py --only benchmark         scalability experiment
"""
import argparse
import importlib
import os
import time

STAGES = {
    "ingest":     ("bookrec.ingest", "Download the data and convert CSV to Parquet"),
    "clean":      ("bookrec.prep.clean", "Clean ratings, books and tags"),
    "explore":    ("bookrec.prep.explore", "Exploratory analysis"),
    "split":      ("bookrec.prep.split", "80/20 train/test split"),
    "popularity": ("bookrec.models.popularity", "Model 1: popularity baseline"),
    "item_cf":    ("bookrec.models.item_cf", "Model 2: item-based collaborative filtering"),
    "als":        ("bookrec.models.als", "Model 3: ALS matrix factorization"),
    "content":    ("bookrec.models.content", "Model 4: content-based TF-IDF"),
    "evaluate":   ("bookrec.evaluation.evaluate", "Score all models and compare"),
}
EXTRA = {
    "benchmark":  ("bookrec.benchmark", "Processing time on different data sizes"),
    "tune_als":   ("bookrec.models.tune_als", "Grid search for the ALS settings"),
}


def main():
    names = list(STAGES) + list(EXTRA)
    parser = argparse.ArgumentParser(description="BookRec pipeline")
    parser.add_argument("--quick", action="store_true", help="use 10%% of the users")
    parser.add_argument("--only", nargs="+", choices=names, metavar="STAGE",
                        help="run only these stages: " + ", ".join(names))
    parser.add_argument("--from", dest="start", choices=list(STAGES), metavar="STAGE",
                        help="run this stage and everything after it")
    args = parser.parse_args()
    if args.quick:
        os.environ["BOOKREC_MODE"] = "quick"     # must be set before bookrec is imported

    stages = list(STAGES)
    if args.only:
        stages = [n for n in names if n in args.only]
    elif args.start:
        stages = stages[stages.index(args.start):]

    from bookrec.spark import get_spark
    begin = time.perf_counter()
    spark = get_spark()
    print(f"Spark {spark.version} | mode: {'quick' if args.quick else 'full'} | "
          f"cores: {spark.sparkContext.defaultParallelism} | Spark UI: {spark.sparkContext.uiWebUrl}")
    for i, name in enumerate(stages, 1):
        module, title = {**STAGES, **EXTRA}[name]
        print(f"\n[{i}/{len(stages)}] {name}: {title}", flush=True)
        start = time.perf_counter()
        spark = get_spark()          # same session, or a new one after the benchmark
        importlib.import_module(module).run(spark)
        print(f"    stage finished in {time.perf_counter() - start:.0f}s", flush=True)
    get_spark().stop()
    print(f"\nDone in {(time.perf_counter() - begin) / 60:.1f} minutes.")
    if "evaluate" in stages:
        print("Open the dashboard with:  streamlit run dashboard/app.py")


if __name__ == "__main__":
    main()
