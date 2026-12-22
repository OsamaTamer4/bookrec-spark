"""Every path and setting used by the pipeline lives here.

Two run modes keep their files in separate folders:
  full   all 6M ratings (used for the report)
  quick  10% of the users (used for a fast live demo)
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODE = os.environ.get("BOOKREC_MODE", "full")
if MODE not in ("full", "quick"):
    raise ValueError(f"BOOKREC_MODE must be 'full' or 'quick', got {MODE!r}")

# ---------------------------------------------------------------- folders
RAW = ROOT / "data" / "raw"          # downloaded CSV files (shared by both modes)
LAKE = ROOT / "data" / MODE          # Parquet tables written by Spark
OUT = ROOT / "outputs" / MODE        # small result files read by the dashboard

# ---------------------------------------------------------------- dataset
DATA_COMMIT = "6dd165b555a7b47b2dd36743a425776e641ff50c"   # pinned: data never changes
DATA_URL = f"https://raw.githubusercontent.com/zygmuntz/goodbooks-10k/{DATA_COMMIT}"
RAW_FILES = {                        # file name -> expected size in bytes
    "ratings.csv": 72_126_826,
    "books.csv": 3_286_659,
    "tags.csv": 722_480,
    "book_tags.csv": 16_665_883,
}

# ---------------------------------------------------------------- experiment
SEED = 411
QUICK_USER_PERCENT = 10              # share of users kept in quick mode
TEST_FRACTION = 0.20                 # 80/20 split inside every user's history
LIKED = 4                            # a rating of 4 or 5 counts as "relevant"
K = 10                               # Precision@K, Recall@K, NDCG@K
EVAL_USERS = 10_000 if MODE == "full" else 2_000   # users in the ranking evaluation
NEIGHBOURS = 50                      # similar books kept per book (CF and content)


def table(name):
    """Path of a Parquet table, as a string Spark accepts on every OS."""
    return (LAKE / name).as_posix()
