"""BookRec dashboard. Start it with:  streamlit run dashboard/app.py"""
import pandas as pd
import streamlit as st

import charts
import data

st.set_page_config(page_title="BookRec", page_icon="📚", layout="wide")

modes = data.available_modes()
if not modes:
    st.title("BookRec")
    st.warning("There are no results yet. Run the pipeline first, then refresh this page:")
    st.code("python run_pipeline.py --quick")
    st.stop()

with st.sidebar:
    st.title("📚 BookRec")
    page = st.radio("Page", ["Dataset", "Recommendations", "New reader", "Model comparison", "Performance"])
    mode = st.selectbox("Results from", modes, format_func={
        "full": "Full run (6M ratings)", "quick": "Quick run (10% of users)"}.get)

comparison = data.result(mode, "comparison")
LABELS = {r["model"]: r["label"] for r in comparison}


def figure(fig):
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})


def book_table(ids, **extra):
    """Show books in the given order, with optional extra columns."""
    books = data.table(mode, "books").set_index("book_id").reindex(ids)
    shown = pd.DataFrame({"Title": books["title"], "Author": books["main_author"],
                          "Year": books["year"].astype("Int64").astype(str).replace("<NA>", "")})
    for name, values in extra.items():
        shown[name] = values
    shown.index = range(1, len(shown) + 1)
    st.dataframe(shown, width="stretch")


# ------------------------------------------------------------------ pages
def dataset_page():
    eda, cleaning = data.result(mode, "eda"), data.result(mode, "cleaning")
    o = eda["overview"]
    st.header("The dataset")
    for col, (label, value) in zip(st.columns(5), [
        ("Ratings", f"{o['ratings']:,}"), ("Readers", f"{o['users']:,}"), ("Books", f"{o['books']:,}"),
        ("Average rating", f"{o['mean_rating']:.2f}"), ("Empty cells in the matrix", f"{o['sparsity_percent']}%"),
    ]):
        col.metric(label, value)

    left, right = st.columns(2)
    with left:
        st.subheader("Most ratings are 4 or 5 stars")
        d = eda["rating_distribution"]
        figure(charts.columns([f"{r['rating']} ★" for r in d], [r["count"] for r in d], y_title="Ratings"))
    with right:
        tail = eda["long_tail"]
        at10 = min(tail, key=lambda r: abs(r["books_percent"] - 10))["ratings_percent"]
        st.subheader(f"The top 10% of books get {at10:.0f}% of the ratings")
        figure(charts.line([r["books_percent"] for r in tail], [r["ratings_percent"] for r in tail],
                           "Most popular x% of the books", "Share of ratings (%)", markers=False))
    left, right = st.columns(2)
    with left:
        st.subheader("How many books readers rated")
        h = eda["user_activity_histogram"]
        figure(charts.columns([f"{r['ratings_from']}-{r['ratings_from'] + 9}" for r in h],
                              [r["users"] for r in h], "Ratings per reader", "Readers"))
    with right:
        st.subheader("Most common tags after cleaning")
        t = eda["top_tags"][:10]
        figure(charts.bars([r["tag"] for r in t], [r["books"] for r in t], "Books with this tag"))

    st.subheader("Most rated books")
    top = pd.DataFrame(eda["top_books"])
    top.columns = ["Title", "Author", "Ratings", "Average"]
    top.index += 1
    st.dataframe(top, width="stretch")

    st.subheader("What cleaning changed")
    st.dataframe(pd.DataFrame({"Rows before": cleaning["rows_before"], "Rows after": cleaning["rows_after"]}))
    st.caption("Book tags shrink the most: shelves such as to-read, owned or kindle say nothing about a book's content.")


def recommendations_page():
    st.header("Recommendations for a reader")
    recs = data.table(mode, "recs")
    left, right = st.columns(2)
    user = left.selectbox("Reader ID", sorted(recs["user_id"].unique()), help="Type a number to search")
    model = right.selectbox("Model", list(LABELS), index=list(LABELS).index("item_cf"), format_func=LABELS.get)

    test = data.table(mode, "test_likes")
    liked_later = set(test.loc[test["user_id"] == user, "book_id"])
    mine = recs[(recs["user_id"] == user) & (recs["model"] == model)].sort_values("rank")
    ids = mine["book_id"].tolist()
    hits = ["✓" if b in liked_later else "" for b in ids]

    st.subheader(f"{hits.count('✓')} of {len(ids)} recommended books are in the reader's hidden test likes")
    book_table(ids, **{"In test likes": hits})
    st.caption("The model never saw the test likes. A book without ✓ may still be a good suggestion: "
               "we only know the reader did not rate it 4 or 5 in the test set.")

    st.subheader("What this reader liked in the training data")
    history = data.table(mode, "train_history")
    history = history[history["user_id"] == user].sort_values(["rating", "book_id"], ascending=[False, True]).head(15)
    book_table(history["book_id"].tolist(), Rating=history["rating"].tolist())


def new_reader_page():
    st.header("Recommendations for a new reader")
    st.write("Pick a few books you like. The lists are built live from the similarity tables.")
    books = data.table(mode, "books").sort_values("likes", ascending=False)
    titles = dict(zip(books["book_id"], books["title"] + " · " + books["main_author"]))
    liked = st.multiselect("Books you like", list(titles), default=[books["book_id"].iloc[0]], format_func=titles.get)
    if not liked:
        st.info("Choose at least one book.")
        return
    left, right = st.columns(2)
    for col, name, title, why in (
        (left, "similar_item_cf", "Item-based CF", "Books liked by the same readers"),
        (right, "similar_content", "Content-based", "Books with similar tags or the same author"),
    ):
        with col:
            st.subheader(title)
            st.caption(why)
            ids = data.recommend_from_books(data.table(mode, name), liked)
            if ids:
                book_table(ids)
            else:
                st.info("There is not enough data about these books.")


def comparison_page():
    st.header("Model comparison")
    best, second = sorted(comparison, key=lambda r: -r["ndcg"])[:2]
    verdict = f"**{best['label']}** gives the best top-10 lists (highest NDCG@10)."
    if second["ndcg"] > 0.97 * best["ndcg"]:
        verdict = f"**{best['label']}** and **{second['label']}** are practically tied for the best top-10 lists."
    st.write(f"All models use the same 80/20 split and the same {len(data.table(mode, 'recs')['user_id'].unique()):,} "
             f"readers. {verdict}")
    st.dataframe(
        pd.DataFrame([{
            "Model": r["label"], "RMSE": r["rmse"], "MAE": r["mae"], "Precision@10": r["precision"],
            "Recall@10": r["recall"], "NDCG@10": r["ndcg"], "Catalog coverage (%)": 100 * r["coverage"],
            "Training time (s)": r.get("train_seconds"),
        } for r in comparison]).set_index("Model").style.format(
            {"RMSE": "{:.4f}", "MAE": "{:.4f}", "Precision@10": "{:.4f}", "Recall@10": "{:.4f}",
             "NDCG@10": "{:.4f}", "Catalog coverage (%)": "{:.1f}", "Training time (s)": "{:.0f}"}, na_rep="-"),
        width="stretch")
    st.caption("RMSE and MAE: lower is better. Everything else: higher is better. Implicit ALS predicts "
               "preference, not stars, so it has no RMSE or MAE.")

    left, right = st.columns(2)
    with left:
        st.subheader("Ranking quality (NDCG@10)")
        rows = sorted(comparison, key=lambda r: -r["ndcg"])
        figure(charts.bars([r["label"] for r in rows], [r["ndcg"] for r in rows], fmt=".3f", highlight=best["label"]))
    with right:
        st.subheader("Rating error (RMSE)")
        rows = sorted((r for r in comparison if r["rmse"]), key=lambda r: r["rmse"])
        figure(charts.bars([r["label"] for r in rows], [r["rmse"] for r in rows], fmt=".3f", highlight=rows[0]["label"]))

    left, right = st.columns(2)
    with left:
        st.subheader("How much of the catalog gets recommended")
        rows = sorted(comparison, key=lambda r: -r["coverage"])
        figure(charts.bars([r["label"] for r in rows], [r["coverage"] for r in rows], fmt=".1%"))
    with right:
        st.subheader("NDCG@10 by length of reading history")
        segments = pd.DataFrame({LABELS[m]: {g: v["ndcg"] for g, v in s.items()}
                                 for m, s in data.result(mode, "segments").items()}).T
        names = {"short (under 75)": "Under 75", "medium (75-99)": "75-99", "long (100+)": "100+"}
        segments = segments.rename(columns=names)
        order = [c for c in names.values() if c in segments]
        st.dataframe(segments[order].style.format("{:.3f}"), width="stretch")
        st.caption("Books each reader rated in the training data.")

    st.subheader("Why the results look like this")
    st.markdown("""
- **Popularity** gives everyone the same famous books, so it ignores personal taste and shows almost none of the catalog.
- **Item-based CF** uses direct evidence: many readers liked both books. Readers here have about 90 training ratings
  each, which is plenty for reliable similarities, and book series create very strong pairs.
- **Explicit ALS** predicts stars well but ranks badly. It only learns from ratings that exist, so it never learns
  that obscure books are unlikely to be read, and it puts them on top.
- **Implicit ALS** learns from likes and treats missing books as weak negatives. That one change fixes the ranking
  problem. It can link books through shared hidden factors even when few readers rated both, so it copes better with
  less data: compare the quick run with the full run.
- **Content-based** knows only tags and authors, not quality or what people read together. It ranks below CF and
  implicit ALS, but it shows the most variety and is the only model that works for a book without ratings.
""")


def performance_page():
    st.header("Performance and scalability")
    bench = data.result(mode, "benchmark")
    if not bench:
        st.info("Run the scalability experiment to fill this page:")
        st.code("python run_pipeline.py --only benchmark" + (" --quick" if mode == "quick" else ""))
        return
    st.write(f"Measured on a computer with {bench['cpu_count']} CPU cores.")
    size = bench["data_size"]
    for col, (key, title) in zip(st.columns(3), [
        ("split", "Train/test split"), ("als_train", "ALS training"), ("item_cf", "Item CF similarities")]):
        with col:
            st.subheader(title)
            figure(charts.line([r["ratings"] for r in size], [r[key] for r in size], "Ratings", "Seconds", 280))
    left, right = st.columns(2)
    with left:
        st.subheader("CSV or Parquet")
        if bench["file_format"]:
            st.dataframe(pd.DataFrame(bench["file_format"]).rename(columns={
                "query": "Test", "csv": "CSV", "parquet": "Parquet"}).set_index("Test"), width="stretch")
            st.caption("Queries are in seconds. Parquet is compressed and reads only the columns it needs.")
        else:
            st.info("Only measured in the full run.")
    with right:
        st.subheader("CPU cores")
        cores = bench["cpu_cores"]
        figure(charts.columns([str(r["cores"]) for r in cores], [r["seconds"] for r in cores],
                              "Cores", "Seconds", 280, fmt=".2f", labels=True))


{"Dataset": dataset_page, "Recommendations": recommendations_page, "New reader": new_reader_page,
 "Model comparison": comparison_page, "Performance": performance_page}[page]()
