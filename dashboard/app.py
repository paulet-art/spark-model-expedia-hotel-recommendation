from pathlib import Path
import glob

import numpy as np
import pandas as pd
import plotly.express as px
import pyarrow.parquet as pq
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
GOLD = ROOT / "data/gold/expedia"
RESULTS = ROOT / "results/benchmark_results"
TEST_CUTOFF = "2014-11-01"
COLOR = "#1f4e79"

st.set_page_config(page_title="Expedia Hotel Recommendations", layout="wide")


def read_summary(name):
    files = glob.glob(str(GOLD / name / "*.parquet"))
    if not files:
        return None
    return pd.concat(pd.read_parquet(f) for f in files)


def read_csv(name):
    path = RESULTS / name
    if not path.exists():
        return None
    return pd.read_csv(path)


def count_rows(folder):
    files = glob.glob(str(folder / "*.parquet"))
    return sum(pq.read_metadata(f).num_rows for f in files), len(files)


def folder_size_gb(folder):
    return sum(f.stat().st_size for f in folder.rglob("*") if f.is_file()) / 1024 ** 3


def missing(name, what):
    st.warning(what + " not found. Missing: " + name + ". Run the notebook that creates it.")


page = st.sidebar.radio(
    "Navigation",
    ["Overview", "Explore Data", "Hotel Recommendations", "Model Performance", "Spark Performance", "About"]
)
st.sidebar.caption("Expedia Hotel Recommendations with Apache Spark")


if page == "Overview":
    st.title("Expedia Hotel Recommendations")
    st.write("**Goal:** for each hotel search, recommend the 5 hotel clusters the customer is most likely to book. There are 100 clusters. The score is MAP@5.")

    train_rows, train_files = count_rows(ROOT / "data/silver/expedia/train")
    test_rows, _ = count_rows(ROOT / "data/silver/expedia/test")
    booking = read_summary("booking_summary")
    metrics = read_csv("model_metrics.csv")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Training searches", f"{train_rows:,}")
    c2.metric("Kaggle test searches", f"{test_rows:,}")
    c3.metric("Hotel clusters", 100)
    if booking is not None:
        c4.metric("Bookings", f"{int(booking[booking.is_booking == 1].total_events.iloc[0]):,}")

    st.subheader("How the project works")
    st.write(
        "1. **Bronze:** raw CSV files copied and converted to Parquet.\n"
        "2. **Silver:** cleaned data, duplicates removed.\n"
        "3. **Gold:** new features such as past popularity of clusters per destination, then scaled and reduced.\n"
        "4. **Machine learning:** Logistic Regression in Spark MLlib, trained on bookings before Nov 2014 and tested on Nov-Dec 2014."
    )

    st.subheader("Spark and model summary")
    if metrics is not None:
        best = metrics.sort_values("map5", ascending=False).iloc[0]
        c1, c2, c3 = st.columns(3)
        c1.metric("Best model", best.model)
        c2.metric("MAP@5", best.map5)
        c3.metric("Top-5 hit rate", best.top5)
    else:
        missing("results/benchmark_results/model_metrics.csv", "Model results")
    st.caption("Spark runs locally on this laptop. Data is stored as Parquet, split in " + str(train_files) + " files.")


elif page == "Explore Data":
    st.title("Explore Data")
    st.caption("These tables were created by Spark in the feature notebook. Nothing here loads the full dataset.")

    booking = read_summary("booking_summary")
    if booking is not None:
        st.subheader("Bookings and clicks")
        booking["type"] = booking.is_booking.map({0: "Click", 1: "Booking"})
        c1, c2 = st.columns(2)
        c1.plotly_chart(px.pie(booking, names="type", values="total_events", color_discrete_sequence=[COLOR, "#e07b39"]), width="stretch")
        c2.dataframe(booking.drop(columns="is_booking"), hide_index=True)
        st.write("Only about 8% of searches end in a booking. Most rows are clicks.")
    else:
        missing("booking_summary", "Booking summary")

    bycluster = read_summary("booking_by_cluster")
    if bycluster is not None:
        st.subheader("Most popular hotel clusters (bookings)")
        top = bycluster.sort_values("total_bookings", ascending=False).head(15)
        top["hotel_cluster"] = top.hotel_cluster.astype(str)
        st.plotly_chart(px.bar(top, x="hotel_cluster", y="total_bookings", color_discrete_sequence=[COLOR]), width="stretch")
    else:
        missing("booking_by_cluster", "Cluster bookings")

    monthly = read_summary("monthly_summary")
    if monthly is not None:
        st.subheader("Searches by month")
        st.plotly_chart(px.bar(monthly.sort_values("search_month"), x="search_month", y="total_searches", color_discrete_sequence=[COLOR]), width="stretch")

    dest = read_summary("destination_summary")
    if dest is not None:
        st.subheader("Destinations")
        st.write("Number of destinations:", f"{len(dest):,}")
        st.plotly_chart(px.bar(dest.sort_values("total_searches", ascending=False).head(15).astype({"srch_destination_id": str}),
                               x="srch_destination_id", y="total_searches", color_discrete_sequence=[COLOR]), width="stretch")
        pick = st.number_input("Look up a destination id", min_value=0, value=int(dest.sort_values("total_searches").iloc[-1].srch_destination_id))
        found = dest[dest.srch_destination_id == pick]
        if len(found) == 0:
            st.info("That destination id is not in the data.")
        else:
            st.write("Searches for this destination:", f"{int(found.total_searches.iloc[0]):,}")

    st.subheader("Missing values")
    files = sorted(glob.glob(str(ROOT / "data/silver/expedia/train/*.parquet")))
    if files:
        sample = pq.ParquetFile(files[0]).read_row_group(0).to_pandas().head(200000)
        nulls = (sample.isnull().mean() * 100).round(2)
        nulls = nulls[nulls > 0].sort_values(ascending=False).reset_index()
        nulls.columns = ["column", "percent_missing"]
        st.caption("Calculated on a sample of " + f"{len(sample):,}" + " silver rows.")
        if len(nulls) == 0:
            st.write("No missing values in the sample.")
        else:
            st.plotly_chart(px.bar(nulls, x="column", y="percent_missing", color_discrete_sequence=[COLOR]), width="stretch")
    else:
        missing("data/silver/expedia/train", "Silver data")


elif page == "Hotel Recommendations":
    st.title("Hotel Recommendations")
    st.write(
        "Pick a real search from the **test period (Nov-Dec 2014)**. The saved Logistic Regression model gives a probability for each of the 100 clusters, "
        "and we show the 5 highest. The model never saw these searches during training."
    )
    st.caption("You cannot type a brand new search here, because the model needs the full 757-feature pipeline (history tables, PCA, scaling) which is not saved as a model. Real held-out searches are used instead.")

    model_path = ROOT / "results/lr_model"
    data_path = GOLD / "model_ready_v2/full"

    if not model_path.exists():
        missing("results/lr_model", "Trained model")
        st.stop()
    if not data_path.exists():
        missing("data/gold/expedia/model_ready_v2/full", "Model-ready data")
        st.stop()

    @st.cache_resource
    def get_spark():
        from pyspark.sql import SparkSession
        return SparkSession.builder.appName("dashboard").master("local[2]") \
            .config("spark.driver.memory", "4g").config("spark.sql.shuffle.partitions", "8") \
            .config("spark.local.dir", str(ROOT / "spark_tmp")).getOrCreate()

    @st.cache_data(show_spinner="Spark is scoring a sample of test searches...")
    def score_sample():
        from pyspark.ml import PipelineModel
        from pyspark.ml.functions import vector_to_array
        from pyspark.sql import functions as F
        spark = get_spark()
        full = spark.read.parquet(str(data_path))
        counts = full.filter(F.col("date_time") < TEST_CUTOFF).groupBy("label").count().collect()
        counts = sorted(counts, key=lambda r: (-r["count"], str(r["label"])))
        labels = [int(r["label"]) for r in counts]
        test = full.filter(F.col("date_time") >= TEST_CUTOFF).sample(0.004, seed=7).limit(1500)
        model = PipelineModel.load(str(model_path))
        scored = model.transform(test).select("date_time", "srch_destination_id", "label", vector_to_array("probability").alias("p")).toPandas()
        probs = np.vstack(scored.p.values)[:, :len(labels)]
        order = np.argsort(-probs, axis=1)[:, :5]
        scored["top5"] = [[labels[j] for j in row] for row in order]
        scored["top5_prob"] = [[float(probs[i, j]) for j in row] for i, row in enumerate(order)]
        scored["label"] = scored.label.astype(int)
        return scored.drop(columns="p")

    try:
        scored = score_sample()
    except Exception as error:
        st.error("Could not run the model: " + str(error))
        st.stop()

    scored["hit"] = [lab in top for lab, top in zip(scored.label, scored.top5)]
    scored["ap5"] = [1 / (top.index(lab) + 1) if lab in top else 0 for lab, top in zip(scored.label, scored.top5)]

    c1, c2 = st.columns(2)
    month = c1.selectbox("Search month", ["All", "November", "December"])
    dests = sorted(scored.srch_destination_id.unique())
    dest = c2.selectbox("Destination id", ["All"] + [int(d) for d in dests])

    view = scored
    if month != "All":
        view = view[view.date_time.dt.month == (11 if month == "November" else 12)]
    if dest != "All":
        view = view[view.srch_destination_id == dest]

    st.write("Searches matching your choice:", len(view), "of", len(scored))
    if len(view) == 0:
        st.info("No searches match. Try another destination or month.")
        st.stop()

    number = st.number_input("Search number", min_value=1, max_value=len(view), value=1)
    row = view.iloc[int(number) - 1]

    st.subheader("The search")
    c1, c2, c3 = st.columns(3)
    c1.metric("Date", str(row.date_time.date()))
    c2.metric("Destination id", int(row.srch_destination_id))
    c3.metric("Real booked cluster", int(row.label))

    st.subheader("Top 5 recommended clusters")
    table = pd.DataFrame({"rank": range(1, 6), "hotel_cluster": row.top5, "probability": [round(p, 4) for p in row.top5_prob]})
    table["is_real_booking"] = table.hotel_cluster == row.label
    c1, c2 = st.columns(2)
    c1.dataframe(table, hide_index=True)
    c2.plotly_chart(px.bar(table.assign(hotel_cluster=table.hotel_cluster.astype(str)), x="hotel_cluster", y="probability", color_discrete_sequence=[COLOR]), width="stretch")
    if row.label in row.top5:
        st.success("The real cluster is at rank " + str(row.top5.index(row.label) + 1) + ".")
    else:
        st.error("The real cluster is not in the top 5 for this search.")

    st.subheader("How good is this sample?")
    c1, c2, c3 = st.columns(3)
    c1.metric("MAP@5 on sample", round(scored.ap5.mean(), 4))
    c2.metric("Top-5 hit rate", round(scored.hit.mean(), 4))
    c3.metric("Sample size", len(scored))


elif page == "Model Performance":
    st.title("Model Performance")
    st.write("**MAP@5** gives full credit if the real cluster is ranked first, half if second, a third if third, and so on up to 5. It is 0 if the cluster is not in the top 5.")

    metrics = read_csv("model_metrics.csv")
    base = read_summary("baseline_results")
    if metrics is None:
        missing("results/benchmark_results/model_metrics.csv", "Model results")
        st.stop()

    st.subheader("Old features vs improved features")
    st.caption("Same Logistic Regression, same 20% of the training rows, same test rows.")
    cmp = metrics[metrics.model == "Logistic Regression (20% sample)"].copy()
    cmp["features"] = cmp.features.map({"old": "Old features", "new": "Improved features"})
    st.plotly_chart(px.bar(cmp, x="features", y="map5", text="map5", color_discrete_sequence=[COLOR]), width="stretch")
    gain = cmp[cmp.features == "Improved features"].map5.iloc[0] - cmp[cmp.features == "Old features"].map5.iloc[0]
    st.write("The click-weighted history and the filled distances raised MAP@5 by **" + str(round(gain, 4)) + "**.")

    st.subheader("All models")
    allm = metrics[metrics.features == "new"].copy()
    names = allm[["model", "map5"]]
    if base is not None:
        b = base[["baseline", "map5"]].rename(columns={"baseline": "model"})
        names = pd.concat([b, names])
    st.plotly_chart(px.bar(names, x="map5", y="model", orientation="h", color_discrete_sequence=[COLOR]), width="stretch")
    st.dataframe(metrics.astype(str).replace("nan", "-"), hide_index=True)
    st.caption("Popularity baselines come from the feature notebook. The other rows are the results reported by the machine learning notebook.")
    st.write(
        "- Training on all rows gave a small gain over the 20% sample.\n"
        "- Training for 60 instead of 30 iterations changed almost nothing, so the model had converged.\n"
        "- Random Forest was worse: Spark trees are too shallow for 100 classes."
    )


elif page == "Spark Performance":
    st.title("Spark Performance")

    st.subheader("Same job with 2, 4 and 8 cores")
    bench = read_csv("local_cores.csv")
    if bench is None:
        missing("results/benchmark_results/local_cores.csv", "Core benchmark")
    else:
        c1, c2 = st.columns(2)
        c1.plotly_chart(px.bar(bench.assign(cores=bench.cores.astype(str)), x="cores", y="seconds", text="seconds", color_discrete_sequence=[COLOR]), width="stretch")
        c2.dataframe(bench, hide_index=True)
        st.caption("A group-by count over all 37.7 million rows in Parquet, using local[2], local[4] and local[8].")

    st.subheader("Data layers on disk")
    rows = []
    for name, folder in [("Bronze Parquet", ROOT / "data/bronze/expedia/parquet/train"),
                         ("Silver train", ROOT / "data/silver/expedia/train"),
                         ("Model-ready (all bookings)", GOLD / "model_ready_v2/full")]:
        if folder.exists():
            n, files = count_rows(folder)
            rows.append({"layer": name, "rows": n, "parquet_files": files, "size_gb": round(folder_size_gb(folder), 2)})
    if rows:
        layers = pd.DataFrame(rows)
        st.dataframe(layers, hide_index=True)
        st.caption("Each Parquet file is read as at least one partition, so Spark can work on many files at the same time.")
    else:
        missing("data layers", "Parquet folders")

    st.subheader("What the notebooks demonstrate")
    st.write(
        "- **Lazy evaluation:** `map()` and `filter()` only build a plan. `count()` runs it.\n"
        "- **Partitions:** `repartition()` shuffles to a new number, `coalesce()` only merges.\n"
        "- **Broadcast joins:** the small destination and history tables are sent to every core, so the big table is not shuffled.\n"
        "- **Parquet checkpoints:** results are saved to disk so Spark does not recompute them.\n"
        "- **Spill to disk:** the training data is persisted with `MEMORY_AND_DISK`, so 18 GB of memory is enough for 2.6 million rows."
    )
    st.caption("To run on a cluster, only the master line changes, for example from local[8] to spark://host:7077.")


else:
    st.title("About")
    st.subheader("The Kaggle problem")
    st.write("Expedia asked competitors to predict which of 100 hotel clusters a user will book, scored with MAP@5.")
    st.subheader("What the winners did")
    st.write(
        "- Counted past bookings and clicks per destination, market and user.\n"
        "- Used the distance between user and hotel as a near-unique key to find repeat bookings.\n"
        "- Estimated hotel locations from the distance column.\n"
        "- Trained Factorization Machines and XGBoost to rank clusters, then blended the models."
    )
    st.subheader("What we did")
    st.write(
        "- **Reproduced:** click-weighted history (bookings count 5x), leakage-safe folds, the distance-match key.\n"
        "- **Simplified:** missing distances filled with the median per destination and user city, instead of matrix completion.\n"
        "- **Simplified:** one Logistic Regression in Spark MLlib, with top-5 taken from the probabilities, instead of XGBoost pairwise ranking.\n"
        "- **Skipped:** Factorization Machines."
    )
    st.subheader("Limitations")
    st.write(
        "- Our test set is Nov-Dec 2014 bookings, not Kaggle's hidden labels, so our score is not a leaderboard score.\n"
        "- A new search cannot be typed in, because the feature pipeline is not saved as a model.\n"
        "- Many users in the test period are new, so user history features are mostly empty.\n"
        "- The 2, 4, 8 core benchmark is one simple query on one laptop. A real cluster was not run."
    )
