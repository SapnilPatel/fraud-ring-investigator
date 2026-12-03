"""Step 1 - PySpark: raw transactions -> per-account features (Parquet).

Run:  python -m src.features

Reads the raw IBM AML CSV (about 5 million rows) and writes, under data/processed/:
  transactions.parquet            every transfer, with a txn_id, a USD amount and a time window
  account_features_<window>       one row per account, behaviour features only (no labels)
  account_labels_<window>         account -> is_laundering (kept apart so Step 2 cannot read it)
  edges_<window>                  one row per sender -> receiver pair that transacted in the window

The two time windows are "train" (before SPLIT_DATE) and "test" (on or after it). Features are
computed separately inside each window, so nothing from the test days leaks into training.
"""
import json
import os
import time
from pathlib import Path

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

RAW_CSV = Path("data/raw/HI-Small_Trans.csv")
OUT_DIR = Path("data/processed")
RESULTS_DIR = Path("results")
SPLIT_DATE = "2022-09-07"  # train = Sep 1-6, test = Sep 7 onward

COLUMNS = [
    "ts", "from_bank", "from_account", "to_bank", "to_account", "amount_received",
    "receiving_currency", "amount_paid", "payment_currency", "payment_format", "is_laundering",
]
FORMATS = ["ACH", "Cheque", "Credit Card", "Wire", "Cash", "Bitcoin", "Reinvestment"]

# The numeric columns the models use (everything in the features table except the account id).
FEATURE_COLUMNS = [
    "n_txn", "n_out", "n_in", "n_self", "total_out_usd", "total_in_usd", "mean_amount_usd",
    "max_amount_usd", "out_share", "fan_out", "fan_in", "peak_txn_per_hour", "round_amount_share",
    "n_currencies", "n_formats", "active_hours",
] + ["share_" + f.lower().replace(" ", "_") for f in FORMATS]


def get_spark(app_name: str = "fraud-ring-features") -> SparkSession:
    """Local Spark session using every core on this machine."""
    spark_home = os.environ.get("SPARK_HOME")
    if spark_home and not Path(spark_home).exists():
        del os.environ["SPARK_HOME"]  # a stale SPARK_HOME breaks the pip-installed PySpark
    spark = (
        SparkSession.builder.master("local[*]")
        .appName(app_name)
        .config("spark.driver.memory", "6g")
        .config("spark.driver.extraJavaOptions", "-XX:ReservedCodeCacheSize=512m")
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.sql.shuffle.partitions", "32")
        .config("spark.ui.showConsoleProgress", "false")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")
    return spark


def load_transactions(spark: SparkSession, path: str) -> DataFrame:
    """Read the raw CSV, give the columns clean names and types, and add a txn_id."""
    raw = spark.read.csv(str(path), header=True).toDF(*COLUMNS)  # the raw header repeats "Account"
    return (
        raw.withColumn("ts", F.to_timestamp("ts", "yyyy/MM/dd HH:mm"))
        .withColumn("amount_paid", F.col("amount_paid").cast("double"))
        .withColumn("amount_received", F.col("amount_received").cast("double"))
        .withColumn("is_laundering", F.col("is_laundering").cast("int"))
        .withColumn("txn_id", F.monotonically_increasing_id())
    )


def add_usd_amount(txns: DataFrame) -> DataFrame:
    """Add amount_usd so that amounts in 15 currencies can be compared.

    Exchange rates are not in the dataset, so they are derived from it: for transfers paid in
    US Dollars and received in another currency, the median received/paid ratio is that
    currency's rate per dollar.
    """
    rates = (
        txns.filter((F.col("payment_currency") == "US Dollar") & (F.col("receiving_currency") != "US Dollar"))
        .groupBy(F.col("receiving_currency").alias("payment_currency"))
        .agg(F.expr("percentile_approx(amount_received / amount_paid, 0.5)").alias("per_usd"))
    )
    return (
        txns.join(F.broadcast(rates), "payment_currency", "left")
        .withColumn("amount_usd", F.col("amount_paid") / F.coalesce("per_usd", F.lit(1.0)))
        .drop("per_usd")
    )


def account_legs(txns: DataFrame) -> DataFrame:
    """One row per (account, transfer): each transfer is 'out' for the sender and 'in' for the
    receiver. A transfer from an account to itself is a single 'self' row."""
    is_self = F.col("from_account") == F.col("to_account")
    shared = ["txn_id", "ts", "amount_usd", "amount_paid", "payment_currency", "payment_format", "is_laundering"]
    sender = txns.select(
        F.col("from_account").alias("account"),
        F.col("to_account").alias("counterparty"),
        F.when(is_self, "self").otherwise("out").alias("direction"),
        *shared,
    )
    receiver = txns.filter(~is_self).select(
        F.col("to_account").alias("account"),
        F.col("from_account").alias("counterparty"),
        F.lit("in").alias("direction"),
        *shared,
    )
    return sender.unionByName(receiver)


def build_account_features(txns: DataFrame) -> DataFrame:
    """Per-account behaviour features. Uses no labels."""
    legs = account_legs(txns)
    out, inn = F.col("direction") == "out", F.col("direction") == "in"

    def count_if(cond):
        return F.sum(F.when(cond, 1).otherwise(0))

    format_shares = [
        F.avg(F.when(F.col("payment_format") == f, 1.0).otherwise(0.0)).alias("share_" + f.lower().replace(" ", "_"))
        for f in FORMATS
    ]
    per_account = legs.groupBy("account").agg(
        F.count("*").alias("n_txn"),
        count_if(out).alias("n_out"),
        count_if(inn).alias("n_in"),
        count_if(F.col("direction") == "self").alias("n_self"),
        F.sum(F.when(out, F.col("amount_usd")).otherwise(0.0)).alias("total_out_usd"),
        F.sum(F.when(inn, F.col("amount_usd")).otherwise(0.0)).alias("total_in_usd"),
        F.avg("amount_usd").alias("mean_amount_usd"),
        F.max("amount_usd").alias("max_amount_usd"),
        # fan-out = how many different accounts it sends to; fan-in = how many it receives from
        F.countDistinct(F.when(out, F.col("counterparty"))).alias("fan_out"),
        F.countDistinct(F.when(inn, F.col("counterparty"))).alias("fan_in"),
        # round amounts (multiples of 100) are a classic structuring signal
        F.avg(F.when((F.col("amount_paid") >= 100) & (F.col("amount_paid") % 100 == 0), 1.0).otherwise(0.0)).alias(
            "round_amount_share"
        ),
        F.countDistinct("payment_currency").alias("n_currencies"),
        F.countDistinct("payment_format").alias("n_formats"),
        ((F.max("ts").cast("long") - F.min("ts").cast("long")) / 3600.0).alias("active_hours"),
        *format_shares,
    )
    # burstiness: the most transfers the account made in any single clock hour
    peak = (
        legs.groupBy("account", F.date_trunc("hour", "ts").alias("hour"))
        .count()
        .groupBy("account")
        .agg(F.max("count").alias("peak_txn_per_hour"))
    )
    return (
        per_account.join(peak, "account")
        # share of the account's transfers that are outgoing (0.5 when it only has self-transfers)
        .withColumn(
            "out_share",
            F.when(F.col("n_out") + F.col("n_in") > 0, F.col("n_out") / (F.col("n_out") + F.col("n_in"))).otherwise(0.5),
        )
        .select("account", *FEATURE_COLUMNS)
    )


def build_account_labels(txns: DataFrame) -> DataFrame:
    """An account is labeled laundering if it sent or received any laundering transfer."""
    return account_legs(txns).groupBy("account").agg(F.max("is_laundering").alias("is_laundering"))


def build_edges(txns: DataFrame, window: str) -> DataFrame:
    """One row per sender -> receiver pair that transacted in `window` (self-transfers dropped).

    n_txn_history counts the pair's transfers over the whole dataset; it tells Step 2 whether
    the two accounts have an ongoing relationship or this was a one-off. txn_id, currency and
    payment_format describe the pair's first transfer in the window (for a one-off pair that
    is its only transfer). Uses no labels.
    """
    in_window = F.col("window") == window
    first_in_window = F.when(in_window, F.col("ts"))
    return (
        txns.filter(F.col("from_account") != F.col("to_account"))
        .groupBy(F.col("from_account").alias("src"), F.col("to_account").alias("dst"))
        .agg(
            F.count("*").alias("n_txn_history"),
            F.sum(F.when(in_window, 1).otherwise(0)).alias("n_txn"),
            F.sum(F.when(in_window, F.col("amount_usd")).otherwise(0.0)).alias("total_usd"),
            F.min(first_in_window).alias("first_ts"),
            F.max(first_in_window).alias("last_ts"),
            F.min_by("txn_id", first_in_window).alias("txn_id"),
            F.min_by("payment_currency", first_in_window).alias("currency"),
            F.min_by("payment_format", first_in_window).alias("payment_format"),
        )
        .filter(F.col("n_txn") > 0)
    )


def main() -> None:
    start = time.time()
    spark = get_spark()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(exist_ok=True)

    txns = add_usd_amount(load_transactions(spark, RAW_CSV)).withColumn(
        "window", F.when(F.col("ts") < F.lit(SPLIT_DATE).cast("timestamp"), "train").otherwise("test")
    )
    # Write once and read back, so txn_id is fixed for every later step.
    txns.write.mode("overwrite").parquet(str(OUT_DIR / "transactions.parquet"))
    txns = spark.read.parquet(str(OUT_DIR / "transactions.parquet"))

    stats = {"rows_processed": txns.count(), "split_date": SPLIT_DATE}
    for window in ("train", "test"):
        part = txns.filter(F.col("window") == window)
        build_account_features(part).write.mode("overwrite").parquet(str(OUT_DIR / f"account_features_{window}.parquet"))
        build_account_labels(part).write.mode("overwrite").parquet(str(OUT_DIR / f"account_labels_{window}.parquet"))
        stats[f"rows_{window}"] = part.count()
        build_edges(txns, window).write.mode("overwrite").parquet(str(OUT_DIR / f"edges_{window}.parquet"))
        stats[f"accounts_{window}"] = spark.read.parquet(str(OUT_DIR / f"account_features_{window}.parquet")).count()

    stats["distinct_accounts"] = txns.select("from_account").union(txns.select("to_account")).distinct().count()
    stats["runtime_seconds"] = round(time.time() - start, 1)
    stats["spark_version"] = spark.version
    stats["cores"] = spark.sparkContext.defaultParallelism
    (RESULTS_DIR / "spark_run.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))
    spark.stop()


if __name__ == "__main__":
    main()
