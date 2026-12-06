# Databricks notebook source
# MAGIC %md
# MAGIC #  Incremental processing `combine_tracking` → `gold_wr_combine_break_attempts` + `gold_wr_break_profile`
# MAGIC
# MAGIC  For this incremental processing all incoming files must be named `combine_tracking_*.csv`. The first run starts from teh version just before this run's new data, so the historical rows already in clones are not re-processed.
# MAGIC
# MAGIC  Path is **Source Folder -> Volume Landing Folder -> Auto Loader -> bronze -> MERGE into silver -> Change Data Feed -> MERGE into gold**

# COMMAND ----------

# MAGIC %md
# MAGIC ## Setup

# COMMAND ----------

# MAGIC %pip install polars

# COMMAND ----------

from pyspark.sql.functions import col, current_timestamp, row_number
from pyspark.sql.window import Window
from pyspark.sql.types import StructType
import os
import numpy as np
import polars as pl


spark.sql("USE CATALOG final_project_group_8")
spark.sql("USE SCHEMA nfl_big_data_bowl_2027")

source_path = (
    "/Workspace/Users/62342a02-f53a-469b-a633-d0b6894d2f2b/"
    ".bundle/nfl_big_data_bowl_2027/dev/files/source/"
)
incremental_root = "/Volumes/final_project_group_8/nfl_big_data_bowl_2027/incremental_files/"

SOURCE_PREFIX = "combine_tracking_"
KEYS = ["event_id", "nfl_id", "time"]

bronze_table = "bronze_combine_tracking"
silver_table = "silver_combine_tracking"
gold_table = "gold_wr_combine_break_attempts"
profile_table = "gold_wr_combine_break__profile"

landing_path = incremental_root + "combine_tracking_daily/"
schema_path = incremental_root + "_schemas/combine_tracking/"
bronze_checkpoint = incremental_root + "_checkpoints/combine_tracking_bronze/"
silver_checkpoint = incremental_root + "_checkpoints/combine_tracking_silver/"
gold_checkpoint = incremental_root + "_checkpoints/combine_tracking_gold/"

for folder in [landing_path, schema_path, bronze_checkpoint, silver_checkpoint, gold_checkpoint]:
    dbutils.fs.mkdirs(folder)
    print(f"Folder ready: {folder}")

# COMMAND ----------

# MAGIC %md
# MAGIC Similar setup to the `11_incremental_processing_player_play` I don't wnat to touch any of the production tables, so creating clones for testing purposes. Time travel also configured.

# COMMAND ----------

for clone, original in [(bronze_table, "bronze_combine_tracking"),
                        (silver_table, "silver_combine_tracking"),
                        (gold_table, "gold_wr_combine_break_attempts"),
                        (profile_table, "gold_wr_combine_break__profile")]:
    spark.sql(f"CREATE TABLE IF NOT EXISTS {clone} DEEP CLONE {original}")
    print(f"Clone ready: {clone}")

for table_name in [bronze_table, silver_table]:
    existing = {f.name for f in spark.table(table_name).schema.fields}
    if "_ingested_at" not in existing:
        spark.sql(f"ALTER TABLE {table_name} ADD COLUMNS (_ingested_at TIMESTAMP)")
    if "_source_file" not in existing:
        spark.sql(f"ALTER TABLE {table_name} ADD COLUMNS (_source_file STRING)")

spark.sql(f"ALTER TABLE {silver_table} SET TBLPROPERTIES (delta.enableChangeDataFeed = true)")

for table_name in [bronze_table, silver_table, gold_table, profile_table]:
    spark.sql(f"""
        ALTER TABLE {table_name} SET TBLPROPERTIES (
            'delta.logRetentionDuration' = 'interval 30 days',
            'delta.deletedFileRetentionDuration' = 'interval 30 days'
        )
    """)
print("Metadata columns, Change Data Feed and time-travel retention set.")

# COMMAND ----------

# MAGIC %md
# MAGIC Stage the new files from the source folder into the Volume.

# COMMAND ----------

if not os.path.isdir(source_path):
    raise FileNotFoundError(f"Source directory does not exist: {source_path}")

source_files = sorted(f for f in os.listdir(source_path)
                      if f.startswith(SOURCE_PREFIX) and f.endswith(".csv"))
already_staged = {f.name for f in dbutils.fs.ls(landing_path)}

for file_name in source_files:
    if file_name in already_staged:
        print(f"Already staged: {file_name}")
    else:
        dbutils.fs.cp("file:" + os.path.join(source_path, file_name), landing_path + file_name)
        print(f"Staged: {file_name}")

print(f"{len(source_files)} {SOURCE_PREFIX}*.csv file(s) in the source folder")

# COMMAND ----------

# MAGIC %md
# MAGIC The 9 Combine route drills and metrics for the break detection that was used in building the gold table on this subject `03_gold_data_consumption`

# COMMAND ----------

ROUTES = ["CURL_ROUTE_RIGHT", "COMEBACK_ROUTE_RIGHT", "SPEED_OUT_ROUTE_LEFT", "SPEED_OUT_LEFT",
          "DAGGER_ROUTE_LEFT", "POST_CORNER_ROUTE_LEFT", "POST_CORNER_ROUTE_RIGHT",
          "SLOT_STRIKE_ROUTE_LEFT", "SLOT_SAIL_ROUTE_RIGHT"]
METRICS = ["entry_speed", "speed_retained", "peak_decel", "decel_time", "peak_reaccel", "speed_regained_1s",
           "peak_lateral_accel", "path_efficiency", "stop_distance"]

# COMMAND ----------

# MAGIC %md
# MAGIC ## Auto Loader -> bronze setup
# MAGIC

# COMMAND ----------

bronze_version_before = spark.sql(f"DESCRIBE HISTORY {bronze_table}").agg({"version": "max"}).first()[0]

metadata_columns = {"_ingested_at", "_source_file"}
source_schema = StructType([f for f in spark.table(bronze_table).schema.fields if f.name not in metadata_columns])

bronze_stream = (
    spark.readStream
    .format("cloudFiles")
    .option("cloudFiles.format", "csv")
    .option("cloudFiles.schemaLocation", schema_path)
    .option("header", "true")
    .option("pathGlobFilter", f"{SOURCE_PREFIX}*.csv")
    .schema(source_schema)
    .load(landing_path)
    .withColumn("_ingested_at", current_timestamp())
    .withColumn("_source_file", col("_metadata.file_path"))
)

(bronze_stream.writeStream
    .format("delta")
    .option("checkpointLocation", bronze_checkpoint)
    .outputMode("append")
    .trigger(availableNow=True)
    .toTable(bronze_table)
    .awaitTermination())

bronze_version_after = spark.sql(f"DESCRIBE HISTORY {bronze_table}").agg({"version": "max"}).first()[0]
print(f"Bronze version {bronze_version_before} → {bronze_version_after}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## MERGE new bronze into silver 
# MAGIC
# MAGIC each entry will have teh `02_silver_data_transformations` applied to it.

# COMMAND ----------

SILVER_SELECT = """
    draft_year, TRIM(event_id) AS event_id, nfl_id, TRIM(entity_type) AS entity_type, time,
    TRIM(drill_type) AS drill_type, TRIM(drill_name) AS drill_name, attempt, x, y, s, a, dis, dir
"""
MERGE_ON = " AND ".join(f"t.{k} <=> s.{k}" for k in KEYS)



def merge_combine_tracking_to_silver(batch_df, batch_id):
    session = batch_df.sparkSession
    if batch_df.filter(col("event_id").isNull() | col("time").isNull()).limit(1).count():
        raise ValueError("Incoming combine_tracking rows with a missing event_id or time")

    batch_df.createOrReplaceTempView("combine_tracking_bronze_batch")
    cleaned = session.sql(f"SELECT {SILVER_SELECT}, _ingested_at, _source_file FROM combine_tracking_bronze_batch")
    latest = (cleaned
              .withColumn("_rn", row_number().over(Window.partitionBy(*KEYS)
                          .orderBy(col("_ingested_at").desc_nulls_last(), col("_source_file").desc_nulls_last())))
              .filter(col("_rn") == 1).drop("_rn"))
    latest.createOrReplaceTempView("combine_tracking_silver_batch")

    session.sql(f"""
        MERGE INTO {silver_table} AS t
        USING combine_tracking_silver_batch AS s
        ON {MERGE_ON}
        WHEN MATCHED AND (t._ingested_at IS NULL OR s._ingested_at >= t._ingested_at) THEN UPDATE SET *
        WHEN NOT MATCHED THEN INSERT *
    """)
    print(f"Silver MERGE done for batch {batch_id}: {latest.count():,d} frames")


silver_version_before = spark.sql(f"DESCRIBE HISTORY {silver_table}").agg({"version": "max"}).first()[0]
silver_first_run = len([f for f in dbutils.fs.ls(silver_checkpoint) if f.name.startswith("offsets")]) == 0

if silver_first_run and bronze_version_after == bronze_version_before:
    print("No new bronze data and no silver checkpoint yet: nothing to process.")
else:
    reader = spark.readStream
    if silver_first_run:
        reader = reader.option("startingVersion", bronze_version_before + 1)   # skip the cloned history
    (reader.table(bronze_table).writeStream
        .foreachBatch(merge_combine_tracking_to_silver)
        .option("checkpointLocation", silver_checkpoint)
        .trigger(availableNow=True)
        .start()
        .awaitTermination())

silver_version_after = spark.sql(f"DESCRIBE HISTORY {silver_table}").agg({"version": "max"}).first()[0]
print(f"Silver version {silver_version_before} → {silver_version_after}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Change Data Feed -> re-measure drill attempts first! -> MERGE into gold
# MAGIC
# MAGIC Taking the same break attempts logic from `03_gold_data_consumption` for calculating the decel, acceleration and other attributes we capture in the WR drills.

# COMMAND ----------

route_list = ", ".join(f"'{r}'" for r in ROUTES)
GOLD_KEYS_ON = "t.segment_id <=> s.segment_id AND t.nfl_id <=> s.nfl_id"


def merge_combine_breaks_to_gold(batch_df, batch_id):
    session = batch_df.sparkSession
    affected = (batch_df
                .filter(col("_change_type").isin("insert", "update_postimage"))
                .filter((col("entity_type") == "PLAYER") & (col("drill_type") == "SKILL_DRILLS_WR")
                        & col("drill_name").isin(ROUTES))
                .select("event_id", "nfl_id").distinct())
    if affected.limit(1).count() == 0:
        print(f"Batch {batch_id}: no WR route-drill frames changed")
        return
    affected.createOrReplaceTempView("combine_affected_attempts")

    cb_frames = pl.from_pandas(session.sql(f"""
        SELECT 'combine' AS source, t.event_id AS segment_id, t.nfl_id, t.drill_name AS route,
               t.time, t.x, t.y, t.s, t.dir
        FROM {silver_table} t
        JOIN combine_affected_attempts a ON t.event_id = a.event_id AND t.nfl_id <=> a.nfl_id
        WHERE t.entity_type = 'PLAYER' AND t.drill_type = 'SKILL_DRILLS_WR' AND t.drill_name IN ({route_list})
    """).toPandas()).sort(["source", "segment_id", "nfl_id", "time"])

    # break detection
    rows = []
    for (source, segment_id, nfl_id), g in cb_frames.partition_by(
            ["source", "segment_id", "nfl_id"], as_dict=True, maintain_order=True).items():
        speed = g.with_columns(pl.col("s").rolling_mean(window_size=3, center=True, min_samples=1))["s"].to_numpy()
        direction = g["dir"].cast(pl.Float64).to_numpy()
        xs, ys = g["x"].cast(pl.Float64).to_numpy(), g["y"].cast(pl.Float64).to_numpy()
        accel = np.gradient(speed, 0.1) if len(speed) > 1 else np.zeros(len(speed))
        n = len(speed)
        row = {"source": source, "segment_id": segment_id, "nfl_id": int(nfl_id), "route": g["route"][0],
               "has_break": 0}
        best_drop, start, bottom = 0.0, -1, -1
        for i in range(n):
            if speed[i] < 4.0:
                continue
            j = i + int(np.argmin(speed[i:min(n, i + 25)]))
            if speed[i] - speed[j] > best_drop:
                best_drop, start, bottom = speed[i] - speed[j], i, j
        if start >= 0:
            while start > 0 and speed[start - 1] >= speed[start]:
                start -= 1
            best_drop = speed[start] - speed[bottom]
        if best_drop >= 1.0 and bottom > start:
            after = min(n - 1, bottom + 10)
            pre = np.radians(direction[max(0, start - 3):start + 1])
            post = np.radians(direction[min(n - 1, bottom + 3):min(n, bottom + 6)])
            heading_pre = np.degrees(np.angle(np.exp(1j * pre).mean()))
            heading_post = np.degrees(np.angle(np.exp(1j * post).mean())) if len(post) else np.nan
            turn = abs((heading_post - heading_pre + 180) % 360 - 180)
            lo, hi = max(1, start - 5), min(n - 1, bottom + 10)
            heading_change = np.radians(np.abs((np.diff(direction) + 180) % 360 - 180))
            lateral = (speed[1:] * heading_change / 0.1)[lo - 1:hi]
            lateral = lateral[speed[lo:hi + 1][:len(lateral)] > 1.5]
            path_len = np.hypot(np.diff(xs[lo:hi + 1]), np.diff(ys[lo:hi + 1])).sum()
            straight = np.hypot(xs[hi] - xs[lo], ys[hi] - ys[lo])
            row.update(has_break=1, entry_speed=speed[start], min_speed=speed[bottom],
                       speed_retained=speed[bottom] / speed[start],
                       peak_decel=-accel[start:bottom + 1].min(), decel_time=(bottom - start) * 0.1,
                       peak_reaccel=accel[bottom:after + 1].max() if after > bottom else np.nan,
                       speed_regained_1s=speed[after] - speed[bottom], turn_angle=turn,
                       peak_lateral_accel=np.nanpercentile(lateral, 90) if len(lateral) else np.nan,
                       path_efficiency=straight / path_len if path_len > 0 else np.nan,
                       stop_distance=np.hypot(xs[bottom] - xs[start], ys[bottom] - ys[start]))
        rows.append(row)
    breaks = pl.DataFrame(rows, infer_schema_length=None)

    # any attempts that don't have a break dont get counted
    gold_schema = session.table(gold_table).schema
    breaks = breaks.with_columns([pl.lit(None, dtype=pl.Float64).alias(f.name)
                                  for f in gold_schema.fields if f.name not in breaks.columns])
    session.createDataFrame(breaks.select([f.name for f in gold_schema.fields]).to_pandas(), schema=gold_schema) \
           .createOrReplaceTempView("combine_breaks_batch")

    session.sql(f"""
        MERGE INTO {gold_table} AS t
        USING combine_breaks_batch AS s
        ON {GOLD_KEYS_ON}
        WHEN MATCHED THEN UPDATE SET *
        WHEN NOT MATCHED THEN INSERT *
    """)
    print(f"Gold MERGE done for batch {batch_id}: {breaks.height} attempts re-measured "
          f"({int(breaks['has_break'].sum())} with a break)")


gold_version_before = spark.sql(f"DESCRIBE HISTORY {gold_table}").agg({"version": "max"}).first()[0]
gold_first_run = len([f for f in dbutils.fs.ls(gold_checkpoint) if f.name.startswith("offsets")]) == 0

if gold_first_run and silver_version_after == silver_version_before:
    print("No silver changes and no gold checkpoint yet: nothing to process.")
else:
    reader = spark.readStream.option("readChangeFeed", "true")
    if gold_first_run:
        reader = reader.option("startingVersion", silver_version_before + 1)
    (reader.table(silver_table).writeStream
        .foreachBatch(merge_combine_breaks_to_gold)
        .option("checkpointLocation", gold_checkpoint)
        .trigger(availableNow=True)
        .start()
        .awaitTermination())

gold_version_after = spark.sql(f"DESCRIBE HISTORY {gold_table}").agg({"version": "max"}).first()[0]
print(f"Gold version {gold_version_before} → {gold_version_after}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Rebuild the WR break profile
# MAGIC
# MAGIC Same thing in our gold notebook, we have to create the average for each receiver's attempts per route family and the z-sore within it and then the acergage across all of them. Only runs when attempts changed is changed for the record.

# COMMAND ----------

if gold_version_after == gold_version_before:
    print("Break attempts unchanged: profile left as is.")
else:
    combine_breaks = pl.from_pandas(spark.table(gold_table).toPandas())
    cb = (combine_breaks
          .filter(pl.col("has_break") == 1)
          .with_columns(pl.col(METRICS).fill_nan(None))
          .with_columns(pl.col("route").replace({"SPEED_OUT_LEFT": "SPEED_OUT",
                                                 "SPEED_OUT_ROUTE_LEFT": "SPEED_OUT"}).alias("route_family")))
    per_drill = cb.group_by(["nfl_id", "route_family"]).agg(pl.col(METRICS).mean())
    per_drill = per_drill.with_columns(
        ((pl.col(METRICS) - pl.col(METRICS).mean().over("route_family"))
         / pl.col(METRICS).std().over("route_family")).fill_nan(None))
    profile = (per_drill.group_by("nfl_id")
               .agg(pl.col(METRICS).mean().name.prefix("brk_"), pl.len().cast(pl.Int64).alias("brk_routes"))
               .with_columns(((pl.col("brk_speed_retained") + pl.col("brk_path_efficiency")
                               - pl.col("brk_peak_decel")) / 3).alias("break_flow")))

    (spark.createDataFrame(profile.to_pandas()).write.mode("overwrite").option("overwriteSchema", "true")
          .saveAsTable(profile_table))
    print(f"{profile_table}: {profile.height} receivers")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Validation

# COMMAND ----------

for table_name, keys in [(silver_table, KEYS), (gold_table, ["segment_id", "nfl_id"]), (profile_table, ["nfl_id"])]:
    dupes = spark.table(table_name).groupBy(*keys).count().filter(col("count") > 1).count()
    print(f"{table_name}: {dupes} duplicate {'/'.join(keys)} keys")

# Every WR route-drill attempt in silver has a row in gold
missing = spark.sql(f"""
    SELECT DISTINCT event_id AS segment_id, nfl_id FROM {silver_table}
    WHERE entity_type = 'PLAYER' AND drill_type = 'SKILL_DRILLS_WR' AND drill_name IN ({route_list})
""").join(spark.table(gold_table).select("segment_id", "nfl_id"), on=["segment_id", "nfl_id"], how="left_anti")
print(f"WR route-drill attempts missing from gold: {missing.count()}")

display(spark.table(silver_table).filter(col("_ingested_at").isNotNull())
        .groupBy("_source_file").count().orderBy("_source_file"))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Impelement Time travel

# COMMAND ----------

for table_name in [bronze_table, silver_table, gold_table, profile_table]:
    print(f"\nDelta history for {table_name}")
    display(spark.sql(f"DESCRIBE HISTORY {table_name}")
            .select("version", "timestamp", "operation").orderBy(col("version").desc()))

before = spark.sql(f"SELECT COUNT(*) FROM {gold_table} VERSION AS OF {gold_version_before}").first()[0]
now = spark.table(gold_table).count()
print(f"{gold_table}: {before:,d} attempts at version {gold_version_before} → {now:,d} now")


# COMMAND ----------

# IF I MESSS UP RUNNNNN THISSSSS `RESTORE TABLE gold_wr_combine_break_attempts_1 TO VERSION AS OF GOLD_VERSION_BEFORE`