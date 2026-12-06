# Databricks notebook source
# MAGIC %md
# MAGIC ##Incremental processing game_tracking → `gold_wr_nfl_games_break_attempts`
# MAGIC For this incremental processing all incoming files must be named game_tracking_*.csv. The first run starts from teh version just before this run's new data, so the historical rows already in clones are not re-processed.
# MAGIC
# MAGIC Path is Source Folder -> Volume Landing Folder -> Auto Loader -> bronze -> MERGE into silver -> Change Data Feed -> MERGE into gold

# COMMAND ----------

# MAGIC %md
# MAGIC ## Setup

# COMMAND ----------

# MAGIC %pip install polars

# COMMAND ----------

from pyspark.sql.functions import coalesce, col, current_timestamp, row_number, substring, when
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

SOURCE_PREFIX = "game_tracking_"
KEYS = ["game_id", "play_id", "nfl_id", "time"]

bronze_table = "bronze_game_tracking"
silver_table = "silver_game_tracking"
gold_table = "gold_wr_nfl_games_break_attempts"
player_play_table = "silver_player_play"  

landing_path = incremental_root + "game_tracking_daily/"
schema_path = incremental_root + "_schemas/game_tracking/"
bronze_checkpoint = incremental_root + "_checkpoints/game_tracking_bronze/"
silver_checkpoint = incremental_root + "_checkpoints/game_tracking_silver/"
gold_checkpoint = incremental_root + "_checkpoints/game_tracking_gold/"

for folder in [landing_path, schema_path, bronze_checkpoint, silver_checkpoint, gold_checkpoint]:
    dbutils.fs.mkdirs(folder)
    print(f"Folder ready: {folder}")

# COMMAND ----------

# MAGIC %md
# MAGIC Similar setup to the `11_incremental_processing_player_play` I don't wnat to touch any of the production tables, so creating clones for testing purposes. Time travel also configured.

# COMMAND ----------

for clone, original, kind in [(bronze_table, "bronze_game_tracking", "SHALLOW"),
                              (silver_table, "silver_game_tracking", "SHALLOW"),
                              (gold_table, "gold_wr_nfl_games_break_attempts", "DEEP")]:
    spark.sql(f"CREATE TABLE IF NOT EXISTS {clone} {kind} CLONE {original}")
    print(f"{kind.lower()} clone ready: {clone}")

for table_name in [bronze_table, silver_table]:
    existing = {f.name for f in spark.table(table_name).schema.fields}
    if "_ingested_at" not in existing:
        spark.sql(f"ALTER TABLE {table_name} ADD COLUMNS (_ingested_at TIMESTAMP)")
    if "_source_file" not in existing:
        spark.sql(f"ALTER TABLE {table_name} ADD COLUMNS (_source_file STRING)")

spark.sql(f"ALTER TABLE {silver_table} SET TBLPROPERTIES (delta.enableChangeDataFeed = true)")

for table_name in [bronze_table, silver_table, gold_table]:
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
# MAGIC ## Autoloader -> bronze

# COMMAND ----------

bronze_version_before = spark.sql(f"DESCRIBE HISTORY {bronze_table}").agg({"version": "max"}).first()[0]

# we can read the year and month from the game ID, ->  2025091100 -> 2025, 2026011000 -> 2025
game_year = substring(col("game_id").cast("string"), 1, 4).cast("int")
game_month = substring(col("game_id").cast("string"), 5, 2).cast("int")
season_from_game_id = when(game_month <= 2, game_year - 1).otherwise(game_year)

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
    .withColumn("season", coalesce(col("season").cast("int"), season_from_game_id))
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

# COMMAND ----------


SILVER_SELECT = "game_id, play_id, nfl_id, time, x, y, s, a, dis, o, dir, event, season"
MERGE_ON = " AND ".join(f"t.{k} <=> s.{k}" for k in KEYS)


def merge_game_tracking_to_silver(batch_df, batch_id):
    session = batch_df.sparkSession
    if batch_df.filter(col("game_id").isNull() | col("play_id").isNull() | col("time").isNull()).limit(1).count():
        raise ValueError("Incoming game_tracking rows with a missing game_id, play_id or time")

    batch_df.createOrReplaceTempView("game_tracking_bronze_batch")
    cleaned = session.sql(f"SELECT {SILVER_SELECT}, _ingested_at, _source_file FROM game_tracking_bronze_batch")
    latest = (cleaned
              .withColumn("_rn", row_number().over(Window.partitionBy(*KEYS)
                          .orderBy(col("_ingested_at").desc_nulls_last(), col("_source_file").desc_nulls_last())))
              .filter(col("_rn") == 1).drop("_rn"))
    latest.createOrReplaceTempView("game_tracking_silver_batch")

    session.sql(f"""
        MERGE INTO {silver_table} AS t
        USING game_tracking_silver_batch AS s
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
        .foreachBatch(merge_game_tracking_to_silver)
        .option("checkpointLocation", silver_checkpoint)
        .trigger(availableNow=True)
        .start()
        .awaitTermination())

silver_version_after = spark.sql(f"DESCRIBE HISTORY {silver_table}").agg({"version": "max"}).first()[0]
print(f"Silver version {silver_version_before} → {silver_version_after}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Change Data Feed -> re-measures plays -> gold
# MAGIC
# MAGIC in the changed frames, find `game_id` and `play_id` plays that changed.

# COMMAND ----------


GOLD_KEYS_ON = "t.segment_id <=> s.segment_id AND t.nfl_id <=> s.nfl_id"


def merge_game_breaks_to_gold(batch_df, batch_id):
    session = batch_df.sparkSession
    affected = (batch_df
                .filter(col("_change_type").isin("insert", "update_postimage"))
                .select(col("game_id").cast("bigint").alias("game_id"),
                        col("play_id").cast("bigint").alias("play_id"))
                .distinct())
    if affected.limit(1).count() == 0:
        print(f"Batch {batch_id}: no tracking frames changed")
        return
    affected.createOrReplaceTempView("game_affected_plays")

    cb_frames = pl.from_pandas(session.sql(f"""
        WITH affected_tracking AS (
            SELECT g.* FROM {silver_table} g
            JOIN game_affected_plays a
              ON CAST(g.game_id AS BIGINT) = a.game_id AND CAST(g.play_id AS BIGINT) = a.play_id
        ),
        wr_routes AS (
            SELECT CAST(p.game_id AS BIGINT) AS game_id, CAST(p.play_id AS BIGINT) AS play_id, p.nfl_id, p.route_ran
            FROM {player_play_table} p -- Comeback here to revert to silver_player_play after testing--
            JOIN silver_combine_results c ON p.nfl_id = c.nfl_id
            JOIN game_affected_plays a
              ON CAST(p.game_id AS BIGINT) = a.game_id AND CAST(p.play_id AS BIGINT) = a.play_id
            WHERE c.combine_position = 'WR' AND p.route_ran IS NOT NULL AND p.route_ran <> 'SCREEN'
        ),
        snap_and_throw AS (
            SELECT game_id, play_id, nfl_id,
                   MIN(CASE WHEN event = 'ball_snap'    THEN time END) AS t_snap,
                   MIN(CASE WHEN event = 'pass_forward' THEN time END) AS t_throw
            FROM affected_tracking
            GROUP BY game_id, play_id, nfl_id
        )
        SELECT 'game' AS source,
               CONCAT(CAST(g.game_id AS STRING), '-', CAST(g.play_id AS STRING)) AS segment_id,
               g.nfl_id, r.route_ran AS route, g.time, g.x, g.y, g.s, g.dir
        FROM affected_tracking g
        JOIN wr_routes r      ON CAST(g.game_id AS BIGINT) = r.game_id AND CAST(g.play_id AS BIGINT) = r.play_id
                             AND g.nfl_id = r.nfl_id
        JOIN snap_and_throw m ON g.game_id = m.game_id AND g.play_id = m.play_id AND g.nfl_id = m.nfl_id
        WHERE m.t_snap IS NOT NULL AND m.t_throw IS NOT NULL
          AND g.time BETWEEN m.t_snap AND m.t_throw
    """).toPandas())
    if cb_frames.height == 0:
        print(f"Batch {batch_id}: changed plays have no WR routes with a snap and a throw")
        return
    cb_frames = cb_frames.sort(["source", "segment_id", "nfl_id", "time"])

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
           .createOrReplaceTempView("game_breaks_batch")

    session.sql(f"""
        MERGE INTO {gold_table} AS t
        USING game_breaks_batch AS s
        ON {GOLD_KEYS_ON}
        WHEN MATCHED THEN UPDATE SET *
        WHEN NOT MATCHED THEN INSERT *
    """)
    print(f"Gold MERGE done for batch {batch_id}: {breaks.height} receiver-plays re-measured "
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
        .foreachBatch(merge_game_breaks_to_gold)
        .option("checkpointLocation", gold_checkpoint)
        .trigger(availableNow=True)
        .start()
        .awaitTermination())

gold_version_after = spark.sql(f"DESCRIBE HISTORY {gold_table}").agg({"version": "max"}).first()[0]
print(f"Gold version {gold_version_before} → {gold_version_after}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Validation

# COMMAND ----------

for table_name, keys in [(silver_table, KEYS), (gold_table, ["segment_id", "nfl_id"])]:
    dupes = spark.table(table_name).groupBy(*keys).count().filter(col("count") > 1).count()
    print(f"{table_name}: {dupes} duplicate {'/'.join(keys)} keys")

# Season was filled for every new frame
print("New frames without a season:",
      spark.table(silver_table).filter(col("_ingested_at").isNotNull() & col("season").isNull()).count())

display(spark.table(silver_table).filter(col("_ingested_at").isNotNull())
        .groupBy("_source_file").count().orderBy("_source_file"))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Time Travel

# COMMAND ----------

for table_name in [bronze_table, silver_table, gold_table]:
    print(f"\nDelta history for {table_name}")
    display(spark.sql(f"DESCRIBE HISTORY {table_name}")
            .select("version", "timestamp", "operation").orderBy(col("version").desc()))

before = spark.sql(f"SELECT COUNT(*) FROM {gold_table} VERSION AS OF {gold_version_before}").first()[0]
now = spark.table(gold_table).count()
print(f"{gold_table}: {before:,d} receiver-plays at version {gold_version_before} → {now:,d} now")

# COMMAND ----------

# IF I MESSS UP RUNNNNN THISSSSS `RESTORE TABLE gold_wr_combine_break_attempts_1 TO VERSION AS OF GOLD_VERSION_BEFORE`