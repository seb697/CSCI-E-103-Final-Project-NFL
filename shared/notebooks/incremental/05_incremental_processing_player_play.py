# Databricks notebook source
# MAGIC %md
# MAGIC #  Incremental processing `player_play` → `gold_wr_routes`
# MAGIC
# MAGIC  For this incremental processing all incoming files must be named `player_play_*.csv`. The first run starts from teh version just before this run's new data, so the historical rows already in clones are not re-processed.
# MAGIC
# MAGIC  Path is **Source Folder -> Volume Landing Folder -> Auto Loader -> bronze -> MERGE into silver -> Change Data Feed -> MERGE into gold**

# COMMAND ----------

# MAGIC %md
# MAGIC ## Setup

# COMMAND ----------

# DBTITLE 1,Setup
from pyspark.sql.functions import col, current_timestamp, row_number
from pyspark.sql.window import Window
from pyspark.sql.types import StructType
import os

spark.sql("USE CATALOG final_project_group_8")
spark.sql("USE SCHEMA nfl_big_data_bowl_2027")

source_path = (
    "/Workspace/Users/62342a02-f53a-469b-a633-d0b6894d2f2b/"
    ".bundle/nfl_big_data_bowl_2027/dev/files/source/"
)
incremental_root = "/Volumes/final_project_group_8/nfl_big_data_bowl_2027/incremental_files/"

SOURCE_PREFIX = "player_play_"
KEYS = ["game_id", "play_id", "nfl_id"]

bronze_table = "bronze_player_play"
silver_table = "silver_player_play"
gold_table = "gold_wr_routes"

landing_path = incremental_root + "player_play_daily/"
schema_path = incremental_root + "_schemas/player_play/"
bronze_checkpoint = incremental_root + "_checkpoints/player_play_bronze/"
silver_checkpoint = incremental_root + "_checkpoints/player_play_silver/"
gold_checkpoint = incremental_root + "_checkpoints/player_play_gold/"

for folder in [landing_path, schema_path, bronze_checkpoint, silver_checkpoint, gold_checkpoint]:
    dbutils.fs.mkdirs(folder)
    print(f"Folder ready: {folder}")

# COMMAND ----------

# MAGIC %md
# MAGIC Don't want to touch production table going to create a deep clone for testing purposes.
# MAGIC
# MAGIC Bronze, Silver and Gold wil keep 30 days of history for **time travel**

# COMMAND ----------

for clone, original in [(bronze_table, "bronze_player_play"),
                        (silver_table, "silver_player_play"),
                        (gold_table, "gold_wr_routes")]:
    spark.sql(f"CREATE TABLE IF NOT EXISTS {clone} DEEP CLONE {original}")
    print(f"Clone ready: {clone}")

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
    raise FileNotFoundError(f"missing source directory does not exist: {source_path}")

source_files = sorted(f for f in os.listdir(source_path)
                      if f.startswith(SOURCE_PREFIX) and f.endswith(".csv"))
already_staged = {f.name for f in dbutils.fs.ls(landing_path)}

for file_name in source_files:
    if file_name in already_staged:
        print(f"fiel already staged: {file_name}")
    else:
        dbutils.fs.cp("file:" + os.path.join(source_path, file_name), landing_path + file_name)
        print(f"Staged: {file_name}")

print(f"{len(source_files)} {SOURCE_PREFIX}*.csv file in the source folder")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Auto Loader -> bronze setup
# MAGIC
# MAGIC Adopting same technique as Sree for handling commas in `player_description`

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
    .option("quote", '"')
    .option("escape", '"')
    .option("multiLine", "true")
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
    game_id, play_id, TRIM(team_abbr) AS team_abbr, nfl_id, TRIM(lined_up_position) AS lined_up_position,
    play_description, quarter, down, yards_to_go, TRIM(possession_team) AS possession_team,
    TRIM(yardline_side) AS yardline_side, yardline_number, game_clock, pre_snap_home_score, pre_snap_visitor_score,
    TRIM(play_direction) AS play_direction,
    TRY_CAST(pre_snap_home_team_win_probability AS DOUBLE) AS pre_snap_home_team_win_probability,
    TRY_CAST(pre_snap_visitor_team_win_probability AS DOUBLE) AS pre_snap_visitor_team_win_probability,
    TRY_CAST(home_team_win_probability_added AS DOUBLE) AS home_team_win_probability_added,
    TRY_CAST(visitor_team_win_probility_added AS DOUBLE) AS visitor_team_win_probility_added,
    expected_points_added, expected_points, TRIM(offense_formation) AS offense_formation,
    TRIM(receiver_alignment) AS receiver_alignment, TRIM(pass_result) AS pass_result, pass_length,
    play_nullified_by_penalty, TRY_CAST(penalty_yards AS INT) AS penalty_yards, pre_penalty_yards_gained,
    yards_gained, team_coverage_man_zone, team_coverage_type, in_motion_at_ball_snap, target,
    TRY_CAST(rec_yards AS INT) AS rec_yards, TRY_CAST(rush_yards AS INT) AS rush_yards,
    TRY_CAST(yards_after_catch AS INT) AS yards_after_catch, fumble, fumble_lost, route_ran,
    TRY_CAST(separation_at_pass_forward AS DOUBLE) AS separation_at_pass_forward,
    TRY_CAST(cushion AS DOUBLE) AS cushion,
    TRY_CAST(expected_yards_after_catch AS DOUBLE) AS expected_yards_after_catch,
    TRY_CAST(dropback_duration AS DOUBLE) AS dropback_duration, extended_sack_allowed,
    TRY_CAST(pass_rushers_encountered AS INT) AS pass_rushers_encountered,
    TRY_CAST(peak_pressure_probability_allowed AS DOUBLE) AS peak_pressure_probability_allowed,
    pressure_allowed, sack_allowed, TRY_CAST(time_to_pressure_allowed AS DOUBLE) AS time_to_pressure_allowed,
    quick_pressure, unblocked_pressure, blitzing, player_get_off, sack, tackle, assist, caused_forced_fumble,
    recovered_fumble, tackle_for_loss, TRY_CAST(time_to_pressure AS DOUBLE) AS time_to_pressure,
    TRY_CAST(time_to_qb_hurry AS DOUBLE) AS time_to_qb_hurry, coverage_assignment, coverage_assignment_at_snap
"""
MERGE_ON = " AND ".join(f"t.{k} <=> s.{k}" for k in KEYS)


def merge_player_play_to_silver(batch_df, batch_id):
    session = batch_df.sparkSession
    if batch_df.filter(col("game_id").isNull() | col("play_id").isNull() | col("nfl_id").isNull()).limit(1).count():
        raise ValueError("Incoming player_play rows with a missing game_id, play_id or nfl_id")

    batch_df.createOrReplaceTempView("player_play_bronze_batch")
    cleaned = session.sql(f"SELECT {SILVER_SELECT}, _ingested_at, _source_file FROM player_play_bronze_batch")
    latest = (cleaned
              .withColumn("_rn", row_number().over(Window.partitionBy(*KEYS)
                          .orderBy(col("_ingested_at").desc_nulls_last(), col("_source_file").desc_nulls_last())))
              .filter(col("_rn") == 1).drop("_rn"))
    latest.createOrReplaceTempView("player_play_silver_batch")

    session.sql(f"""
        MERGE INTO {silver_table} AS t
        USING player_play_silver_batch AS s
        ON {MERGE_ON}
        WHEN MATCHED AND (t._ingested_at IS NULL OR s._ingested_at >= t._ingested_at) THEN UPDATE SET *
        WHEN NOT MATCHED THEN INSERT *
    """)
    print(f"Silver MERGE done for batch {batch_id}: {latest.count()} rows")


silver_version_before = spark.sql(f"DESCRIBE HISTORY {silver_table}").agg({"version": "max"}).first()[0]
silver_first_run = len([f for f in dbutils.fs.ls(silver_checkpoint) if f.name.startswith("offsets")]) == 0

if silver_first_run and bronze_version_after == bronze_version_before:
    print("No new bronze data and no silver checkpoint yet: nothing to process.")
else:
    reader = spark.readStream
    if silver_first_run:
        reader = reader.option("startingVersion", bronze_version_before + 1)   # skip the cloned history
    (reader.table(bronze_table).writeStream
        .foreachBatch(merge_player_play_to_silver)
        .option("checkpointLocation", silver_checkpoint)
        .trigger(availableNow=True)
        .start()
        .awaitTermination())

silver_version_after = spark.sql(f"DESCRIBE HISTORY {silver_table}").agg({"version": "max"}).first()[0]
print(f"Silver version {silver_version_before} → {silver_version_after}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Change Data Feed -> MERGE into `gold_wr_routes`
# MAGIC
# MAGIC Gets the same SQL as the `03_gold_data_consumption` notebook.

# COMMAND ----------

GOLD_SELECT = """
    TRY_CAST(p.game_id AS BIGINT) AS game_id,
    TRY_CAST(p.play_id AS BIGINT) AS play_id,
    p.nfl_id,
    c.combine_position,
    TRY_CAST(p.separation_at_pass_forward AS DOUBLE) AS separation,
    COALESCE(p.route_ran, 'NA') AS route_ran,
    COALESCE(p.team_coverage_man_zone, 'NA') AS team_coverage_man_zone,
    COALESCE(p.team_coverage_type, 'NA') AS team_coverage_type,
    COALESCE(p.lined_up_position, 'NA') AS lined_up_position,
    COALESCE(p.offense_formation, 'NA') AS offense_formation,
    COALESCE(p.receiver_alignment, 'NA') AS receiver_alignment,
    TRY_CAST(p.cushion AS DOUBLE) AS cushion,
    TRY_CAST(p.down AS DOUBLE) AS down,
    TRY_CAST(p.yards_to_go AS DOUBLE) AS yards_to_go,
    TRY_CAST(p.quarter AS DOUBLE) AS quarter,
    CASE WHEN p.yardline_side = p.possession_team
         THEN 100 - TRY_CAST(p.yardline_number AS DOUBLE)
         ELSE TRY_CAST(p.yardline_number AS DOUBLE) END AS yards_to_endzone,
    TRY_CAST(p.pre_snap_home_score AS DOUBLE) - TRY_CAST(p.pre_snap_visitor_score AS DOUBLE) AS score_diff,
    CAST(CASE LOWER(CAST(p.in_motion_at_ball_snap AS STRING))
         WHEN 'true' THEN 1 WHEN 'false' THEN 0 END AS DOUBLE) AS motion
"""


def merge_player_play_to_gold(batch_df, batch_id):
    session = batch_df.sparkSession
    changed = (batch_df.filter(col("_change_type").isin("insert", "update_postimage"))
                       .dropDuplicates(KEYS))
    changed.createOrReplaceTempView("player_play_changes")

    gold_rows = session.sql(f"""
        SELECT {GOLD_SELECT}
        FROM player_play_changes p
        INNER JOIN silver_combine_results c ON p.nfl_id = c.nfl_id
        WHERE c.combine_position IN ('WR', 'TE')
          AND TRY_CAST(p.separation_at_pass_forward AS DOUBLE) IS NOT NULL
          AND TRY_CAST(p.game_id AS BIGINT) IS NOT NULL
          AND TRY_CAST(p.play_id AS BIGINT) IS NOT NULL
    """)
    gold_rows.createOrReplaceTempView("gold_routes_batch")

    session.sql(f"""
        MERGE INTO {gold_table} AS t
        USING gold_routes_batch AS s
        ON {MERGE_ON}
        WHEN MATCHED THEN UPDATE SET *
        WHEN NOT MATCHED THEN INSERT *
    """)
    print(f"Gold MERGE done for batch {batch_id}: {gold_rows.count()} WR/TE routes")


gold_version_before = spark.sql(f"DESCRIBE HISTORY {gold_table}").agg({"version": "max"}).first()[0]
gold_first_run = len([f for f in dbutils.fs.ls(gold_checkpoint) if f.name.startswith("offsets")]) == 0

if gold_first_run and silver_version_after == silver_version_before:
    print("No silver changes and no gold checkpoint yet: nothing to process.")
else:
    reader = spark.readStream.option("readChangeFeed", "true")
    if gold_first_run:
        reader = reader.option("startingVersion", silver_version_before + 1)    # only this run's changes
    (reader.table(silver_table).writeStream
        .foreachBatch(merge_player_play_to_gold)
        .option("checkpointLocation", gold_checkpoint)
        .trigger(availableNow=True)
        .start()
        .awaitTermination())

gold_version_after = spark.sql(f"DESCRIBE HISTORY {gold_table}").agg({"version": "max"}).first()[0]
print(f"Gold version {gold_version_before} → {gold_version_after}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Validation
# MAGIC

# COMMAND ----------

# checking for no duplicate keys
for table_name in [silver_table, gold_table]:
    dupes = spark.table(table_name).groupBy(*KEYS).count().filter(col("count") > 1).count()
    print(f"{table_name}: {dupes} duplicate {'/'.join(KEYS)} keys")

# verify htat every silver row is in gold now
missing = spark.sql(f"""
    SELECT TRY_CAST(p.game_id AS BIGINT) AS game_id, TRY_CAST(p.play_id AS BIGINT) AS play_id, p.nfl_id
    FROM {silver_table} p
    INNER JOIN silver_combine_results c ON p.nfl_id = c.nfl_id
    WHERE c.combine_position IN ('WR', 'TE')
      AND TRY_CAST(p.separation_at_pass_forward AS DOUBLE) IS NOT NULL
      AND TRY_CAST(p.game_id AS BIGINT) IS NOT NULL AND TRY_CAST(p.play_id AS BIGINT) IS NOT NULL
""").join(spark.table(gold_table).select(*KEYS), on=KEYS, how="left_anti")
print(f"list of qualified silver routes missing from gold: {missing.count()}")

# Rows that arrived in this run
display(spark.table(silver_table).filter(col("_ingested_at").isNotNull())
        .groupBy("_source_file").count().orderBy("_source_file"))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Implement time travel
# MAGIC
# MAGIC For every **MERGE** there is anew table version, in the event that a bad file read happens the table will be restored to its previous state.

# COMMAND ----------

for table_name in [bronze_table, silver_table, gold_table]:
    print(f"\nDelta history for {table_name}")
    display(spark.sql(f"DESCRIBE HISTORY {table_name}")
            .select("version", "timestamp", "operation").orderBy(col("version").desc()))

before = spark.sql(f"SELECT COUNT(*) FROM {gold_table} VERSION AS OF {gold_version_before}").first()[0]
now = spark.table(gold_table).count()
print(f"{gold_table}: {before:,d} rows at version {gold_version_before} → {now:,d} rows now")

# COMMAND ----------

# IF I MESSS UP RUNNNNN THISSSSS `RESTORE TABLE gold_wr_routes_1 TO VERSION AS OF GOLD_VERSION_BEFORE`