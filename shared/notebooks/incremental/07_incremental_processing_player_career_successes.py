# Databricks notebook source
# MAGIC %md
# MAGIC ### **Incremental Player Career Successes Processing**
# MAGIC
# MAGIC This notebook implements an incremental ETL pipeline for NFL Player Career Successes data in Databricks, integrating player career statistics into the existing `players_dim` dimension table.
# MAGIC
# MAGIC It automatically discovers and stages incoming `player_career_successes_*.csv` files from the project source directory into a Databricks Volume.
# MAGIC
# MAGIC The notebook processes data across three main layers:
# MAGIC
# MAGIC - **Bronze layer:** Uses Databricks Auto Loader to incrementally ingest new Player Career Successes CSV files into `bronze_player_career_successes`. Adds ingestion timestamps and source file metadata to track incoming records.
# MAGIC - **Silver layer:** Selects the required player career statistics, identifies the latest record for each `nfl_id`, and uses Delta MERGE operations to insert new players or update existing records when newer data arrives.
# MAGIC - **Gold layer:** Rebuilds the `players_dim` transformation by joining `silver_players`, `silver_combine_results`, and `silver_player_career_successes` using `nfl_id`. It then merges the resulting player records into the Gold dimension, updating existing players and inserting new ones.
# MAGIC
# MAGIC The notebook also creates Deep Clones of the original Bronze, Silver, and Gold tables if they do not already exist. It configures ingestion metadata, enables Delta Change Data Feed on the Silver table, and sets 30-day retention properties for Delta transaction logs and deleted files to support data history and recovery.
# MAGIC
# MAGIC Finally, it performs data quality checks across the incremental Silver table and the supporting player tables, including total record counts, distinct player IDs, null `nfl_id` values, duplicate player keys, and incremental ingestion metadata. It also validates the resulting Gold dimension by checking total records, distinct players, and null player IDs.
# MAGIC

# COMMAND ----------

# Imports
from pyspark.sql.functions import col, current_timestamp, row_number
from pyspark.sql.window import Window
from pyspark.sql.types import StructType
import os

# Catalog and schema
spark.sql("USE CATALOG final_project_group_8")
spark.sql("USE SCHEMA nfl_big_data_bowl_2027")

# Source folder
source_path = (
    "/Workspace/Users/62342a02-f53a-469b-a633-d0b6894d2f2b/"
    ".bundle/nfl_big_data_bowl_2027/dev/files/source/"
)

# Incremental Volume root
incremental_root = (
    "/Volumes/final_project_group_8/"
    "nfl_big_data_bowl_2027/incremental_files/"
)

# Source file prefix
SOURCE_PREFIX = "player_career_successes_"

# Table names
bronze_table = "bronze_player_career_successes"
silver_table = "silver_player_career_successes"

# Gold target will be players_dim
gold_table = "players_dim"

# Landing, schema and checkpoint paths
landing_path = incremental_root + "player_career_successes_daily/"
schema_path = incremental_root + "_schemas/player_career_successes/"

bronze_checkpoint = (
    incremental_root + "_checkpoints/player_career_successes_bronze/"
)

silver_checkpoint = (
    incremental_root + "_checkpoints/player_career_successes_silver/"
)

gold_checkpoint = (
    incremental_root + "_checkpoints/player_career_successes_gold/"
)

# Create required folders
for folder in [
    landing_path,
    schema_path,
    bronze_checkpoint,
    silver_checkpoint,
    gold_checkpoint
]:
    dbutils.fs.mkdirs(folder)
    print(f"Folder ready: {folder}")

print("Player Career Successes incremental setup completed.")

# COMMAND ----------

# Create deep clones of the original tables
for clone, original in [
    (bronze_table, "bronze_player_career_successes"),
    (silver_table, "silver_player_career_successes"),
    (gold_table, "players_dim")
]:
    spark.sql(f"""
        CREATE TABLE IF NOT EXISTS {clone}
        DEEP CLONE {original}
    """)
    print(f"Clone ready: {clone}")

# COMMAND ----------

# Add ingestion metadata columns to Bronze and Silver
for table_name in [bronze_table, silver_table]:
    existing_columns = {
        field.name for field in spark.table(table_name).schema.fields
    }

    if "_ingested_at" not in existing_columns:
        spark.sql(f"""
            ALTER TABLE {table_name}
            ADD COLUMNS (_ingested_at TIMESTAMP)
        """)

    if "_source_file" not in existing_columns:
        spark.sql(f"""
            ALTER TABLE {table_name}
            ADD COLUMNS (_source_file STRING)
        """)

    print(f"Metadata columns checked: {table_name}")

# Enable Change Data Feed on Silver
spark.sql(f"""
    ALTER TABLE {silver_table}
    SET TBLPROPERTIES (
        'delta.enableChangeDataFeed' = true
    )
""")

# Set 30-day retention for time travel
for table_name in [bronze_table, silver_table, gold_table]:
    spark.sql(f"""
        ALTER TABLE {table_name}
        SET TBLPROPERTIES (
            'delta.logRetentionDuration' = 'interval 30 days',
            'delta.deletedFileRetentionDuration' = 'interval 30 days'
        )
    """)

print("Metadata columns, Change Data Feed and retention configured.")

# COMMAND ----------

# Check that the source directory exists
if not os.path.isdir(source_path):
    raise FileNotFoundError(
        f"Source directory does not exist: {source_path}"
    )

# Find Player Career Successes incremental files
source_files = sorted(
    f for f in os.listdir(source_path)
    if f.startswith(SOURCE_PREFIX) and f.endswith(".csv")
)

# Identify files already staged in the Volume
already_staged = {
    f.name for f in dbutils.fs.ls(landing_path)
}

# Copy only files that have not already been staged
for file_name in source_files:
    if file_name in already_staged:
        print(f"File already staged: {file_name}")
    else:
        dbutils.fs.cp(
            "file:" + os.path.join(source_path, file_name),
            landing_path + file_name
        )
        print(f"Staged: {file_name}")

print(
    f"Found {len(source_files)} "
    f"{SOURCE_PREFIX}*.csv files in the source folder."
)

# COMMAND ----------

# Capture Bronze version before incremental ingestion
bronze_version_before = (
    spark.sql(f"DESCRIBE HISTORY {bronze_table}")
    .agg({"version": "max"})
    .first()[0]
)

print(f"Bronze version before ingestion: {bronze_version_before}")

# Prepare the source schema, excluding ingestion metadata
metadata_columns = {"_ingested_at", "_source_file"}

source_schema = StructType([
    field
    for field in spark.table(bronze_table).schema.fields
    if field.name not in metadata_columns
])

print("Source schema prepared.")
print(f"Number of source columns: {len(source_schema.fields)}")

# COMMAND ----------

# Read new Player Career Successes files using Auto Loader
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

# Append incoming records to Bronze
(
    bronze_stream.writeStream
    .format("delta")
    .option("checkpointLocation", bronze_checkpoint)
    .outputMode("append")
    .trigger(availableNow=True)
    .toTable(bronze_table)
    .awaitTermination()
)

# Capture Bronze version after ingestion
bronze_version_after = (
    spark.sql(f"DESCRIBE HISTORY {bronze_table}")
    .agg({"version": "max"})
    .first()[0]
)

print(
    f"Bronze version: {bronze_version_before} "
    f"→ {bronze_version_after}"
)
print("Player Career Successes Bronze ingestion completed.")

# COMMAND ----------

# Prepare the incremental Silver merge
from delta.tables import DeltaTable
from pyspark.sql.functions import col, row_number
from pyspark.sql.window import Window

# Read the incremental Bronze table
bronze_df = spark.table(bronze_table)

# Select the original nine Silver columns and ingestion metadata
silver_source = bronze_df.select(
    "nfl_id",
    "career_offensive_snaps",
    "career_defensive_snaps",
    "career_special_teams_snaps",
    "career_games_active",
    "career_games_started",
    "ap_all_pro_1st_team",
    "ap_all_pro_2nd_team",
    "pro_bowl_original_ballot",
    "_ingested_at",
    "_source_file"
)

# Prioritize incremental records, then the latest ingestion
dedup_window = Window.partitionBy("nfl_id").orderBy(
    col("_ingested_at").desc_nulls_last(),
    col("_source_file").desc_nulls_last()
)

silver_source = (
    silver_source
    .withColumn("_row_num", row_number().over(dedup_window))
    .filter(col("_row_num") == 1)
    .drop("_row_num")
)

print("Prepared Silver source records:", silver_source.count())
print(
    "Distinct player keys:",
    silver_source.select("nfl_id").distinct().count()
)

# COMMAND ----------

# Merge prepared records into incremental Silver
silver_delta = DeltaTable.forName(spark, silver_table)

(
    silver_delta.alias("target")
    .merge(
        silver_source.alias("source"),
        "target.nfl_id = source.nfl_id"
    )
    .whenMatchedUpdate(
        condition="""
            target._ingested_at IS NULL
            OR (
                source._ingested_at IS NOT NULL
                AND source._ingested_at > target._ingested_at
            )
            OR (
                source._ingested_at = target._ingested_at
                AND source._source_file > target._source_file
            )
        """,
        set={
            "career_offensive_snaps": "source.career_offensive_snaps",
            "career_defensive_snaps": "source.career_defensive_snaps",
            "career_special_teams_snaps": "source.career_special_teams_snaps",
            "career_games_active": "source.career_games_active",
            "career_games_started": "source.career_games_started",
            "ap_all_pro_1st_team": "source.ap_all_pro_1st_team",
            "ap_all_pro_2nd_team": "source.ap_all_pro_2nd_team",
            "pro_bowl_original_ballot": "source.pro_bowl_original_ballot",
            "_ingested_at": "source._ingested_at",
            "_source_file": "source._source_file"
        }
    )
    .whenNotMatchedInsertAll()
    .execute()
)

print("Player Career Successes Silver MERGE completed.")

# COMMAND ----------

# Validate incremental Silver records
silver_df = spark.table(silver_table)

silver_df.selectExpr(
    "COUNT(*) AS total_records",
    "COUNT(DISTINCT nfl_id) AS distinct_players",
    "COUNT_IF(nfl_id IS NULL) AS null_nfl_id",
    "COUNT_IF(_ingested_at IS NOT NULL) AS incrementally_ingested_records"
).show()

# Check for duplicate player keys
silver_duplicates = (
    silver_df
    .groupBy("nfl_id")
    .count()
    .filter(col("count") > 1)
)

print("Duplicate Silver keys:")
silver_duplicates.show()

# Inspect recent incremental records
silver_df.filter(
    col("_ingested_at").isNotNull()
).select(
    "nfl_id",
    "career_games_active",
    "career_games_started",
    "_ingested_at",
    "_source_file"
).show(10, truncate=False)

# COMMAND ----------

# Check key uniqueness across incremental Gold source tables
source_tables = [
    "silver_players",
    "silver_combine_results",
    "silver_player_career_successes",
    "players_dim"
]

for table_name in source_tables:
    df = spark.table(table_name)

    print(f"\nTable: {table_name}")

    df.selectExpr(
        "COUNT(*) AS total_records",
        "COUNT(DISTINCT nfl_id) AS distinct_players",
        "COUNT_IF(nfl_id IS NULL) AS null_nfl_id"
    ).show()

    duplicates = (
        df.groupBy("nfl_id")
        .count()
        .filter(col("count") > 1)
    )

    print("Duplicate nfl_id values:")
    duplicates.show(10, truncate=False)

# COMMAND ----------

# Rebuild the original players_dim transformation
gold_source = spark.sql("""
    SELECT
        p.nfl_id,
        p.display_name,
        p.draft_year,
        p.nfl_position,
        p.birth_date,
        p.college_name,
        p.college_conference,
        p.draft_round,
        p.draft_pick_within_round,
        p.draft_overall_pick,
        c.combine_position,
        c.combine_height,
        c.combine_weight,
        c.hand_size,
        c.arm_length,
        c.wing_span,
        c.ten_yd_split,
        c.forty,
        c.vertical,
        c.broad_jump,
        c.three_cone,
        c.short_shuttle,
        c.bench_reps,
        c.ngs_athleticism_score,
        c.ngs_college_production_score,
        c.ngs_final_score,
        cs.career_offensive_snaps,
        cs.career_defensive_snaps,
        cs.career_special_teams_snaps,
        cs.career_games_active,
        cs.career_games_started,
        cs.ap_all_pro_1st_team,
        cs.ap_all_pro_2nd_team,
        cs.pro_bowl_original_ballot
    FROM silver_players p
    INNER JOIN silver_combine_results c
        ON p.nfl_id = c.nfl_id
    INNER JOIN silver_player_career_successes cs
        ON p.nfl_id = cs.nfl_id
""")

print("Prepared Gold source records:", gold_source.count())
print(
    "Distinct players:",
    gold_source.select("nfl_id").distinct().count()
)

gold_source.show(5, truncate=False)

# COMMAND ----------

# Merge the prepared Gold records into players_dim
from delta.tables import DeltaTable

gold_delta = DeltaTable.forName(spark, "players_dim")

(
    gold_delta.alias("target")
    .merge(
        gold_source.alias("source"),
        "target.nfl_id = source.nfl_id"
    )
    .whenMatchedUpdateAll()
    .whenNotMatchedInsertAll()
    .execute()
)

print("Player Career Successes Gold MERGE completed.")

# Validate the incremental Gold dimension
spark.table("players_dim").selectExpr(
    "COUNT(*) AS total_records",
    "COUNT(DISTINCT nfl_id) AS distinct_players",
    "COUNT_IF(nfl_id IS NULL) AS null_nfl_id"
).show()