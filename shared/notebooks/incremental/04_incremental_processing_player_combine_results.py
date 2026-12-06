# Databricks notebook source
# DBTITLE 1,Notebook overview
# MAGIC %md
# MAGIC # Incremental Processing (Player Combine Results)
# MAGIC
# MAGIC Incremental ingestion of new `combine_results_dayN.csv` files through bronze → silver → gold, updating the **production tables directly** (`bronze_combine_results`, `silver_combine_results`, `players_dim`) — in sync with notebook 04. The pipeline adds ingestion metadata (`_ingested_at`, `_source_file`), enables Change Data Feed, Auto Loads new files into bronze, MERGEs into silver on `nfl_id` (with the same `TRY_CAST` cleaning rules as notebook 02), and MERGEs the rebuilt `players_dim` join into gold.

# COMMAND ----------

# DBTITLE 1,Setup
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
SOURCE_PREFIX = "combine_results_"

# Table names - production tables, updated in place
# (in sync with the other incremental notebooks, e.g. notebook 04)
bronze_table = "bronze_combine_results"
silver_table = "silver_combine_results"

# Gold target is the production players_dim
gold_table = "players_dim"

# Landing, schema and checkpoint paths
landing_path = incremental_root + "combine_results_daily/"
schema_path = incremental_root + "_schemas/combine_results/"

# Fresh checkpoints so the already-staged files get
# re-ingested into the production bronze table
bronze_checkpoint = (
    incremental_root + "_checkpoints/combine_results_prod_bronze/"
)

silver_checkpoint = (
    incremental_root + "_checkpoints/combine_results_prod_silver/"
)

gold_checkpoint = (
    incremental_root + "_checkpoints/combine_results_prod_gold/"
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

print("Combine Results incremental setup completed.")

# COMMAND ----------

# DBTITLE 1,Metadata, CDF and retention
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

# DBTITLE 1,Generate sample incremental files
# Generate sample incremental combine-results files
# (the source folder has none yet - this mirrors how games_day1/2/3.csv
#  and player_career_successes_day1.csv were created)
import pandas as pd

# day1 - full snapshot of the current combine results
day1_path = os.path.join(source_path, "combine_results_day1.csv")
if not os.path.exists(day1_path):
    (
        spark.table("bronze_combine_results")
        .toPandas()
        .to_csv(day1_path, index=False)
    )
    print("Created combine_results_day1.csv (full snapshot)")
else:
    print("combine_results_day1.csv already exists")

# day2 - updated metrics for two existing players, plus the first
# combine records for the two test players created in notebook 04
# (Test Players A/B reach Silver here; they only reach Gold once they
#  also have player and career-successes rows, due to the INNER JOINs)
day2_path = os.path.join(source_path, "combine_results_day2.csv")
if not os.path.exists(day2_path):

    updates = (
        spark.table("bronze_combine_results")
        .filter("nfl_id IN (55867, 55870)")  # Will Anderson Jr., Paris Johnson Jr.
        .toPandas()
    )
    updates.loc[updates["nfl_id"] == 55867, "bench_reps"] = 24
    updates.loc[updates["nfl_id"] == 55870, ["forty", "ten_yd_split"]] = (5.05, 1.80)

    new_players = pd.DataFrame(
        [
            # Test Player A (WR) and Test Player B (RB) from notebook 04
            [2025, 60001, "WR", 74.5, 198, 9.5, 32.5, 76.0, 1.55, 4.42,
             36.5, 122.0, 6.95, 4.20, 15, 88, 91.0, 90.0],
            [2025, 60002, "RB", 71.5, 215, 9.75, 31.75, 74.5, 1.58, 4.48,
             34.5, 118.0, 7.05, 4.30, 18, 84, 87.0, 86.0],
        ],
        columns=updates.columns,
    )

    pd.concat([updates, new_players], ignore_index=True).to_csv(day2_path, index=False)
    print("Created combine_results_day2.csv (2 updates + 2 new players)")
else:
    print("combine_results_day2.csv already exists")

# COMMAND ----------

# DBTITLE 1,Stage files into volume
# Check that the source directory exists
if not os.path.isdir(source_path):
    raise FileNotFoundError(
        f"Source directory does not exist: {source_path}"
    )

# Find Combine Results incremental files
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

# DBTITLE 1,Bronze version and source schema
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

# DBTITLE 1,Auto Loader bronze ingestion
# Read new Combine Results files using Auto Loader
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
print("Combine Results Bronze ingestion completed.")

# COMMAND ----------

# DBTITLE 1,Prepare Silver source with typed casts
# Prepare the incremental Silver merge
from delta.tables import DeltaTable
from pyspark.sql.functions import col, expr, row_number
from pyspark.sql.window import Window

# Read the incremental Bronze table
bronze_df = spark.table(bronze_table)

# Cast the raw Bronze strings to the typed Silver schema, applying the
# same TRY_CAST / 'NA' -> NULL cleaning rules as 02_silver_data_transformation
silver_source = bronze_df.select(
    "nfl_id",
    "draft_year",
    "combine_position",
    "combine_height",
    "combine_weight",
    "hand_size",
    "arm_length",
    "wing_span",
    expr("TRY_CAST(NULLIF(ten_yd_split, 'NA') AS DOUBLE) AS ten_yd_split"),
    expr("TRY_CAST(NULLIF(forty, 'NA') AS DOUBLE) AS forty"),
    expr("TRY_CAST(NULLIF(vertical, 'NA') AS DOUBLE) AS vertical"),
    expr("TRY_CAST(NULLIF(broad_jump, 'NA') AS DOUBLE) AS broad_jump"),
    expr("TRY_CAST(NULLIF(three_cone, 'NA') AS DOUBLE) AS three_cone"),
    expr("TRY_CAST(NULLIF(short_shuttle, 'NA') AS DOUBLE) AS short_shuttle"),
    expr("TRY_CAST(NULLIF(bench_reps, 'NA') AS INT) AS bench_reps"),
    "ngs_athleticism_score",
    expr("TRY_CAST(NULLIF(ngs_college_production_score, 'NA') AS DOUBLE) AS ngs_college_production_score"),
    expr("TRY_CAST(NULLIF(ngs_final_score, 'NA') AS DOUBLE) AS ngs_final_score"),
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

# DBTITLE 1,Silver MERGE
# Columns to update on match (everything except the nfl_id key)
combine_columns = [
    "nfl_id",
    "draft_year",
    "combine_position",
    "combine_height",
    "combine_weight",
    "hand_size",
    "arm_length",
    "wing_span",
    "ten_yd_split",
    "forty",
    "vertical",
    "broad_jump",
    "three_cone",
    "short_shuttle",
    "bench_reps",
    "ngs_athleticism_score",
    "ngs_college_production_score",
    "ngs_final_score",
]

update_set = {
    c: f"source.{c}"
    for c in combine_columns
    if c != "nfl_id"
}
update_set["_ingested_at"] = "source._ingested_at"
update_set["_source_file"] = "source._source_file"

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
        set=update_set
    )
    .whenNotMatchedInsertAll()
    .execute()
)

print("Combine Results Silver MERGE completed.")

# COMMAND ----------

# DBTITLE 1,Validate Silver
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
    "combine_position",
    "forty",
    "bench_reps",
    "_ingested_at",
    "_source_file"
).show(10, truncate=False)

# COMMAND ----------

# DBTITLE 1,Key uniqueness check
# Check key uniqueness across incremental Gold source tables
source_tables = [
    "silver_players",
    "silver_player_career_successes",
    silver_table,
    gold_table
]

for table_name in source_tables:
    df = spark.table(table_name)

    print(f"\nTable: {table_name}")

    df.selectExpr(
        "COUNT(*) AS total_records",
        "COUNT(DISTINCT nfl_id) AS distinct_players"
    ).show()

# COMMAND ----------

# DBTITLE 1,Rebuild gold source
# Rebuild the original players_dim transformation
# (combine metrics come from the production Silver table)
gold_source = spark.sql(f"""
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
    INNER JOIN {silver_table} c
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

# DBTITLE 1,Gold MERGE and validation
# Merge the prepared Gold records into players_dim (production table)
from delta.tables import DeltaTable

gold_delta = DeltaTable.forName(spark, gold_table)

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

print("Combine Results Gold MERGE completed.")

# Validate the incremental Gold dimension
spark.table(gold_table).selectExpr(
    "COUNT(*) AS total_records",
    "COUNT(DISTINCT nfl_id) AS distinct_players",
    "COUNT_IF(nfl_id IS NULL) AS null_nfl_id"
).show()

# Spot-check the two updated players in Gold
spark.table(gold_table).filter(
    "nfl_id IN (55867, 55870)"
).select(
    "nfl_id",
    "display_name",
    "forty",
    "ten_yd_split",
    "bench_reps"
).show(truncate=False)

# COMMAND ----------

