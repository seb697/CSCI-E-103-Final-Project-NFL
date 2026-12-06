# Databricks notebook source
# DBTITLE 1,Notebook overview
# MAGIC %md
# MAGIC # Incremental Processing (Players)
# MAGIC
# MAGIC Incremental (Auto Loader) ingestion of `players_dayN.csv` through bronze → silver → gold, following the same structure as the other incremental notebooks:
# MAGIC
# MAGIC 1. **Setup** — volume landing (`players_daily/`), schema and checkpoint paths under `incremental_files/`.
# MAGIC 2. **Metadata** — `_ingested_at` / `_source_file` on bronze and silver, Change Data Feed on silver, 30-day retention.
# MAGIC 3. **Staging** — copies new `players_*.csv` from the bundle source dir into the volume landing folder.
# MAGIC 4. **Bronze (Auto Loader)** — streams staged files into `bronze_players` (typed schema, both birth-date formats handled).
# MAGIC 5. **Silver (MERGE)** — cleans draft columns, keeps the latest `_ingested_at` per `nfl_id`, MERGEs into `silver_players`.
# MAGIC 6. **Gold (MERGE)** — upserts silver players into `players_dim` on the columns they share.
# MAGIC 7. **Validation** — record/key/null/duplicate checks and spot checks for the four test players.

# COMMAND ----------

# DBTITLE 1,Setup
# Imports
from pyspark.sql.functions import col, current_timestamp, row_number, coalesce, to_date
from pyspark.sql.window import Window
from pyspark.sql.types import StructType, StructField, StringType

# Catalog and schema
spark.sql("USE CATALOG final_project_group_8")
spark.sql("USE SCHEMA nfl_big_data_bowl_2027")

# Source folder (bundle source dir)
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
SOURCE_PREFIX = "players_"

# Table names (production)
bronze_table = "bronze_players"
silver_table = "silver_players"
gold_table = "players_dim"

# Landing, schema and checkpoint paths
landing_path = incremental_root + "players_daily/"
schema_path = incremental_root + "_schemas/players/"

bronze_checkpoint = incremental_root + "_checkpoints/players_bronze/"
silver_checkpoint = incremental_root + "_checkpoints/players_silver/"
gold_checkpoint = incremental_root + "_checkpoints/players_gold/"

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

print("Players incremental setup completed.")

# COMMAND ----------

# DBTITLE 1,Metadata, Change Data Feed and retention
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

# DBTITLE 1,Stage players files into the volume
import re

# Find players_dayN.csv files in the source folder
source_files = sorted(
    (f.name, f.path)
    for f in dbutils.fs.ls(source_path)
    if re.fullmatch(rf"{SOURCE_PREFIX}day\d+\.csv", f.name)
)

# Skip files that were already staged into the landing folder
staged_files = {f.name for f in dbutils.fs.ls(landing_path)}

for name, path in source_files:
    if name not in staged_files:
        dbutils.fs.cp(path, landing_path + name)
        print(f"Staged: {name}")
    else:
        print(f"Already staged: {name}")

print(f"Found {len(source_files)} {SOURCE_PREFIX}*.csv files in the source folder.")

# COMMAND ----------

# DBTITLE 1,Bronze: Auto Loader into bronze_players
# Capture Bronze version before incremental ingestion
bronze_version_before = (
    spark.sql(f"DESCRIBE HISTORY {bronze_table}")
    .agg({"version": "max"})
    .first()[0]
)
print(f"Bronze version before ingestion: {bronze_version_before}")

# Player schema from the existing Bronze table, excluding ingestion metadata.
# birth_date is read as STRING so both source formats work
# (players_day1 uses d/M/yyyy, later days use ISO yyyy-MM-dd), then cast below.
metadata_columns = {"_ingested_at", "_source_file"}
source_schema = StructType([
    StructField("birth_date", StringType(), True) if field.name == "birth_date" else field
    for field in spark.table(bronze_table).schema.fields
    if field.name not in metadata_columns
])
print(f"Source schema prepared: {len(source_schema)} columns")

from pyspark.sql.functions import try_to_date

# Read new players files using Auto Loader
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
    .where("nfl_id IS NOT NULL")
    .withColumn(
        "birth_date",
        coalesce(try_to_date(col("birth_date"), "d/M/yyyy"), try_to_date(col("birth_date")))
    )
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
print(f"Bronze version: {bronze_version_before} → {bronze_version_after}")
print("Players Bronze ingestion completed.")

# COMMAND ----------

# DBTITLE 1,Silver: prepare latest records per nfl_id
# Read the Bronze table and clean the draft columns
bronze_df = spark.table(bronze_table)

silver_source = bronze_df.selectExpr(
    "nfl_id",
    "display_name",
    "draft_year",
    "nfl_position",
    "birth_date",
    "college_name",
    "college_conference",
    "CAST(NULLIF(draft_round, 'NA') AS INT) AS draft_round",
    "CAST(NULLIF(draft_pick_within_round, 'NA') AS INT) AS draft_pick_within_round",
    "CAST(NULLIF(draft_overall_pick, 'NA') AS INT) AS draft_overall_pick",
    "_ingested_at",
    "_source_file"
)

# Keep only the latest ingested record per player
window = Window.partitionBy("nfl_id").orderBy(col("_ingested_at").desc())
silver_source = (
    silver_source
    .withColumn("rn", row_number().over(window))
    .filter("rn = 1")
    .drop("rn")
)

print(f"Prepared Silver source records: {silver_source.count()}")
print(f"Distinct player keys: {silver_source.select('nfl_id').distinct().count()}")

# COMMAND ----------

# DBTITLE 1,Silver: MERGE into silver_players
# Merge prepared records into Silver
from delta.tables import DeltaTable

silver_delta = DeltaTable.forName(spark, silver_table)

(
    silver_delta.alias("target")
    .merge(silver_source.alias("source"), "target.nfl_id = source.nfl_id")
    .whenMatchedUpdateAll(
        condition="""
            target._ingested_at IS NULL
            OR source._ingested_at >= target._ingested_at
        """
    )
    .whenNotMatchedInsertAll()
    .execute()
)

print("Players Silver MERGE completed.")

# COMMAND ----------

# DBTITLE 1,Validate silver_players
# Validate incremental Silver records
silver_df = spark.table(silver_table)

silver_df.selectExpr(
    "COUNT(*) AS total_records",
    "COUNT(DISTINCT nfl_id) AS distinct_players",
    "COUNT_IF(nfl_id IS NULL) AS null_nfl_id",
    "COUNT_IF(_ingested_at IS NOT NULL) AS incrementally_ingested_records"
).show()

# Check for duplicate player keys
silver_duplicates = silver_df.groupBy("nfl_id").count().filter("count > 1")
print(f"Duplicate nfl_id values in Silver: {silver_duplicates.count()}")

# COMMAND ----------

# DBTITLE 1,Gold: upsert silver players into players_dim
# Upsert Silver players into the Gold dimension on the columns they share
from delta.tables import DeltaTable

# Columns shared between silver_players and players_dim (players_dim has 23 more,
# e.g. combine metrics and career stats, that silver does not carry)
shared_columns = [
    "display_name", "draft_year", "nfl_position", "birth_date",
    "college_name", "college_conference", "draft_round",
    "draft_pick_within_round", "draft_overall_pick"
]

update_set = {f"d.{c}": f"s.{c}" for c in shared_columns}
insert_values = {"nfl_id": "s.nfl_id"}
insert_values.update({c: f"s.{c}" for c in shared_columns})

dim_target = DeltaTable.forName(spark, gold_table)
gold_source = spark.table(silver_table)

(
    dim_target.alias("d")
    .merge(gold_source.alias("s"), "d.nfl_id = s.nfl_id")
    .whenMatchedUpdate(set=update_set)
    .whenNotMatchedInsert(values=insert_values)
    .execute()
)

print("Merge into players_dim complete")

# COMMAND ----------

# DBTITLE 1,Validate players_dim
# Validate the Gold dimension
gold_df = spark.table(gold_table)

gold_df.selectExpr(
    "COUNT(*) AS total_records",
    "COUNT(DISTINCT nfl_id) AS distinct_players",
    "COUNT_IF(nfl_id IS NULL) AS null_nfl_id"
).show()

gold_duplicates = gold_df.groupBy("nfl_id").count().filter("count > 1")
print(f"Duplicate nfl_id values in Gold: {gold_duplicates.count()}")

# COMMAND ----------

# DBTITLE 1,Spot check: silver_players
# MAGIC %sql
# MAGIC select * from silver_players where nfl_id in (55867, 60001, 55870, 60002)

# COMMAND ----------

# DBTITLE 1,Spot check: players_dim
# MAGIC %sql
# MAGIC select * from players_dim where nfl_id in (55867, 60001, 55870, 60002)