# Databricks notebook source
# MAGIC %md
# MAGIC ### **Incremental Games Data Processing**
# MAGIC
# MAGIC This notebook implements an incremental ETL pipeline for NFL Games data in Databricks, following the Medallion Architecture across the Bronze, Silver, and Gold layers.
# MAGIC
# MAGIC It automatically discovers and stages incoming `games_*.csv` files from the project source directory into a Databricks Volume.
# MAGIC
# MAGIC The notebook processes data across three main layers:
# MAGIC
# MAGIC - **Bronze layer:** Uses Databricks Auto Loader to incrementally ingest new Games CSV files into `bronze_games`. Adds ingestion timestamps and source file metadata to track incoming records.
# MAGIC - **Silver layer:** Validates incoming records, rejects missing `game_id` values, detects duplicates within individual source files, and uses Delta MERGE operations to insert new games and update existing records.
# MAGIC - **Gold layer:** Uses Delta Change Data Feed (CDF) to capture inserts and updates from Silver and incrementally populate the `games_dim` dimension table with selected game attributes.
# MAGIC
# MAGIC The notebook uses separate checkpoint and schema locations to track streaming progress and support incremental processing. It also uses `availableNow=True` to process all currently available data before completing each pipeline run.
# MAGIC
# MAGIC Finally, it performs data quality and validation checks across all three layers, including record counts, duplicate game IDs, duplicate or null game keys, missing records, schema consistency, Silver-to-Gold comparisons, Delta transaction history, and Change Data Feed configuration.
# MAGIC

# COMMAND ----------

from pyspark.sql.functions import (
    col,
    current_timestamp,
    row_number
)

from pyspark.sql.window import Window
from pyspark.sql.types import StructType

import os

# Set catalog and schema
spark.sql("""
    USE CATALOG final_project_group_8
""")

spark.sql("""
    USE SCHEMA nfl_big_data_bowl_2027
""")

# Define source data location
source_path = (
    "/Workspace/Users/62342a02-f53a-469b-a633-d0b6894d2f2b/"
    ".bundle/nfl_big_data_bowl_2027/dev/files/source/"
)

# Define incremental processing root
incremental_root = (
    "/Volumes/final_project_group_8/"
    "nfl_big_data_bowl_2027/"
    "incremental_files/"
)

# Define cloned Games tables
bronze_table = "bronze_games"
silver_table = "silver_games"
gold_table = "games_dim"

# Define Auto Loader schema and checkpoint locations
schema_path = incremental_root + "_schemas/games/"

bronze_checkpoint = (
    incremental_root + "_checkpoints/games_bronze/"
)

silver_checkpoint = (
    incremental_root + "_checkpoints/games_silver/"
)

gold_checkpoint = (
    incremental_root + "_checkpoints/games_gold/"
)

# Create incremental processing folders
folders = [
    schema_path,
    bronze_checkpoint,
    silver_checkpoint,
    gold_checkpoint
]

for folder in folders:
    dbutils.fs.mkdirs(folder)
    print(f"Folder ready: {folder}")

# Validate source directory
if not os.path.isdir(source_path):
    raise FileNotFoundError(
        f"Source directory does not exist: {source_path}"
    )

# Identify incoming Games CSV files
games_files = [
    file_name
    for file_name in os.listdir(source_path)
    if file_name.startswith("games_")
    and file_name.endswith(".csv")
]

print("Games source files found:", len(games_files))

for file_name in sorted(games_files):
    print(file_name)

# Verify cloned Games tables exist
for table_name in [
    bronze_table,
    silver_table,
    gold_table
]:
    if not spark.catalog.tableExists(table_name):
        raise ValueError(
            f"Required cloned table does not exist: {table_name}"
        )

    print(f"Verified table: {table_name}")

# Add ingestion metadata columns to cloned Bronze Games
bronze_columns = {
    field.name
    for field in spark.table(bronze_table).schema.fields
}

if "_ingested_at" not in bronze_columns:
    spark.sql("""
        ALTER TABLE bronze_games
        ADD COLUMNS (_ingested_at TIMESTAMP)
    """)

if "_source_file" not in bronze_columns:
    spark.sql("""
        ALTER TABLE bronze_games
        ADD COLUMNS (_source_file STRING)
    """)

print("Bronze Games metadata columns verified.")

# Display configured paths
print("\nIncremental Games configuration")
print("--------------------------------")
print("Source:", source_path)
print("Incremental root:", incremental_root)
print("Bronze table:", bronze_table)
print("Silver table:", silver_table)
print("Gold table:", gold_table)
print("Schema:", schema_path)
print("Bronze checkpoint:", bronze_checkpoint)
print("Silver checkpoint:", silver_checkpoint)
print("Gold checkpoint:", gold_checkpoint)

print("\nFirst step completed successfully.")

# COMMAND ----------

# Define incoming Games file landing location
games_landing_path = incremental_root + "games_daily/"

# Create landing folder
dbutils.fs.mkdirs(games_landing_path)

# COMMAND ----------

# Identify existing files in the landing folder
existing_files = {
    file.name
    for file in dbutils.fs.ls(games_landing_path)
    if file.name.startswith("games_")
    and file.name.endswith(".csv")
}

# Copy new Games CSV files into the Volume
for file_name in sorted(games_files):

    source_file = os.path.join(source_path, file_name)
    destination_file = games_landing_path + file_name

    if file_name not in existing_files:

        dbutils.fs.cp(
            "file:" + source_file,
            destination_file
        )

        print(f"Staged: {file_name}")

    else:
        print(f"Already staged: {file_name}")

# COMMAND ----------

# Read the existing Bronze schema without ingestion metadata
metadata_columns = {
    "_ingested_at",
    "_source_file"
}

bronze_schema = spark.table(bronze_table).schema

games_source_schema = StructType([
    field
    for field in bronze_schema.fields
    if field.name not in metadata_columns
])

# Configure Auto Loader to detect new Games CSV files
games_stream = (
    spark.readStream
    .format("cloudFiles")
    .option("cloudFiles.format", "csv")
    .option("cloudFiles.schemaLocation", schema_path)
    .option("header", "true")
    .option("pathGlobFilter", "games_*.csv")
    .schema(games_source_schema)
    .load(games_landing_path)
)

# Add ingestion metadata
games_bronze_stream = (
    games_stream
    .withColumn("_ingested_at", current_timestamp())
    .withColumn("_source_file", col("_metadata.file_path"))
)

# Append new records to Bronze Games
bronze_query = (
    games_bronze_stream.writeStream
    .format("delta")
    .option("checkpointLocation", bronze_checkpoint)
    .outputMode("append")
    .trigger(availableNow=True)
    .toTable(bronze_table)
)

bronze_query.awaitTermination()

print("Incremental Bronze Games ingestion completed.")

# COMMAND ----------

from delta.tables import DeltaTable
from pyspark.sql.functions import col, row_number
from pyspark.sql.window import Window

# Verify cloned Bronze and Silver tables exist
for table_name in [bronze_table, silver_table]:
    if not spark.catalog.tableExists(table_name):
        raise ValueError(f"Table does not exist: {table_name}")

# Add ingestion metadata columns to cloned Silver Games
silver_columns = {
    field.name
    for field in spark.table(silver_table).schema.fields
}

if "_ingested_at" not in silver_columns:
    spark.sql("""
        ALTER TABLE silver_games
        ADD COLUMNS (_ingested_at TIMESTAMP)
    """)

if "_source_file" not in silver_columns:
    spark.sql("""
        ALTER TABLE silver_games
        ADD COLUMNS (_source_file STRING)
    """)

# Enable Change Data Feed on Silver Games for Gold processing
spark.sql("""
    ALTER TABLE silver_games
    SET TBLPROPERTIES (
        delta.enableChangeDataFeed = true
    )
""")

print("Silver Games table prepared.")

# COMMAND ----------

def merge_games_to_silver(batch_df, batch_id):

    # Reject records with missing game_id
    invalid_count = (
        batch_df
        .filter(col("game_id").isNull())
        .count()
    )

    if invalid_count > 0:
        raise ValueError(
            f"Found {invalid_count} records with null game_id."
        )

    # Check for duplicate game records within the same source file
    ambiguous = (
        batch_df
        .groupBy("game_id", "_source_file")
        .count()
        .filter(col("count") > 1)
        .limit(1)
        .count()
    )

    if ambiguous > 0:
        raise ValueError(
            "Duplicate game_id records found within the same source file."
        )

    # Select the latest incoming record for each game_id
    window_spec = (
        Window
        .partitionBy("game_id")
        .orderBy(
            col("_ingested_at").desc_nulls_last(),
            col("_source_file").desc_nulls_last()
        )
    )

    latest_games = (
        batch_df
        .withColumn(
            "_row_number",
            row_number().over(window_spec)
        )
        .filter(col("_row_number") == 1)
        .drop("_row_number")
    )

    # Register the latest records as a temporary view
    latest_games.createOrReplaceTempView(
        "latest_games_batch"
    )

    # Upsert records into Silver Games
    spark.sql("""
        MERGE INTO silver_games AS target
        USING latest_games_batch AS source
        ON target.game_id = source.game_id

        WHEN MATCHED AND (
            target._ingested_at IS NULL
            OR source._ingested_at > target._ingested_at
            OR (
                source._ingested_at = target._ingested_at
                AND COALESCE(source._source_file, '')
                    > COALESCE(target._source_file, '')
            )
        )
        THEN UPDATE SET *

        WHEN NOT MATCHED
        THEN INSERT *
    """)

    print(f"Silver MERGE completed for batch: {batch_id}")

# COMMAND ----------

# Capture the current Silver table version before incremental updates
history_row = (
    spark.sql("DESCRIBE HISTORY silver_games")
    .selectExpr("MAX(version) AS latest_version")
    .first()
)

cdf_start_version = int(history_row["latest_version"])

print(f"Silver CDF starting version: {cdf_start_version}")

# COMMAND ----------

# Read Bronze Games as a streaming source
bronze_stream = spark.readStream.table(bronze_table)

# Apply incremental upserts to Silver Games
silver_query = (
    bronze_stream.writeStream
    .foreachBatch(merge_games_to_silver)
    .option("checkpointLocation", silver_checkpoint)
    .trigger(availableNow=True)
    .start()
)

silver_query.awaitTermination()

print("Incremental Silver Games processing completed.")

# COMMAND ----------

# Verify the Silver Games table after incremental processing
silver_count = spark.table(silver_table).count()

print(f"Total records in Silver Games: {silver_count}")

display(
    spark.table(silver_table)
    .orderBy(col("game_id"))
)

# COMMAND ----------

# Check whether Silver Games has Delta table versions
history_df = spark.sql("""
    DESCRIBE HISTORY silver_games
""")

display(
    history_df.select(
        "version",
        "timestamp",
        "operation",
        "operationParameters"
    ).orderBy(col("version").desc())
)

# COMMAND ----------

# Capture the latest Silver Games Delta version
history_df = spark.sql("""
    DESCRIBE HISTORY silver_games
""")

latest_version = (
    history_df
    .agg({"version": "max"})
    .first()[0]
)

cdf_start_version = int(latest_version)

print(f"Gold CDF starting version: {cdf_start_version}")

# COMMAND ----------

def merge_games_to_gold(batch_df, batch_id):

    # Keep inserted and updated records
    gold_changes = (
        batch_df
        .filter(
            col("_change_type").isin(
                "insert",
                "update_postimage"
            )
        )
        .select(
            "game_id",
            "game_key",
            "season",
            "season_type",
            "week",
            "home_team_abbr",
            "visitor_team_abbr"
        )
        .dropDuplicates(["game_id"])
    )

    # Register the changes as a temporary view
    gold_changes.createOrReplaceTempView(
        "games_gold_batch"
    )

    # Upsert records into the Gold Games dimension
    spark.sql("""
        MERGE INTO games_dim AS target
        USING games_gold_batch AS source
        ON target.game_id = source.game_id

        WHEN MATCHED THEN UPDATE SET
            target.game_key = source.game_key,
            target.season = source.season,
            target.season_type = source.season_type,
            target.week = source.week,
            target.home_team_abbr = source.home_team_abbr,
            target.visitor_team_abbr = source.visitor_team_abbr

        WHEN NOT MATCHED THEN INSERT (
            game_id,
            game_key,
            season,
            season_type,
            week,
            home_team_abbr,
            visitor_team_abbr
        )
        VALUES (
            source.game_id,
            source.game_key,
            source.season,
            source.season_type,
            source.week,
            source.home_team_abbr,
            source.visitor_team_abbr
        )
    """)

    print(f"Gold MERGE completed for batch: {batch_id}")

# COMMAND ----------

# Read Silver Change Data Feed
silver_cdf_stream = (
    spark.readStream
    .format("delta")
    .option("readChangeFeed", "true")
    .table(silver_table)
)

# Process changes into Gold
gold_query = (
    silver_cdf_stream.writeStream
    .foreachBatch(merge_games_to_gold)
    .option("checkpointLocation", gold_checkpoint)
    .trigger(availableNow=True)
    .start()
)

gold_query.awaitTermination()

print("Gold Games incremental pipeline completed.")

# COMMAND ----------

# Verify the Gold Games dimension
gold_df = spark.table(gold_table)

print(f"Total records in Gold Games: {gold_df.count()}")

print("Gold Games schema:")
gold_df.printSchema()

display(
    gold_df
    .orderBy(col("game_id"))
)

# COMMAND ----------

# Compare Silver and Gold record counts
silver_count = spark.table(silver_table).count()
gold_count = spark.table(gold_table).count()

print(f"Silver Games records: {silver_count}")
print(f"Gold Games records: {gold_count}")

# Identify Games records missing from Gold
missing_in_gold = (
    spark.table(silver_table)
    .select("game_id")
    .distinct()
    .join(
        spark.table(gold_table).select("game_id").distinct(),
        on="game_id",
        how="left_anti"
    )
)

missing_count = missing_in_gold.count()

print(f"Games missing from Gold: {missing_count}")

display(missing_in_gold)

# COMMAND ----------

# Check for duplicate game_id values in each incremental table
tables_to_check = [
    bronze_table,
    silver_table,
    gold_table
]

for table_name in tables_to_check:

    duplicates = (
        spark.table(table_name)
        .groupBy("game_id")
        .count()
        .filter(col("count") > 1)
    )

    duplicate_count = duplicates.count()

    print(f"{table_name}: {duplicate_count} duplicate game_id values")

    if duplicate_count > 0:
        display(duplicates)

# COMMAND ----------

# Check whether game_key contains duplicate values
duplicate_game_keys = (
    spark.table(silver_table)
    .groupBy("game_key")
    .count()
    .filter(
        (col("count") > 1) |
        col("game_key").isNull()
    )
)

display(duplicate_game_keys)

print(
    f"Duplicate or null game_key groups: "
    f"{duplicate_game_keys.count()}"
)

# COMMAND ----------

# Validate the Gold Games dimension schema
expected_columns = [
    "game_id",
    "game_key",
    "season",
    "season_type",
    "week",
    "home_team_abbr",
    "visitor_team_abbr"
]

actual_columns = spark.table(gold_table).columns

print("Expected columns:", expected_columns)
print("Actual columns:", actual_columns)

if actual_columns == expected_columns:
    print("Gold schema validation passed.")
else:
    print("Gold schema validation failed.")

# COMMAND ----------

# Compare Silver and Gold Games records
comparison_columns = [
    "game_id",
    "game_key",
    "season",
    "season_type",
    "week",
    "home_team_abbr",
    "visitor_team_abbr"
]

silver_data = (
    spark.table(silver_table)
    .select(*comparison_columns)
    .dropDuplicates()
)

gold_data = (
    spark.table(gold_table)
    .select(*comparison_columns)
    .dropDuplicates()
)

# Find records present in Silver but missing or different in Gold
silver_minus_gold = silver_data.exceptAll(gold_data)

# Find records present in Gold but missing or different in Silver
gold_minus_silver = gold_data.exceptAll(silver_data)

print(f"Silver records not matching Gold: {silver_minus_gold.count()}")
print(f"Gold records not matching Silver: {gold_minus_silver.count()}")

display(silver_minus_gold)
display(gold_minus_silver)

# COMMAND ----------

# Inspect Delta transaction history for incremental Games tables
tables_to_check = [
    bronze_table,
    silver_table,
    gold_table
]

for table_name in tables_to_check:

    print(f"\nDelta history for {table_name}")

    history_df = spark.sql(
        f"DESCRIBE HISTORY {table_name}"
    )

    display(
        history_df.select(
            "version",
            "timestamp",
            "operation"
        ).orderBy(col("version").desc())
    )

# COMMAND ----------

# Verify Change Data Feed configuration on Silver Games
cdf_properties = spark.sql("""
    SHOW TBLPROPERTIES silver_games
""")

display(
    cdf_properties.filter(
        col("key") == "delta.enableChangeDataFeed"
    )
)