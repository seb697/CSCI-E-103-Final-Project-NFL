# Databricks notebook source
# DBTITLE 1,Notebook overview
# MAGIC %md
# MAGIC # 01 — Bronze Layer Ingestion (NFL Big Data Bowl 2027)
# MAGIC
# MAGIC This notebook is the **first step of the group 8 medallion pipeline**: it ingests the raw NFL Big Data Bowl 2027 CSV files from the Unity Catalog volume (`/Volumes/final_project_group_8/nfl_big_data_bowl_2027/nfl_big_data_bowl_2027_volume/`) into **bronze** Delta tables in schema `final_project_group_8.nfl_big_data_bowl_2027`.
# MAGIC
# MAGIC **What it does, cell by cell:**
# MAGIC
# MAGIC 1. **Environment setup** — creates the `final_project_group_8` catalog, the `nfl_big_data_bowl_2027` schema, and the source volume if they don't already exist.
# MAGIC 2. **Source inspection** — lists the raw CSV files available in the volume (players, games, combine results/tracking, player_play, player career successes, and per-season game tracking) with their sizes.
# MAGIC 3. **Game-tracking profiling** — sanity-checks the three large tracking CSVs (2023–2025): row counts, column counts, and column names.
# MAGIC 4. **`bronze_game_tracking`** — reads the three season tracking CSVs, tags each with a `season` column, unions them, and writes the full tracking dataset as a Delta table (~22.7M rows).
# MAGIC 5. **Smaller bronze tables** — bulk-loads the remaining CSVs one-to-one into `bronze_players`, `bronze_games`, `bronze_combine_results`, `bronze_combine_tracking`, and `bronze_player_career_successes`.
# MAGIC 6. **`bronze_player_play`** — loads the multi-line, quoted `player_play.csv` with permissive parsing into its own bronze table.
# MAGIC
# MAGIC All tables are written with `mode("overwrite")` and schema inference, so re-running the notebook re-ingests the raw files from scratch. Downstream notebooks (silver processing, incremental loads) read from these bronze tables.

# COMMAND ----------

spark.sql('CREATE CATALOG IF NOT EXISTS final_project_group_8')
spark.sql('USE CATALOG final_project_group_8')
spark.sql('CREATE SCHEMA IF NOT EXISTS nfl_big_data_bowl_2027')
spark.sql('USE final_project_group_8.nfl_big_data_bowl_2027')
spark.sql('CREATE VOLUME IF NOT EXISTS final_project_group_8.nfl_big_data_bowl_2027.nfl_big_data_bowl_2027_volume')

# COMMAND ----------

# DBTITLE 1,Drop existing bronze tables
# Drop all bronze tables so this notebook rebuilds them cleanly from the raw CSVs
# (needed because incremental notebooks later ALTER these tables with extra columns,
# which would cause a schema-mismatch error on mode("overwrite") below)
for table_name in [
    "bronze_game_tracking",
    "bronze_players",
    "bronze_games",
    "bronze_combine_results",
    "bronze_combine_tracking",
    "bronze_player_career_successes",
    "bronze_player_play",
]:
    spark.sql(f"DROP TABLE IF EXISTS {table_name}")
    print(f"Dropped (if existed): {table_name}")


# COMMAND ----------

volume_path = "/Volumes/final_project_group_8/nfl_big_data_bowl_2027/nfl_big_data_bowl_2027_volume/"

files = dbutils.fs.ls(volume_path)
for file in files:
  print(file.name, file.size)

# COMMAND ----------

volume_path = "/Volumes/final_project_group_8/nfl_big_data_bowl_2027/nfl_big_data_bowl_2027_volume/"

for year in [2023, 2024, 2025]:
  file_path = f"{volume_path}game_tracking_{year}.csv"

  df = (spark.read
        .option("header", True)
        .option("inferSchema", True)
        .csv(file_path))

  print(f"\n------ {year} --------")
  print(f"Rows: {df.count()}")
  print(f"Columns: {len(df.columns)}")
  print(df.columns)

# COMMAND ----------

from pyspark.sql.functions import lit

df_2023 = (spark.read
    .option("header", True)
    .option("inferSchema", True)
    .csv(volume_path + "game_tracking_2023.csv")
    .withColumn("season", lit(2023)))

df_2024 = (spark.read
    .option("header", True)
    .option("inferSchema", True)
    .csv(volume_path + "game_tracking_2024.csv")
    .withColumn("season", lit(2024)))

df_2025 = (spark.read
    .option("header", True)
    .option("inferSchema", True)
    .csv(volume_path + "game_tracking_2025.csv")
    .withColumn("season", lit(2025)))

df_game_tracking = (
    df_2023
    .union(df_2024)
    .union(df_2025)
)

#print("Total rows:", df_game_tracking.count())

#df_game_tracking.groupBy("season").count().orderBy("season").show()

(df_game_tracking.write
    .format("delta")
    .mode("overwrite")
    .saveAsTable("bronze_game_tracking"))


# COMMAND ----------


bronze_files = {
    "players.csv": "bronze_players",
    "games.csv": "bronze_games",
    "combine_results.csv": "bronze_combine_results",
    "combine_tracking.csv": "bronze_combine_tracking",
    "player_career_successes.csv": "bronze_player_career_successes"
}

# Read each CSV and write it as a Delta table

for file_name, table_name in bronze_files.items():

    df = (spark.read
        .option("header", True)
        .option("inferSchema", True)
        .csv(volume_path + file_name))

    (df.write
        .format("delta")
        .mode("overwrite")
        .saveAsTable(table_name))

    print(f"Created table: {table_name}")
    print(f"Rows loaded: {df.count()}")


# COMMAND ----------

df_player_play = (
    spark.read
    .option("header", True)
    .option("inferSchema", True)
    .option("quote", '"')
    .option("escape", '"')
    .option("multiLine", True)
    .option("mode", "PERMISSIVE")
    .csv(volume_path + "player_play.csv")
)

(df_player_play.write
    .format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable("bronze_player_play"))