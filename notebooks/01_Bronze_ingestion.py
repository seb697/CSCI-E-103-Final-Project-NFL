# Databricks notebook source
spark.sql('CREATE CATALOG IF NOT EXISTS final_project_group_8')
spark.sql('USE CATALOG final_project_group_8')
spark.sql('CREATE SCHEMA IF NOT EXISTS nfl_big_data_bowl_2027')
spark.sql('USE final_project_group_8.nfl_big_data_bowl_2027')
spark.sql('CREATE VOLUME IF NOT EXISTS final_project_group_8.nfl_big_data_bowl_2027.nfl_big_data_bowl_2027_volume')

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