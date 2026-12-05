# Databricks notebook source
spark.sql('CREATE CATALOG IF NOT EXISTS final_project_group_8')
spark.sql('USE CATALOG final_project_group_8')
spark.sql('CREATE SCHEMA IF NOT EXISTS nfl_big_data_bowl_2027')
spark.sql('USE final_project_group_8.nfl_big_data_bowl_2027')
spark.sql('CREATE VOLUME IF NOT EXISTS final_project_group_8.nfl_big_data_bowl_2027.incremental_files')

# COMMAND ----------

#volume_path = "/Volumes/final_project_group_8/nfl_big_data_bowl_2027/incremental_files/"
volume_path = "/Workspace/Users/62342a02-f53a-469b-a633-d0b6894d2f2b/.bundle/nfl_big_data_bowl_2027/dev/files/source/"

# COMMAND ----------

columns = [
    "nfl_id", "display_name", "draft_year", "nfl_position",
    "birth_date", "college_name", "college_conference",
    "draft_round", "draft_pick_within_round", "draft_overall_pick"
]

# Day 2: Updated player + new player
day2_data = [
    (55867, "Will Anderson Jr.", 2023, "DE", "2001-09-02",
     "Alabama", "Southeastern Conference", 1, 3, 3),

    (60001, "Test Player A", 2025, "WR", "2002-05-15",
     "Georgia", "Southeastern Conference", 2, 10, 42)
]

# Day 3: Another update + another new player
day3_data = [
    (55870, "Paris Johnson Jr.", 2023, "T", "2001-07-31",
     "Ohio State", "Big Ten Conference", 1, 6, 6),

    (60002, "Test Player B", 2025, "RB", "2002-08-20",
     "Michigan", "Big Ten Conference", 3, 5, 75)
]

df_day2 = spark.createDataFrame(day2_data, columns)
df_day3 = spark.createDataFrame(day3_data, columns)


# COMMAND ----------

import pandas as pd

pd.DataFrame(day2_data, columns=columns).to_csv(
    volume_path + "players_day2.csv",
    index=False
)

pd.DataFrame(day3_data, columns=columns).to_csv(
    volume_path + "players_day3.csv",
    index=False
)

# COMMAND ----------

df_incremental = (
    spark.readStream
    .format("cloudFiles")
    .option("cloudFiles.format", "csv")
    .option("header", "true")
    .option("cloudFiles.schemaLocation", volume_path + "_schema")
    .load(volume_path)
)

# COMMAND ----------

# MAGIC %sql
# MAGIC select * from bronze_players

# COMMAND ----------

# DBTITLE 1,Incremental write players to bronze (schema-aligned)
if "_rescued_data" not in spark.table("bronze_players").columns:
    spark.sql("ALTER TABLE bronze_players ADD COLUMN _rescued_data STRING")

bronze_df = (
    df_incremental
    .where("nfl_id IS NOT NULL")
    .selectExpr(
        "CAST(nfl_id AS INT) AS nfl_id",
        "display_name",
        "CAST(draft_year AS INT) AS draft_year",
        "nfl_position",
        "to_date(birth_date, 'd/M/yyyy') AS birth_date",
        "college_name",
        "college_conference",
        "draft_round",
        "draft_pick_within_round",
        "draft_overall_pick",
        "_rescued_data",
    )
)

bronze_query = (
    bronze_df.writeStream
    .format("delta")
    .outputMode("append")
    .option("checkpointLocation", volume_path + "_bronze_checkpoint")
    .trigger(availableNow=True)
    .toTable("bronze_players")
)

bronze_query.awaitTermination()

# COMMAND ----------

from delta.tables import DeltaTable

def upsert_players(batch_df, batch_id):

    target = DeltaTable.forName(spark, "silver_players")

    (target.alias("t")
        .merge(
            batch_df.alias("s"),
            "t.nfl_id = s.nfl_id"
        )
        .whenMatchedUpdateAll()
        .whenNotMatchedInsertAll()
        .execute()
    )

# COMMAND ----------

# DBTITLE 1,Incremental upsert players to silver (volume checkpoint)
bronze_stream = (
    spark.readStream.table("bronze_players")
    .dropDuplicates(["nfl_id"])
    .selectExpr(
        "nfl_id", "display_name", "draft_year", "nfl_position",
        "birth_date", "college_name", "college_conference",
        "CAST(NULLIF(draft_round, 'NA') AS INT) AS draft_round",
        "CAST(NULLIF(draft_pick_within_round, 'NA') AS INT) AS draft_pick_within_round",
        "CAST(NULLIF(draft_overall_pick, 'NA') AS INT) AS draft_overall_pick"
    )
)

silver_query = (
    bronze_stream.writeStream
    .foreachBatch(upsert_players)
    .option("checkpointLocation", "/Volumes/final_project_group_8/nfl_big_data_bowl_2027/incremental_files/_silver_checkpoint")
    .trigger(availableNow=True)
    .start()
)

silver_query.awaitTermination()

# COMMAND ----------

# DBTITLE 1,Repair: re-apply all incremental day files to silver
import re

incremental_dir = "/Volumes/final_project_group_8/nfl_big_data_bowl_2027/incremental_files/"

day_files = sorted(
    [f.path for f in dbutils.fs.ls(incremental_dir)
     if re.fullmatch(r"players_day\d+\.csv", f.name)],
    key=lambda path: int(re.search(r"day(\d+)\.csv", path).group(1))
)

if not day_files:
    print(f"No players_day*.csv files found in {incremental_dir}")

for path in day_files:
    day_updates = (
        spark.read
        .option("header", "true")
        .csv(path)
        .selectExpr(
            "CAST(nfl_id AS INT) AS nfl_id",
            "display_name",
            "CAST(draft_year AS INT) AS draft_year",
            "nfl_position",
            "CAST(birth_date AS DATE) AS birth_date",
            "college_name",
            "college_conference",
            "CAST(NULLIF(draft_round, 'NA') AS INT) AS draft_round",
            "CAST(NULLIF(draft_pick_within_round, 'NA') AS INT) AS draft_pick_within_round",
            "CAST(NULLIF(draft_overall_pick, 'NA') AS INT) AS draft_overall_pick"
        )
    )

    upsert_players(day_updates, 0)
    print(f"Re-applied {path.rsplit('/', 1)[-1]} to silver_players")

# COMMAND ----------

# MAGIC %sql
# MAGIC select * from silver_players where nfl_id in (55867,60001,55870,60002)

# COMMAND ----------

# DBTITLE 1,Upsert silver players into players_dim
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

dim_target = DeltaTable.forName(spark, "players_dim")
silver_source = spark.table("silver_players")

(dim_target.alias("d")
    .merge(silver_source.alias("s"), "d.nfl_id = s.nfl_id")
    .whenMatchedUpdate(set=update_set)
    .whenNotMatchedInsert(values=insert_values)
    .execute()
)

print("Merge into players_dim complete")

# COMMAND ----------

# DBTITLE 1,Query players_dim for 4 nfl_ids
# MAGIC %sql
# MAGIC select * from players_dim where nfl_id in (55867, 60001, 55870, 60002)