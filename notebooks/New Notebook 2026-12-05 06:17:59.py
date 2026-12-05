# Databricks notebook source
# Catalog and schema
catalog_name = "final_project_group_8"
schema_name = "nfl_big_data_bowl_2027"

spark.sql(f"USE CATALOG {catalog_name}")
spark.sql(f"USE SCHEMA {schema_name}")

# Silver Games table
silver_table = f"{catalog_name}.{schema_name}.silver_games_1"

# Volume paths
incremental_root = (
    f"/Volumes/{catalog_name}/{schema_name}/incremental_files/"
)

gold_checkpoint = incremental_root + "_checkpoints/games_gold/"

# Check current Silver Delta history
print("Current Silver Games Delta history")

spark.sql(f"DESCRIBE HISTORY {silver_table}").select(
    "version",
    "timestamp",
    "operation"
).show(15, truncate=False)

# Check current CDF starting version
print("Current cdf_start_version variable:")
print(globals().get("cdf_start_version", "Not defined"))

# Inspect Gold checkpoint offsets
print("Gold checkpoint offsets:")

offset_path = gold_checkpoint + "offsets/"

for file_info in dbutils.fs.ls(offset_path):
    print(f"\nOffset file: {file_info.name}")
    print(dbutils.fs.head(file_info.path, 5000))