# Databricks notebook source
# DBTITLE 1,Notebook overview
# MAGIC %md
# MAGIC # 02 — Silver Layer Transformation (NFL Big Data Bowl 2027)
# MAGIC
# MAGIC This notebook is the **second step of the group 8 medallion pipeline**: it reads the raw bronze tables created by `01_Bronze_ingestion` and builds cleaned, typed **silver** tables in schema `final_project_group_8.nfl_big_data_bowl_2027`.
# MAGIC
# MAGIC **How it works:** for each source, the notebook first runs exploratory/quality checks against the bronze table (row counts, duplicate keys, null counts, distinct values, schema inspection via `DESCRIBE`), then creates the silver table with `CREATE OR REPLACE TABLE ... AS SELECT`, applying cleaning rules: `TRIM` on text columns, `TRY_CAST` to convert numeric strings containing `'NA'` into properly typed INT/DOUBLE columns with NULLs, and explicit column selection.
# MAGIC
# MAGIC **Silver tables produced:**
# MAGIC
# MAGIC | Silver table | Source | Key transformations |
# MAGIC | --- | --- | --- |
# MAGIC | `silver_players` | `bronze_players` | TRIMmed names/positions/college fields; draft_round & draft_pick cast to INT ('NA' → NULL) |
# MAGIC | `silver_games` | `bronze_games` | Passed through as-is after duplicate/null checks on game_id |
# MAGIC | `silver_combine_results` | `bronze_combine_results` | Metric columns (forty, vertical, ten_yd_split, etc.) TRY_CAST to DOUBLE |
# MAGIC | `silver_combine_tracking` | `bronze_combine_tracking` | TRIMmed event/drill/entity fields |
# MAGIC | `silver_player_play` | `bronze_player_play` | TRIMmed team/position fields; validated uniqueness of (game_id, play_id, nfl_id) |
# MAGIC | `silver_player_career_successes` | `bronze_player_career_successes` | Explicit column selection of career snap/games/honors metrics |
# MAGIC | `silver_game_tracking` | `bronze_game_tracking` | Full tracking data (2023–2025 seasons) passed through with season column |
# MAGIC
# MAGIC The final cells verify record counts, list all tables in the schema, and preview `silver_player_play`. Downstream notebooks (gold layer, incremental processing) read from these silver tables.

# COMMAND ----------

spark.sql("USE CATALOG final_project_group_8")
spark.sql("USE SCHEMA nfl_big_data_bowl_2027")


# COMMAND ----------

# DBTITLE 1,Drop existing silver tables
# Drop all silver tables so this notebook rebuilds them cleanly from the fresh bronze tables
# (also clears any columns/CDF/retention properties that incremental notebooks added)
for table_name in [
    "silver_players",
    "silver_games",
    "silver_combine_results",
    "silver_combine_tracking",
    "silver_player_play",
    "silver_player_career_successes",
    "silver_game_tracking",
]:
    spark.sql(f"DROP TABLE IF EXISTS {table_name}")
    print(f"Dropped (if existed): {table_name}")


# COMMAND ----------

# MAGIC %sql
# MAGIC CREATE OR REPLACE TABLE silver_players
# MAGIC USING DELTA
# MAGIC AS
# MAGIC SELECT  nfl_id,
# MAGIC     TRIM(display_name) AS display_name,
# MAGIC     draft_year,
# MAGIC     TRIM(nfl_position) AS nfl_position,
# MAGIC     birth_date,
# MAGIC     TRIM(college_name) AS college_name,
# MAGIC     TRIM(college_conference) AS college_conference, 
# MAGIC     TRY_CAST(draft_round AS INT) AS draft_round, --cleaned the 'NA' values to be NULL and made this column an INT 
# MAGIC     TRY_CAST(draft_pick_within_round AS INT) AS draft_pick_within_round, --cleaned the 'NA' values to be NULL and made this column an INT 
# MAGIC     TRY_CAST(draft_overall_pick AS INT) AS draft_overall_pick --cleaned the 'NA' values to be NULL and made this column an INT 
# MAGIC FROM bronze_players;

# COMMAND ----------

# MAGIC %sql
# MAGIC -- Exploring the bronze table
# MAGIC
# MAGIC DESCRIBE TABLE bronze_games;
# MAGIC
# MAGIC SELECT game_id, COUNT(*) AS record_count
# MAGIC FROM bronze_games
# MAGIC GROUP BY game_id
# MAGIC HAVING COUNT(*) > 1;
# MAGIC
# MAGIC SELECT DISTINCT season_type
# MAGIC FROM bronze_games;
# MAGIC
# MAGIC SELECT
# MAGIC     COUNT_IF(game_id IS NULL) AS null_game_id,
# MAGIC     COUNT_IF(game_key IS NULL) AS null_game_key,
# MAGIC     COUNT_IF(season IS NULL) AS null_season,
# MAGIC     COUNT_IF(season_type IS NULL) AS null_season_type,
# MAGIC     COUNT_IF(week IS NULL) AS null_week,
# MAGIC     COUNT_IF(home_team_abbr IS NULL) AS null_home_team,
# MAGIC     COUNT_IF(visitor_team_abbr IS NULL) AS null_visitor_team
# MAGIC FROM bronze_games;
# MAGIC
# MAGIC SELECT
# MAGIC     COUNT(*) AS total_records,
# MAGIC     COUNT(DISTINCT game_id) AS distinct_game_ids
# MAGIC FROM bronze_games;

# COMMAND ----------

# MAGIC %sql
# MAGIC CREATE OR REPLACE TABLE silver_games
# MAGIC USING DELTA
# MAGIC AS
# MAGIC SELECT * from bronze_games;

# COMMAND ----------

# MAGIC %sql
# MAGIC -- Exploring the bronze table
# MAGIC /*
# MAGIC DESCRIBE TABLE bronze_combine_results;
# MAGIC
# MAGIC SELECT
# MAGIC     COUNT(*) AS total_records,
# MAGIC     COUNT(DISTINCT nfl_id, draft_year) AS distinct_player_years
# MAGIC FROM bronze_combine_results;
# MAGIC
# MAGIC SELECT
# MAGIC     COUNT_IF(nfl_id IS NULL) AS null_nfl_id,
# MAGIC     COUNT_IF(draft_year IS NULL) AS null_draft_year,
# MAGIC     COUNT_IF(combine_position IS NULL) AS null_position,
# MAGIC     COUNT_IF(forty IS NULL) AS null_forty,
# MAGIC     COUNT_IF(vertical IS NULL) AS null_vertical,
# MAGIC     COUNT_IF(ngs_final_score IS NULL) AS null_final_score
# MAGIC FROM bronze_combine_results;
# MAGIC
# MAGIC SELECT
# MAGIC     nfl_id,
# MAGIC     COUNT(*) AS record_count
# MAGIC FROM bronze_combine_results
# MAGIC GROUP BY nfl_id
# MAGIC HAVING COUNT(*) > 1;
# MAGIC */

# COMMAND ----------

# MAGIC %sql
# MAGIC CREATE OR REPLACE TABLE silver_combine_results
# MAGIC USING DELTA
# MAGIC AS
# MAGIC SELECT
# MAGIC     draft_year,
# MAGIC     nfl_id,
# MAGIC     TRIM(combine_position) AS combine_position,
# MAGIC     combine_height,
# MAGIC     combine_weight,
# MAGIC     hand_size,
# MAGIC     arm_length,
# MAGIC     wing_span,
# MAGIC     TRY_CAST(ten_yd_split AS DOUBLE) AS ten_yd_split,
# MAGIC     TRY_CAST(forty AS DOUBLE) AS forty,
# MAGIC     TRY_CAST(vertical AS DOUBLE) AS vertical,
# MAGIC     TRY_CAST(broad_jump AS DOUBLE) AS broad_jump,
# MAGIC     TRY_CAST(three_cone AS DOUBLE) AS three_cone,
# MAGIC     TRY_CAST(short_shuttle AS DOUBLE) AS short_shuttle,
# MAGIC     TRY_CAST(bench_reps AS INT) AS bench_reps,
# MAGIC     ngs_athleticism_score,
# MAGIC     TRY_CAST(ngs_college_production_score AS DOUBLE) AS ngs_college_production_score,
# MAGIC     TRY_CAST(ngs_final_score AS DOUBLE) AS ngs_final_score
# MAGIC FROM bronze_combine_results;

# COMMAND ----------

# MAGIC %sql
# MAGIC DESCRIBE TABLE bronze_combine_tracking;
# MAGIC /*-- Exploring the bronze table
# MAGIC SELECT
# MAGIC     COUNT(*) AS total_records,
# MAGIC     COUNT(DISTINCT nfl_id) AS distinct_players,
# MAGIC     COUNT(DISTINCT event_id) AS distinct_events
# MAGIC FROM bronze_combine_tracking;
# MAGIC
# MAGIC SELECT
# MAGIC     COUNT(*) AS total_records,
# MAGIC     COUNT(DISTINCT event_id) AS distinct_event_ids
# MAGIC FROM bronze_combine_tracking;
# MAGIC
# MAGIC SELECT
# MAGIC     drill_type,
# MAGIC     drill_name,
# MAGIC     COUNT(*) AS record_count
# MAGIC FROM bronze_combine_tracking
# MAGIC GROUP BY drill_type, drill_name
# MAGIC ORDER BY record_count DESC;
# MAGIC
# MAGIC SELECT
# MAGIC     COUNT(*) AS total_records,
# MAGIC     COUNT(DISTINCT STRUCT(event_id, nfl_id, time)) AS distinct_tracking_points
# MAGIC FROM bronze_combine_tracking;
# MAGIC
# MAGIC SELECT
# MAGIC     event_id,
# MAGIC     nfl_id,
# MAGIC     time,
# MAGIC     COUNT(*) AS record_count
# MAGIC FROM bronze_combine_tracking
# MAGIC GROUP BY event_id, nfl_id, time
# MAGIC HAVING COUNT(*) > 1
# MAGIC ORDER BY record_count DESC
# MAGIC LIMIT 10;
# MAGIC
# MAGIC SELECT *
# MAGIC FROM bronze_combine_tracking
# MAGIC WHERE event_id = '20250228100500_1740792316357_000'
# MAGIC   AND nfl_id = 58424
# MAGIC   AND time = '2025-03-01T01:25:12.700+00:00';
# MAGIC
# MAGIC SELECT
# MAGIC     COUNT(*) AS total_records,
# MAGIC     COUNT(DISTINCT STRUCT(event_id, entity_type, time))
# MAGIC         AS distinct_tracking_points
# MAGIC FROM bronze_combine_tracking;
# MAGIC
# MAGIC SELECT
# MAGIC     COUNT_IF(nfl_id IS NULL) AS null_nfl_id,
# MAGIC     COUNT_IF(event_id IS NULL) AS null_event_id,
# MAGIC     COUNT_IF(time IS NULL) AS null_time,
# MAGIC     COUNT_IF(drill_name IS NULL) AS null_drill_name,
# MAGIC     COUNT_IF(x IS NULL) AS null_x,
# MAGIC     COUNT_IF(y IS NULL) AS null_y,
# MAGIC     COUNT_IF(s IS NULL) AS null_speed,
# MAGIC     COUNT_IF(a IS NULL) AS null_acceleration
# MAGIC FROM bronze_combine_tracking;
# MAGIC */

# COMMAND ----------

# MAGIC %sql
# MAGIC CREATE OR REPLACE TABLE silver_combine_tracking
# MAGIC USING DELTA
# MAGIC AS
# MAGIC SELECT
# MAGIC     draft_year,
# MAGIC     TRIM(event_id) AS event_id,
# MAGIC     nfl_id,
# MAGIC     TRIM(entity_type) AS entity_type,
# MAGIC     time,
# MAGIC     TRIM(drill_type) AS drill_type,
# MAGIC     TRIM(drill_name) AS drill_name,
# MAGIC     attempt,
# MAGIC     x,
# MAGIC     y,
# MAGIC     s,
# MAGIC     a,
# MAGIC     dis,
# MAGIC     dir
# MAGIC FROM bronze_combine_tracking;

# COMMAND ----------

# MAGIC %sql
# MAGIC DESCRIBE TABLE BRONZE_PLAYER_PLAY;
# MAGIC -- Exploring the bronze table
# MAGIC /*
# MAGIC SELECT
# MAGIC     COUNT(*) AS total_records,
# MAGIC     COUNT(DISTINCT game_id) AS distinct_games,
# MAGIC     COUNT(DISTINCT play_id) AS distinct_plays,
# MAGIC     COUNT(DISTINCT nfl_id) AS distinct_players
# MAGIC FROM bronze_player_play;
# MAGIC
# MAGIC SELECT
# MAGIC     COUNT(*) AS total_records,
# MAGIC     COUNT(DISTINCT STRUCT(game_id, play_id, nfl_id))
# MAGIC         AS distinct_player_plays
# MAGIC FROM bronze_player_play;
# MAGIC
# MAGIC SELECT
# MAGIC     game_id,
# MAGIC     play_id,
# MAGIC     nfl_id,
# MAGIC     COUNT(*) AS record_count
# MAGIC FROM bronze_player_play
# MAGIC GROUP BY game_id, play_id, nfl_id
# MAGIC HAVING COUNT(*) > 1
# MAGIC ORDER BY record_count DESC
# MAGIC LIMIT 10;
# MAGIC
# MAGIC SELECT
# MAGIC     COUNT(*) AS total_records,
# MAGIC     COUNT_IF(game_id NOT RLIKE '^[0-9]+$') AS invalid_game_id,
# MAGIC     COUNT_IF(play_id NOT RLIKE '^[0-9]+$') AS invalid_play_id,
# MAGIC     COUNT_IF(nfl_id IS NULL) AS null_nfl_id
# MAGIC FROM bronze_player_play;
# MAGIC
# MAGIC SELECT *
# MAGIC FROM bronze_player_play
# MAGIC WHERE game_id NOT RLIKE '^[0-9]+$'
# MAGIC LIMIT 5;
# MAGIC */

# COMMAND ----------

volume_path = "/Volumes/final_project_group_8/nfl_big_data_bowl_2027/nfl_big_data_bowl_2027_volume/"
player_play_path = volume_path + "player_play.csv"

test_df = (
    spark.read
    .option("header", True)
    .option("inferSchema", False)
    .option("quote", '"')
    .option("escape", '"')
    .option("multiLine", True)
    .option("mode", "PERMISSIVE")
    .csv(player_play_path)
)

test_df.select(
    "game_id",
    "play_id",
    "nfl_id",
    "play_description"
).show(10, truncate=False)

print("Records:", test_df.count())



# COMMAND ----------

from pyspark.sql.functions import col

test_df.selectExpr(
    "COUNT(*) AS total_records",
    "COUNT_IF(game_id IS NULL) AS null_game_id",
    "COUNT_IF(play_id IS NULL) AS null_play_id",
    "COUNT_IF(nfl_id IS NULL) AS null_nfl_id"
).show()

test_df.groupBy("game_id", "play_id", "nfl_id") \
    .count() \
    .filter(col("count") > 1) \
    .orderBy(col("count").desc()) \
    .show(10, truncate=False)

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT *
# MAGIC FROM bronze_player_play
# MAGIC WHERE game_id NOT RLIKE '^[0-9]+$'
# MAGIC LIMIT 10;
# MAGIC
# MAGIC SELECT
# MAGIC     COUNT(*) AS total_records,
# MAGIC     COUNT_IF(game_id IS NULL) AS null_game_id,
# MAGIC     COUNT_IF(play_id IS NULL) AS null_play_id,
# MAGIC     COUNT_IF(nfl_id IS NULL) AS null_nfl_id,
# MAGIC     COUNT(DISTINCT STRUCT(game_id, play_id, nfl_id)) AS distinct_player_plays
# MAGIC FROM bronze_player_play;
# MAGIC
# MAGIC DESCRIBE bronze_player_play;
# MAGIC
# MAGIC SELECT
# MAGIC     COUNT(*) AS total_records,
# MAGIC     COUNT_IF(pre_snap_home_team_win_probability RLIKE '^-?[0-9]+(\\.[0-9]+)?$') AS numeric_home_probability,
# MAGIC     COUNT_IF(pre_snap_visitor_team_win_probability RLIKE '^-?[0-9]+(\\.[0-9]+)?$') AS numeric_visitor_probability,
# MAGIC     COUNT_IF(penalty_yards RLIKE '^-?[0-9]+$') AS numeric_penalty_yards,
# MAGIC     COUNT_IF(rec_yards RLIKE '^-?[0-9]+$') AS numeric_rec_yards,
# MAGIC     COUNT_IF(rush_yards RLIKE '^-?[0-9]+$') AS numeric_rush_yards
# MAGIC FROM bronze_player_play;
# MAGIC
# MAGIC SELECT DISTINCT penalty_yards
# MAGIC FROM bronze_player_play
# MAGIC ORDER BY penalty_yards;
# MAGIC
# MAGIC SELECT DISTINCT rec_yards
# MAGIC FROM bronze_player_play
# MAGIC ORDER BY rec_yards;
# MAGIC
# MAGIC SELECT DISTINCT rush_yards
# MAGIC FROM bronze_player_play
# MAGIC ORDER BY rush_yards;

# COMMAND ----------

# MAGIC %sql
# MAGIC
# MAGIC CREATE OR REPLACE TABLE silver_player_play
# MAGIC USING DELTA
# MAGIC AS
# MAGIC SELECT
# MAGIC     game_id,
# MAGIC     play_id,
# MAGIC     TRIM(team_abbr) AS team_abbr,
# MAGIC     nfl_id,
# MAGIC     TRIM(lined_up_position) AS lined_up_position,
# MAGIC     play_description,
# MAGIC     quarter,
# MAGIC     down,
# MAGIC     yards_to_go,
# MAGIC     TRIM(possession_team) AS possession_team,
# MAGIC     TRIM(yardline_side) AS yardline_side,
# MAGIC     yardline_number,
# MAGIC     game_clock,
# MAGIC     pre_snap_home_score,
# MAGIC     pre_snap_visitor_score,
# MAGIC     TRIM(play_direction) AS play_direction,
# MAGIC     TRY_CAST(pre_snap_home_team_win_probability AS DOUBLE) AS pre_snap_home_team_win_probability,
# MAGIC     TRY_CAST(pre_snap_visitor_team_win_probability AS DOUBLE) AS pre_snap_visitor_team_win_probability,
# MAGIC     TRY_CAST(home_team_win_probability_added AS DOUBLE) AS home_team_win_probability_added,
# MAGIC     TRY_CAST(visitor_team_win_probility_added AS DOUBLE) AS visitor_team_win_probility_added,
# MAGIC     expected_points_added,
# MAGIC     expected_points,
# MAGIC     TRIM(offense_formation) AS offense_formation,
# MAGIC     TRIM(receiver_alignment) AS receiver_alignment,
# MAGIC     TRIM(pass_result) AS pass_result,
# MAGIC     pass_length,
# MAGIC     play_nullified_by_penalty,
# MAGIC     TRY_CAST(penalty_yards AS INT) AS penalty_yards,
# MAGIC     pre_penalty_yards_gained,
# MAGIC     yards_gained,
# MAGIC     team_coverage_man_zone,
# MAGIC     team_coverage_type,
# MAGIC     in_motion_at_ball_snap,
# MAGIC     target,
# MAGIC     TRY_CAST(rec_yards AS INT) AS rec_yards,
# MAGIC     TRY_CAST(rush_yards AS INT) AS rush_yards,
# MAGIC     TRY_CAST(yards_after_catch AS INT) AS yards_after_catch,
# MAGIC     fumble,
# MAGIC     fumble_lost,
# MAGIC     route_ran,
# MAGIC     TRY_CAST(separation_at_pass_forward AS DOUBLE) AS separation_at_pass_forward,
# MAGIC     TRY_CAST(cushion AS DOUBLE) AS cushion,
# MAGIC     TRY_CAST(expected_yards_after_catch AS DOUBLE) AS expected_yards_after_catch,
# MAGIC     TRY_CAST(dropback_duration AS DOUBLE) AS dropback_duration,
# MAGIC     extended_sack_allowed,
# MAGIC     TRY_CAST(pass_rushers_encountered AS INT) AS pass_rushers_encountered,
# MAGIC     TRY_CAST(peak_pressure_probability_allowed AS DOUBLE) AS peak_pressure_probability_allowed,
# MAGIC     pressure_allowed,
# MAGIC     sack_allowed,
# MAGIC     TRY_CAST(time_to_pressure_allowed AS DOUBLE) AS time_to_pressure_allowed,
# MAGIC     quick_pressure,
# MAGIC     unblocked_pressure,
# MAGIC     blitzing,
# MAGIC     player_get_off,
# MAGIC     sack,
# MAGIC     tackle,
# MAGIC     assist,
# MAGIC     caused_forced_fumble,
# MAGIC     recovered_fumble,
# MAGIC     tackle_for_loss,
# MAGIC     TRY_CAST(time_to_pressure AS DOUBLE) AS time_to_pressure,
# MAGIC     TRY_CAST(time_to_qb_hurry AS DOUBLE) AS time_to_qb_hurry,
# MAGIC     coverage_assignment,
# MAGIC     coverage_assignment_at_snap
# MAGIC FROM bronze_player_play;
# MAGIC

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT
# MAGIC     COUNT(*) AS total_records,
# MAGIC     COUNT(DISTINCT STRUCT(game_id, play_id, nfl_id))
# MAGIC         AS distinct_player_plays
# MAGIC FROM silver_player_play;

# COMMAND ----------

# MAGIC %sql
# MAGIC DESCRIBE bronze_player_career_successes;
# MAGIC
# MAGIC SELECT
# MAGIC     COUNT(*) AS total_records,
# MAGIC     COUNT(DISTINCT nfl_id) AS distinct_players
# MAGIC FROM bronze_player_career_successes;
# MAGIC
# MAGIC SELECT
# MAGIC     COUNT_IF(nfl_id IS NULL) AS null_nfl_id,
# MAGIC     COUNT_IF(career_offensive_snaps IS NULL) AS null_offensive_snaps,
# MAGIC     COUNT_IF(career_defensive_snaps IS NULL) AS null_defensive_snaps,
# MAGIC     COUNT_IF(career_special_teams_snaps IS NULL) AS null_special_teams_snaps,
# MAGIC     COUNT_IF(career_games_active IS NULL) AS null_games_active,
# MAGIC     COUNT_IF(career_games_started IS NULL) AS null_games_started,
# MAGIC     COUNT_IF(ap_all_pro_1st_team IS NULL) AS null_all_pro_first,
# MAGIC     COUNT_IF(ap_all_pro_2nd_team IS NULL) AS null_all_pro_second,
# MAGIC     COUNT_IF(pro_bowl_original_ballot IS NULL) AS null_pro_bowl
# MAGIC FROM bronze_player_career_successes;

# COMMAND ----------

# MAGIC %sql
# MAGIC CREATE OR REPLACE TABLE silver_player_career_successes
# MAGIC USING DELTA
# MAGIC AS
# MAGIC SELECT
# MAGIC     nfl_id,
# MAGIC     career_offensive_snaps,
# MAGIC     career_defensive_snaps,
# MAGIC     career_special_teams_snaps,
# MAGIC     career_games_active,
# MAGIC     career_games_started,
# MAGIC     ap_all_pro_1st_team,
# MAGIC     ap_all_pro_2nd_team,
# MAGIC     pro_bowl_original_ballot
# MAGIC FROM bronze_player_career_successes;

# COMMAND ----------

# MAGIC %sql
# MAGIC DESCRIBE bronze_game_tracking;
# MAGIC
# MAGIC SELECT
# MAGIC     COUNT(*) AS total_records,
# MAGIC     COUNT(DISTINCT game_id) AS distinct_games,
# MAGIC     COUNT(DISTINCT nfl_id) AS distinct_players
# MAGIC FROM bronze_game_tracking;
# MAGIC
# MAGIC SELECT
# MAGIC     COUNT(*) AS total_records,
# MAGIC     COUNT(DISTINCT STRUCT(game_id, play_id, nfl_id, time))
# MAGIC         AS distinct_tracking_records
# MAGIC FROM bronze_game_tracking;
# MAGIC
# MAGIC SELECT
# MAGIC     COUNT_IF(game_id IS NULL) AS null_game_id,
# MAGIC     COUNT_IF(play_id IS NULL) AS null_play_id,
# MAGIC     COUNT_IF(nfl_id IS NULL) AS null_nfl_id,
# MAGIC     COUNT_IF(time IS NULL) AS null_time,
# MAGIC     COUNT_IF(x IS NULL) AS null_x,
# MAGIC     COUNT_IF(y IS NULL) AS null_y
# MAGIC FROM bronze_game_tracking;

# COMMAND ----------

# MAGIC %sql
# MAGIC CREATE OR REPLACE TABLE silver_game_tracking
# MAGIC USING DELTA
# MAGIC AS
# MAGIC SELECT
# MAGIC     game_id,
# MAGIC     play_id,
# MAGIC     nfl_id,
# MAGIC     time,
# MAGIC     x,
# MAGIC     y,
# MAGIC     s,
# MAGIC     a,
# MAGIC     dis,
# MAGIC     o,
# MAGIC     dir,
# MAGIC     event,
# MAGIC     season
# MAGIC FROM bronze_game_tracking;

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT COUNT(*) AS total_records
# MAGIC FROM silver_game_tracking;

# COMMAND ----------

# MAGIC %sql
# MAGIC SHOW TABLES IN final_project_group_8.nfl_big_data_bowl_2027;

# COMMAND ----------

# MAGIC %sql
# MAGIC select * from silver_player_play
# MAGIC --inner join games_dim on players_dim.nfl_id = games_dim.nfl_id
# MAGIC
# MAGIC
# MAGIC
# MAGIC