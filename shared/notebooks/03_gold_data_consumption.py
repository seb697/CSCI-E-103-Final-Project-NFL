# Databricks notebook source
spark.sql("USE CATALOG final_project_group_8")
spark.sql("USE SCHEMA nfl_big_data_bowl_2027")


# COMMAND ----------

# MAGIC %sql
# MAGIC CREATE OR REPLACE TABLE players_dim
# MAGIC USING DELTA
# MAGIC AS
# MAGIC SELECT
# MAGIC     p.nfl_id,
# MAGIC     p.display_name,
# MAGIC     p.draft_year,
# MAGIC     p.nfl_position,
# MAGIC     p.birth_date,
# MAGIC     p.college_name,
# MAGIC     p.college_conference,
# MAGIC     p.draft_round,
# MAGIC     p.draft_pick_within_round,
# MAGIC     p.draft_overall_pick,
# MAGIC     c.combine_position,
# MAGIC     c.combine_height,
# MAGIC     c.combine_weight,
# MAGIC     c.hand_size,
# MAGIC     c.arm_length,
# MAGIC     c.wing_span,
# MAGIC     c.ten_yd_split,
# MAGIC     c.forty,
# MAGIC     c.vertical,
# MAGIC     c.broad_jump,
# MAGIC     c.three_cone,
# MAGIC     c.short_shuttle,
# MAGIC     c.bench_reps,
# MAGIC     c.ngs_athleticism_score,
# MAGIC     c.ngs_college_production_score,
# MAGIC     c.ngs_final_score,
# MAGIC     cs.career_offensive_snaps,
# MAGIC     cs.career_defensive_snaps,
# MAGIC     cs.career_special_teams_snaps,
# MAGIC     cs.career_games_active,
# MAGIC     cs.career_games_started,
# MAGIC     cs.ap_all_pro_1st_team,
# MAGIC     cs.ap_all_pro_2nd_team,
# MAGIC     cs.pro_bowl_original_ballot
# MAGIC FROM silver_players p
# MAGIC INNER JOIN silver_combine_results c
# MAGIC     ON p.nfl_id = c.nfl_id
# MAGIC INNER JOIN silver_player_career_successes cs
# MAGIC     ON p.nfl_id = cs.nfl_id;

# COMMAND ----------

# MAGIC %sql
# MAGIC CREATE OR REPLACE TABLE games_dim
# MAGIC USING DELTA
# MAGIC AS
# MAGIC SELECT
# MAGIC     game_id,
# MAGIC     game_key,
# MAGIC     season,
# MAGIC     season_type,
# MAGIC     week,
# MAGIC     home_team_abbr,
# MAGIC     visitor_team_abbr
# MAGIC FROM silver_games;

# COMMAND ----------

# MAGIC %sql
# MAGIC -- CREATE OR REPLACE TABLE gold_wr_routes_sree
# MAGIC -- USING DELTA
# MAGIC -- AS
# MAGIC -- SELECT
# MAGIC --     TRY_CAST(p.game_id AS BIGINT) AS game_id,
# MAGIC --     TRY_CAST(p.play_id AS BIGINT) AS play_id,
# MAGIC --     p.nfl_id,
# MAGIC --     pl.nfl_position,
# MAGIC --     TRY_CAST(p.separation_at_pass_forward AS DOUBLE) AS separation,
# MAGIC --     COALESCE(p.route_ran, 'NA') AS route_ran,
# MAGIC --     COALESCE(p.team_coverage_man_zone, 'NA') AS team_coverage_man_zone,
# MAGIC --     COALESCE(p.team_coverage_type, 'NA') AS team_coverage_type,
# MAGIC --     COALESCE(p.lined_up_position, 'NA') AS lined_up_position,
# MAGIC --     COALESCE(p.offense_formation, 'NA') AS offense_formation,
# MAGIC --     COALESCE(p.receiver_alignment, 'NA') AS receiver_alignment,
# MAGIC --     TRY_CAST(p.cushion AS DOUBLE) AS cushion,
# MAGIC --     TRY_CAST(p.down AS INT) AS down,
# MAGIC --     TRY_CAST(p.yards_to_go AS INT) AS yards_to_go,
# MAGIC --     TRY_CAST(p.quarter AS INT) AS quarter,
# MAGIC --     CASE
# MAGIC --         WHEN p.yardline_side = p.possession_team
# MAGIC --         THEN 100 - TRY_CAST(p.yardline_number AS DOUBLE)
# MAGIC --         ELSE TRY_CAST(p.yardline_number AS DOUBLE)
# MAGIC --     END AS yards_to_endzone,
# MAGIC --     TRY_CAST(p.pre_snap_home_score AS DOUBLE)
# MAGIC --       - TRY_CAST(p.pre_snap_visitor_score AS DOUBLE)
# MAGIC --       AS home_score_diff,
# MAGIC --     CASE LOWER(CAST(p.in_motion_at_ball_snap AS STRING))
# MAGIC --         WHEN 'true' THEN 1.0
# MAGIC --         WHEN 'false' THEN 0.0
# MAGIC --     END AS motion
# MAGIC -- FROM silver_player_play p
# MAGIC -- INNER JOIN silver_players pl
# MAGIC --     ON p.nfl_id = pl.nfl_id
# MAGIC -- WHERE pl.nfl_position = 'WR'
# MAGIC --   AND TRY_CAST(p.separation_at_pass_forward AS DOUBLE) IS NOT NULL
# MAGIC --   AND TRY_CAST(p.game_id AS BIGINT) IS NOT NULL
# MAGIC --   AND TRY_CAST(p.play_id AS BIGINT) IS NOT NULL;

# COMMAND ----------

# MAGIC %md
# MAGIC ### gold_wr_routes
# MAGIC
# MAGIC This is a table that list all the routes ran within a game that had spearation. Each row will have the route run in the game for both WR or TE and additional information on the play. The reason why we are including TE in this is so that our model can receive additional play context for routes.
# MAGIC
# MAGIC | Column | Meaning |
# MAGIC |---|---|
# MAGIC |game_id, play_id, nfl_id| keys all BIG INT|
# MAGIC |combine_position | WR, TE|
# MAGIC | separation | `separation_at_pass_forward` stored as DOUBLE (in yards)|
# MAGIC |route_ran, team_coverage_man_zone, team_coverage_type, lined_up_position, offense_formation, receiver_alignment| comes from the silver table|
# MAGIC |cushion, down, yards_to_go, quarter| NUMERIC|
# MAGIC |yards_to_endzone| Calculated as (100 − yardline_number when yardline_side = possession_team), otherwise yardline_number| 
# MAGIC |score_diff| Calculated as (pre_snap_home_score − pre_snap_visitor_score)|
# MAGIC |motion|1.0 if in_motion_at_ball_snap is true, 0.0 if false, null otherwise|
# MAGIC
# MAGIC

# COMMAND ----------

# DBTITLE 1,gold_wr_routes
# MAGIC %sql
# MAGIC  CREATE OR REPLACE TABLE gold_wr_routes
# MAGIC  USING DELTA
# MAGIC  AS
# MAGIC  SELECT
# MAGIC      TRY_CAST(p.game_id AS BIGINT)                          AS game_id,
# MAGIC      TRY_CAST(p.play_id AS BIGINT)                          AS play_id,
# MAGIC      p.nfl_id,
# MAGIC      c.combine_position,
# MAGIC      TRY_CAST(p.separation_at_pass_forward AS DOUBLE)       AS separation,
# MAGIC      COALESCE(p.route_ran, 'NA')                            AS route_ran,
# MAGIC      COALESCE(p.team_coverage_man_zone, 'NA')               AS team_coverage_man_zone,
# MAGIC      COALESCE(p.team_coverage_type, 'NA')                   AS team_coverage_type,
# MAGIC      COALESCE(p.lined_up_position, 'NA')                    AS lined_up_position,
# MAGIC      COALESCE(p.offense_formation, 'NA')                    AS offense_formation,
# MAGIC      COALESCE(p.receiver_alignment, 'NA')                   AS receiver_alignment,
# MAGIC      TRY_CAST(p.cushion AS DOUBLE)                          AS cushion,
# MAGIC      TRY_CAST(p.down AS DOUBLE)                             AS down,
# MAGIC      TRY_CAST(p.yards_to_go AS DOUBLE)                      AS yards_to_go,
# MAGIC      TRY_CAST(p.quarter AS DOUBLE)                          AS quarter,
# MAGIC      CASE WHEN p.yardline_side = p.possession_team
# MAGIC           THEN 100 - TRY_CAST(p.yardline_number AS DOUBLE)
# MAGIC           ELSE TRY_CAST(p.yardline_number AS DOUBLE) END     AS yards_to_endzone,
# MAGIC      TRY_CAST(p.pre_snap_home_score AS DOUBLE)
# MAGIC        - TRY_CAST(p.pre_snap_visitor_score AS DOUBLE)       AS score_diff,
# MAGIC      CAST(CASE LOWER(CAST(p.in_motion_at_ball_snap AS STRING))
# MAGIC           WHEN 'true' THEN 1 WHEN 'false' THEN 0 END AS DOUBLE) AS motion
# MAGIC  FROM silver_player_play p
# MAGIC  INNER JOIN silver_combine_results c
# MAGIC      ON p.nfl_id = c.nfl_id
# MAGIC  WHERE c.combine_position IN ('WR', 'TE') -- Including TEs actually helps because it helps my LGBM model learn more routes and give more context but the final model will be on WRs only --
# MAGIC    AND TRY_CAST(p.separation_at_pass_forward AS DOUBLE) IS NOT NULL
# MAGIC    AND TRY_CAST(p.game_id AS BIGINT) IS NOT NULL
# MAGIC    AND TRY_CAST(p.play_id AS BIGINT) IS NOT NULL;

# COMMAND ----------

# MAGIC %md
# MAGIC ## gold_wr_combine_break_attempts
# MAGIC
# MAGIC In this table it capture all of the speed readings of each Combine route drill attempt.
# MAGIC
# MAGIC
# MAGIC | Column |  Meaning |
# MAGIC |---|---|
# MAGIC | `entry_speed` | how fast he was going into the break |
# MAGIC | `speed_retained` | share of that speed still left at the plant (1 = didn't slow at all) |
# MAGIC | `peak_decel` | hardest braking |
# MAGIC | `decel_time` | seconds from top speed to the plant |
# MAGIC | `peak_reaccel` | strongest burst back to speed |
# MAGIC | `speed_regained_1s` | speed gained in the first second after the plant |
# MAGIC | `turn_angle` | how many degrees he turned |
# MAGIC | `peak_lateral_accel` | sideways force through the turn (how hard he leans into it) |
# MAGIC | `path_efficiency` | straight-line distance ÷ distance actually run (1 = no wasted steps) |
# MAGIC | `stop_distance` | yards covered while braking |
# MAGIC
# MAGIC

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT
# MAGIC     entity_type,
# MAGIC     drill_type,
# MAGIC     drill_name,
# MAGIC     COUNT(*) AS records,
# MAGIC     COUNT(DISTINCT event_id) AS events,
# MAGIC     COUNT(DISTINCT nfl_id) AS players
# MAGIC FROM final_project_group_8.nfl_big_data_bowl_2027.silver_combine_tracking WHERE drill_type = 'SKILL_DRILLS_WR' AND entity_type = 'PLAYER'
# MAGIC GROUP BY
# MAGIC     entity_type,
# MAGIC     drill_type,
# MAGIC     drill_name
# MAGIC ORDER BY
# MAGIC     drill_type,
# MAGIC     entity_type,
# MAGIC     drill_name;

# COMMAND ----------

# MAGIC %sql
# MAGIC select * from gold_wr_combine_break_attempts

# COMMAND ----------

# MAGIC %pip install polars
# MAGIC import polars as pl
# MAGIC import numpy as np
# MAGIC
# MAGIC ROUTES = [
# MAGIC     "CURL_ROUTE_RIGHT", 
# MAGIC     "COMEBACK_ROUTE_RIGHT", 
# MAGIC     "SPEED_OUT_ROUTE_LEFT", 
# MAGIC     "SPEED_OUT_LEFT",
# MAGIC     "DAGGER_ROUTE_LEFT", 
# MAGIC     "POST_CORNER_ROUTE_LEFT", 
# MAGIC     "POST_CORNER_ROUTE_RIGHT",
# MAGIC     "SLOT_STRIKE_ROUTE_LEFT", 
# MAGIC     "SLOT_SAIL_ROUTE_RIGHT"
# MAGIC ]
# MAGIC
# MAGIC route_list = ', '.join(f"'{route}'" for route in ROUTES)
# MAGIC

# COMMAND ----------

# DBTITLE 1,gold_wr_combine_break_attempts
cb_frames = pl.from_pandas(spark.sql(
    f"""
    SELECT 
        'combine' AS source,
        event_id AS segment_id,
        nfl_id,
        drill_name AS route,
        time, x, y, s, dir
    FROM 
    silver_combine_tracking
    WHERE entity_type = 'PLAYER'
    AND drill_type = 'SKILL_DRILLS_WR'
    AND drill_name IN ({route_list})        
    
    """
).toPandas())

cb_frames = cb_frames.sort(["source", "segment_id", "nfl_id", "time"])
                
rows = []
for (source, segment_id, nfl_id), g in cb_frames.partition_by(
    ["source", "segment_id", "nfl_id"], as_dict=True, maintain_order=True
).items():
    speed = g.with_columns(
        pl.col("s").rolling_mean(window_size=3, center=True, min_samples=1)
    )["s"].to_numpy()                                # smooth sensor noise
    direction = g["dir"].cast(pl.Float64).to_numpy()
    xs, ys = g["x"].cast(pl.Float64).to_numpy(), g["y"].cast(pl.Float64).to_numpy()
    accel = np.gradient(speed, 0.1)                                         # yd/s^2 negative = braking
    n = len(speed)
    row = {"source": source, "segment_id": segment_id, "nfl_id": int(nfl_id), "route": g["route"][0],
           "game_id": g["game_id"][0] if "game_id" in g.columns else None,
           "play_id": g["play_id"][0] if "play_id" in g.columns else None, "has_break": 0}

    
    best_drop, start, bottom = 0.0, -1, -1
    for i in range(n):
        if speed[i] < 4.0:
            continue
        j = i + int(np.argmin(speed[i:min(n, i + 25)]))
        if speed[i] - speed[j] > best_drop:
            best_drop, start, bottom = speed[i] - speed[j], i, j
    if start >= 0:                                   
        while start > 0 and speed[start - 1] >= speed[start]:
            start -= 1
        best_drop = speed[start] - speed[bottom]

    if best_drop >= 1.0 and bottom > start:          # a real break
        after = min(n - 1, bottom + 10)              # 1 s after the plant
        pre = np.radians(direction[max(0, start - 3):start + 1])
        post = np.radians(direction[min(n - 1, bottom + 3):min(n, bottom + 6)])
        heading_pre = np.degrees(np.angle(np.exp(1j * pre).mean()))
        heading_post = np.degrees(np.angle(np.exp(1j * post).mean())) if len(post) else np.nan
        turn = abs((heading_post - heading_pre + 180) % 360 - 180)
        lo, hi = max(1, start - 5), min(n - 1, bottom + 10)
        heading_change = np.radians(np.abs((np.diff(direction) + 180) % 360 - 180))
        lateral = (speed[1:] * heading_change / 0.1)[lo - 1:hi]
        lateral = lateral[speed[lo:hi + 1][:len(lateral)] > 1.5]
        path_len = np.hypot(np.diff(xs[lo:hi + 1]), np.diff(ys[lo:hi + 1])).sum()
        straight = np.hypot(xs[hi] - xs[lo], ys[hi] - ys[lo])
        row.update(has_break=1,
                   entry_speed=speed[start],
                   min_speed=speed[bottom],
                   speed_retained=speed[bottom] / speed[start],
                   peak_decel=-accel[start:bottom + 1].min(),
                   decel_time=(bottom - start) * 0.1,
                   peak_reaccel=accel[bottom:after + 1].max() if after > bottom else np.nan,
                   speed_regained_1s=speed[after] - speed[bottom],
                   turn_angle=turn,
                   peak_lateral_accel=np.nanpercentile(lateral, 90) if len(lateral) else np.nan,
                   path_efficiency=straight / path_len if path_len > 0 else np.nan,
                   stop_distance=np.hypot(xs[bottom] - xs[start], ys[bottom] - ys[start]))
    rows.append(row)

breaks = pl.DataFrame(rows, infer_schema_length=None)
METRICS = ["entry_speed", "speed_retained", "peak_decel", "decel_time", "peak_reaccel", "speed_regained_1s",
           "peak_lateral_accel", "path_efficiency", "stop_distance"]

combine_breaks = breaks.filter(pl.col("source") == "combine").drop(["game_id", "play_id"])

(spark.createDataFrame(combine_breaks.to_pandas()).write.mode("overwrite").option("overwriteSchema", "true")
      .saveAsTable("gold_wr_combine_break_attempts"))


# COMMAND ----------

# MAGIC %md
# MAGIC ## gold_wr_nfl_games_break_attempts
# MAGIC Similar to the `gold_wr_combine_break_attempts` table it captures the routes details of a receiver during a NFL game. This records from the moment the play starts (snap) and end the moment the ball is thrown. This table as similar columns as `gold_wr_combine_break_attempts`.
# MAGIC

# COMMAND ----------

nfl_frames = pl.from_pandas(spark.sql("""
        WITH wr_routes AS (            -- every route run by a receiver in our cohort
        SELECT CAST(p.game_id AS BIGINT) AS game_id, CAST(p.play_id AS BIGINT) AS play_id, p.nfl_id, p.route_ran
        FROM silver_player_play p
        JOIN silver_combine_results c ON p.nfl_id = c.nfl_id
        WHERE c.combine_position = 'WR' AND p.route_ran IS NOT NULL AND p.route_ran <> 'SCREEN'
    ),
    snap_and_throw AS (            -- time of the snap and of the throw on each play
        SELECT game_id, play_id, nfl_id,
               MIN(CASE WHEN event = 'ball_snap'    THEN time END) AS t_snap,
               MIN(CASE WHEN event = 'pass_forward' THEN time END) AS t_throw
        FROM silver_game_tracking
        GROUP BY game_id, play_id, nfl_id
    )
    SELECT 'game' AS source,
           CONCAT(CAST(g.game_id AS STRING), '-', CAST(g.play_id AS STRING)) AS segment_id,
           g.nfl_id, r.route_ran AS route, g.game_id, g.play_id,
           g.time, g.x, g.y, g.s, g.dir
    FROM silver_game_tracking g
    JOIN wr_routes r      ON g.game_id = r.game_id AND g.play_id = r.play_id AND g.nfl_id = r.nfl_id
    JOIN snap_and_throw m ON g.game_id = m.game_id AND g.play_id = m.play_id AND g.nfl_id = m.nfl_id
    WHERE m.t_snap IS NOT NULL AND m.t_throw IS NOT NULL
      AND g.time BETWEEN m.t_snap AND m.t_throw                       
                       
""").toPandas())


nfl_frames = nfl_frames.sort(["source", "segment_id", "nfl_id", "time"])
                
rows = []
for (source, segment_id, nfl_id), g in nfl_frames.partition_by(
    ["source", "segment_id", "nfl_id"], as_dict=True, maintain_order=True
).items():
    speed = g.with_columns(
        pl.col("s").rolling_mean(window_size=3, center=True, min_samples=1)
    )["s"].to_numpy()                                # smooth sensor noise
    direction = g["dir"].cast(pl.Float64).to_numpy()
    xs, ys = g["x"].cast(pl.Float64).to_numpy(), g["y"].cast(pl.Float64).to_numpy()
    accel = np.gradient(speed, 0.1)                                         # yd/s^2 negative = braking
    n = len(speed)
    row = {"source": source, "segment_id": segment_id, "nfl_id": int(nfl_id), "route": g["route"][0],
           "game_id": g["game_id"][0] if "game_id" in g.columns else None,
           "play_id": g["play_id"][0] if "play_id" in g.columns else None, "has_break": 0}

    
    best_drop, start, bottom = 0.0, -1, -1
    for i in range(n):
        if speed[i] < 4.0:
            continue
        j = i + int(np.argmin(speed[i:min(n, i + 25)]))
        if speed[i] - speed[j] > best_drop:
            best_drop, start, bottom = speed[i] - speed[j], i, j
    if start >= 0:                                   
        while start > 0 and speed[start - 1] >= speed[start]:
            start -= 1
        best_drop = speed[start] - speed[bottom]

    if best_drop >= 1.0 and bottom > start:          # a real break
        after = min(n - 1, bottom + 10)              # 1 s after the plant
        pre = np.radians(direction[max(0, start - 3):start + 1])
        post = np.radians(direction[min(n - 1, bottom + 3):min(n, bottom + 6)])
        heading_pre = np.degrees(np.angle(np.exp(1j * pre).mean()))
        heading_post = np.degrees(np.angle(np.exp(1j * post).mean())) if len(post) else np.nan
        turn = abs((heading_post - heading_pre + 180) % 360 - 180)
        lo, hi = max(1, start - 5), min(n - 1, bottom + 10)
        heading_change = np.radians(np.abs((np.diff(direction) + 180) % 360 - 180))
        lateral = (speed[1:] * heading_change / 0.1)[lo - 1:hi]
        lateral = lateral[speed[lo:hi + 1][:len(lateral)] > 1.5]
        path_len = np.hypot(np.diff(xs[lo:hi + 1]), np.diff(ys[lo:hi + 1])).sum()
        straight = np.hypot(xs[hi] - xs[lo], ys[hi] - ys[lo])
        row.update(has_break=1,
                   entry_speed=speed[start],
                   min_speed=speed[bottom],
                   speed_retained=speed[bottom] / speed[start],
                   peak_decel=-accel[start:bottom + 1].min(),
                   decel_time=(bottom - start) * 0.1,
                   peak_reaccel=accel[bottom:after + 1].max() if after > bottom else np.nan,
                   speed_regained_1s=speed[after] - speed[bottom],
                   turn_angle=turn,
                   peak_lateral_accel=np.nanpercentile(lateral, 90) if len(lateral) else np.nan,
                   path_efficiency=straight / path_len if path_len > 0 else np.nan,
                   stop_distance=np.hypot(xs[bottom] - xs[start], ys[bottom] - ys[start]))
    rows.append(row)

breaks = pl.DataFrame(rows, infer_schema_length=None)
METRICS = ["entry_speed", "speed_retained", "peak_decel", "decel_time", "peak_reaccel", "speed_regained_1s",
           "peak_lateral_accel", "path_efficiency", "stop_distance"]

nfl_breaks = breaks.filter(pl.col("source") == "game").drop(["game_id", "play_id"])

(spark.createDataFrame(nfl_breaks.to_pandas()).write.mode("overwrite").option("overwriteSchema", "true")
      .saveAsTable("gold_wr_nfl_games_break_attempts"))


# COMMAND ----------

# MAGIC %md
# MAGIC # gold_wr_combine_break__profile
# MAGIC This table is to capture the receivers break measurements and average. It records whether breaks are gentle or hard, average attempts with each drill and etc.
# MAGIC
# MAGIC |Column|Purpose|
# MAGIC |---|---|
# MAGIC |nfl_id	| key|
# MAGIC |brk_entry_speed|	How fast he runs into his cuts|
# MAGIC |brk_speed_retained	|How much of his speed he keeps through the cut (higher = smoother)|
# MAGIC |brk_peak_decel	|How hard he brakes before turning|
# MAGIC |brk_decel_time	|How long his slowdown takes, from top speed to planting his foot|
# MAGIC |brk_peak_reaccel	|How explosively he speeds back up after the cut|
# MAGIC |brk_speed_regained_1s|	How much speed he gets back in the first second after the cut|
# MAGIC |brk_peak_lateral_accel	|How hard he leans into the turn (sideways force)|
# MAGIC |brk_path_efficiency|	How direct his path through the cut is (higher = fewer wasted steps)|
# MAGIC |brk_stop_distance|	How much ground he covers while slowing down|
# MAGIC |brk_routes	|How many different drills his profile is based on (more = more reliable)|
# MAGIC |break_flow|	A single "smooth break" score: (speed kept + path efficiency − hardest braking) ÷ 3|
# MAGIC
# MAGIC

# COMMAND ----------

# DBTITLE 1,gold_wr_combine_break__profile
METRICS = [
    "entry_speed",
    "speed_retained",
    "peak_decel",
    "decel_time",
    "peak_reaccel",
    "speed_regained_1s",
    "peak_lateral_accel",
    "path_efficiency",
    "stop_distance",
]

cb = (
    combine_breaks
    .filter(pl.col("has_break") == 1)
    .with_columns(pl.col(METRICS).fill_nan(None))
    .with_columns(
        pl.col("route")
        .replace({
            "SPEED_OUT_LEFT": "SPEED_OUT",
            "SPEED_OUT_ROUTE_LEFT": "SPEED_OUT",
        })
        .alias("route_family")
    )
)

# average metrics per player and route family
per_drill = (
    cb
    .group_by(["nfl_id", "route_family"])
    .agg(pl.col(METRICS).mean())
)

#  z-score of each route family
per_drill = per_drill.with_columns(
    (
        (
            pl.col(METRICS)
            - pl.col(METRICS).mean().over("route_family")
        )
        / pl.col(METRICS).std().over("route_family")
    ).fill_nan(None)
)

# aggregate and count route families 
profile = (
    per_drill
    .group_by("nfl_id")
    .agg(
        pl.col(METRICS).mean().name.prefix("brk_"),
        pl.len().cast(pl.Int64).alias("brk_routes"),
    )
    .with_columns(
        (
            (
                pl.col("brk_speed_retained")
                + pl.col("brk_path_efficiency")
                - pl.col("brk_peak_decel")
            ) / 3
        ).alias("break_flow")
    )
)

(
    spark.createDataFrame(profile.to_pandas())
    .write
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable("gold_wr_combine_break__profile")
)

print(f"gold_wr_break_profile: {profile.height} receivers")


# COMMAND ----------

# MAGIC %md
# MAGIC

# COMMAND ----------

# MAGIC %md
# MAGIC