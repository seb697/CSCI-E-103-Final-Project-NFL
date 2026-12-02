# Databricks notebook source
# MAGIC %md
# MAGIC ### 05 — BI dashboard analytics
# MAGIC Gold-first reporting for NFL scouting. Includes WR and TE Combine participants; position filters distinguish them. Internal unrestricted reporting only. ML sections automatically skip missing dependencies. Minimum 30 routes for leaderboard and route comparisons is a proposed reporting threshold.
# MAGIC
# MAGIC ML sources are resolved from the default schema first, with project-schema fallback. Reporting views remain in the project schema. No ML tables are copied or modified.

# COMMAND ----------

spark.sql("USE CATALOG final_project_group_8")
spark.sql("USE SCHEMA nfl_big_data_bowl_2027")
display(spark.sql("SHOW TABLES"))

# COMMAND ----------

# Resolve ML sources across both schemas without copying or overwriting other tables.
PROJECT = "final_project_group_8.nfl_big_data_bowl_2027"
ML_SCHEMA = "final_project_group_8.default"
ML_NAMES = ["ml_route_separation", "ml_wr_soe", "ml_wr_separation_value", "ml_wr_model_table", "ml_wr_model_results", "ml_wr_separation_predictions", "ml_wr_eval_quintiles"]
ml_sources = {}
for name in ML_NAMES:
    candidates = [f"{ML_SCHEMA}.{name}", f"{PROJECT}.{name}"]
    found = [path for path in candidates if spark.catalog.tableExists(path)]
    if found:
        ml_sources[name] = found[0]
        print(f"{name}: {found[0]}")
        if len(found) > 1:
            print("  Both schemas contain this name; using default (confirmed ML output location).")
    else:
        print(f"{name}: not available yet")

import re
def resolve_ml_sql(query):
    return re.sub(r"\bml_[a-z_]+\b", lambda match: ml_sources.get(match.group(0), match.group(0)), query)

# COMMAND ----------

display(spark.sql("SELECT game_id, play_id, nfl_id, COUNT(*) AS n FROM gold_wr_routes GROUP BY 1,2,3 HAVING COUNT(*) > 1 LIMIT 20"))
display(spark.sql("SELECT nfl_id, COUNT(*) AS n FROM players_dim GROUP BY 1 HAVING COUNT(*) > 1 LIMIT 20"))

# COMMAND ----------

# MAGIC %md
# MAGIC ### bi_gold_overview

# COMMAND ----------

spark.sql('CREATE OR REPLACE VIEW bi_gold_overview AS SELECT COUNT(DISTINCT nfl_id) AS total_receivers, COUNT(DISTINCT game_id) AS total_games, COUNT(*) AS total_routes, AVG(separation) AS avg_separation, AVG(cushion) AS avg_cushion FROM gold_wr_routes')
display(spark.table('bi_gold_overview').limit(20))

# COMMAND ----------

# MAGIC %md
# MAGIC ### bi_gold_route_effectiveness

# COMMAND ----------

spark.sql("CREATE OR REPLACE VIEW bi_gold_route_effectiveness AS SELECT route_ran, combine_position, COUNT(*) AS total_routes, COUNT(DISTINCT nfl_id) AS total_receivers, AVG(separation) AS avg_separation, AVG(cushion) AS avg_cushion, STDDEV(separation) AS separation_stddev FROM gold_wr_routes WHERE route_ran NOT IN ('NA','SCREEN') GROUP BY 1,2 HAVING COUNT(*) >= 30")
display(spark.table('bi_gold_route_effectiveness').limit(20))

# COMMAND ----------

# MAGIC %md
# MAGIC ### bi_gold_receiver_performance

# COMMAND ----------

spark.sql('CREATE OR REPLACE VIEW bi_gold_receiver_performance AS WITH r AS (SELECT nfl_id, combine_position, COUNT(*) AS total_routes, COUNT(DISTINCT game_id) AS total_games, AVG(separation) AS avg_separation, AVG(cushion) AS avg_cushion, MAX(separation) AS max_separation FROM gold_wr_routes GROUP BY 1,2 HAVING COUNT(*) >= 30), p AS (SELECT nfl_id, MAX(display_name) AS display_name, MAX(draft_year) AS draft_year, MAX(combine_height) AS combine_height, MAX(combine_weight) AS combine_weight, MAX(forty) AS forty FROM players_dim GROUP BY nfl_id) SELECT r.*, p.display_name, p.draft_year, p.combine_height, p.combine_weight, p.forty FROM r LEFT JOIN p USING(nfl_id)')
display(spark.table('bi_gold_receiver_performance').limit(20))

# COMMAND ----------

# MAGIC %md
# MAGIC ### bi_gold_coverage_effectiveness

# COMMAND ----------

spark.sql("CREATE OR REPLACE VIEW bi_gold_coverage_effectiveness AS SELECT team_coverage_man_zone, team_coverage_type, COUNT(*) AS total_routes, AVG(separation) AS avg_separation, AVG(cushion) AS avg_cushion FROM gold_wr_routes WHERE team_coverage_man_zone != 'NA' GROUP BY 1,2 HAVING COUNT(*) >= 30")
display(spark.table('bi_gold_coverage_effectiveness').limit(20))

# COMMAND ----------

# MAGIC %md
# MAGIC ### bi_gold_combine_analytics

# COMMAND ----------

spark.sql('CREATE OR REPLACE VIEW bi_gold_combine_analytics AS SELECT route, COUNT(*) AS total_attempts, COUNT(DISTINCT nfl_id) AS total_receivers, AVG(entry_speed) AS avg_entry_speed, AVG(speed_retained)*100 AS avg_speed_retained_pct, AVG(peak_decel) AS avg_peak_decel, AVG(peak_reaccel) AS avg_peak_reaccel, AVG(path_efficiency)*100 AS avg_path_efficiency_pct, AVG(turn_angle) AS avg_turn_angle FROM gold_wr_combine_break_attempts WHERE CAST(has_break AS BOOLEAN) GROUP BY route')
display(spark.table('bi_gold_combine_analytics').limit(20))

# COMMAND ----------

# MAGIC %md
# MAGIC ### bi_gold_movement_comparison

# COMMAND ----------

spark.sql("CREATE OR REPLACE VIEW bi_gold_movement_comparison AS SELECT 'Combine' AS context, route, COUNT(*) AS attempts, AVG(entry_speed) AS avg_entry_speed, AVG(speed_retained)*100 AS speed_retained_pct, AVG(peak_decel) AS avg_peak_decel, AVG(peak_reaccel) AS avg_peak_reaccel FROM gold_wr_combine_break_attempts WHERE CAST(has_break AS BOOLEAN) GROUP BY route UNION ALL SELECT 'NFL' AS context, route, COUNT(*) AS attempts, AVG(entry_speed), AVG(speed_retained)*100, AVG(peak_decel), AVG(peak_reaccel) FROM gold_wr_nfl_games_break_attempts WHERE CAST(has_break AS BOOLEAN) GROUP BY route")
display(spark.table('bi_gold_movement_comparison').limit(20))

# COMMAND ----------

# MAGIC %md
# MAGIC ### Separation bands
# MAGIC Only matched routes with known target status enter the target-rate denominator; catch rate uses targeted routes with known complete/incomplete/intercepted outcomes. Gold route cohort is not necessarily identical to the ML cohort.

# COMMAND ----------

# MAGIC %md
# MAGIC ### bi_gold_separation_bands

# COMMAND ----------

spark.sql("CREATE OR REPLACE VIEW bi_gold_separation_bands AS WITH r AS (SELECT game_id,play_id,nfl_id,AVG(separation) AS separation FROM gold_wr_routes WHERE separation >= 0 GROUP BY 1,2,3), o AS (SELECT TRY_CAST(game_id AS BIGINT) AS game_id, TRY_CAST(play_id AS BIGINT) AS play_id,nfl_id, MAX(CASE LOWER(CAST(target AS STRING)) WHEN 'true' THEN 1 WHEN 'false' THEN 0 END) AS targeted, MAX(CASE WHEN pass_result='C' THEN 1 WHEN pass_result IN ('I','IN') THEN 0 END) AS caught FROM silver_player_play GROUP BY 1,2,3), b AS (SELECT CASE WHEN separation < 1 THEN 1 WHEN separation < 2 THEN 2 WHEN separation < 3 THEN 3 WHEN separation < 5 THEN 4 ELSE 5 END AS band_order, targeted,caught FROM r INNER JOIN o USING(game_id,play_id,nfl_id)) SELECT band_order, CASE band_order WHEN 1 THEN '0–1 yd' WHEN 2 THEN '1–2 yd' WHEN 3 THEN '2–3 yd' WHEN 4 THEN '3–5 yd' ELSE '5+ yd' END AS separation_band, COUNT(*) AS routes, COUNT(targeted) AS known_target_routes, SUM(targeted) AS targets, COUNT(CASE WHEN targeted=1 THEN caught END) AS known_target_outcomes, AVG(targeted)*100 AS target_rate_pct, AVG(CASE WHEN targeted=1 THEN caught END)*100 AS catch_rate_pct FROM b GROUP BY band_order")
display(spark.table('bi_gold_separation_bands').limit(20))

# COMMAND ----------

display(spark.sql("SELECT target, pass_result, COUNT(*) AS n FROM silver_player_play GROUP BY 1,2 ORDER BY n DESC"))
display(spark.sql("SELECT DISTINCT team_abbr FROM silver_player_play ORDER BY team_abbr"))

# COMMAND ----------

# MAGIC %md
# MAGIC ### Optional ML reporting
# MAGIC Run again after the baseline model publishes its Delta tables. Missing dependencies are skipped; other SQL errors remain visible.

# COMMAND ----------

# MAGIC %md
# MAGIC ### bi_overview_kpis

# COMMAND ----------

deps = ['ml_wr_separation_predictions']
missing = [t for t in deps if t not in ml_sources]
if missing:
    print("Skipped bi_overview_kpis: missing " + ", ".join(missing))
else:
    spark.sql(resolve_ml_sql('CREATE OR REPLACE VIEW bi_overview_kpis AS\nSELECT COUNT(DISTINCT nfl_id) AS total_receivers, COUNT(DISTINCT draft_year) AS draft_classes, SUM(soe_n) AS modeled_routes, AVG(soe) AS avg_soe FROM ml_wr_separation_predictions'))
    display(spark.table('bi_overview_kpis').limit(20))

# COMMAND ----------

# MAGIC %md
# MAGIC ### bi_receiver_leaderboard

# COMMAND ----------

deps = ['ml_wr_separation_predictions']
missing = [t for t in deps if t not in ml_sources]
if missing:
    print("Skipped bi_receiver_leaderboard: missing " + ", ".join(missing))
else:
    spark.sql(resolve_ml_sql('CREATE OR REPLACE VIEW bi_receiver_leaderboard AS\nSELECT nfl_id, display_name, draft_year, draft_overall_pick, combine_height, combine_weight, break_flow, soe_n AS total_routes, soe AS actual_soe, pred_soe_oof AS predicted_soe, pred_soe_holdout AS holdout_soe, error_oof AS prediction_error, model_version FROM ml_wr_separation_predictions'))
    display(spark.table('bi_receiver_leaderboard').limit(20))

# COMMAND ----------

# MAGIC %md
# MAGIC ### bi_route_effectiveness

# COMMAND ----------

deps = ['ml_route_separation']
missing = [t for t in deps if t not in ml_sources]
if missing:
    print("Skipped bi_route_effectiveness: missing " + ", ".join(missing))
else:
    spark.sql(resolve_ml_sql("CREATE OR REPLACE VIEW bi_route_effectiveness AS\nSELECT route_ran, COUNT(*) AS total_routes, AVG(separation) AS avg_separation, AVG(expected_sep) AS avg_expected, AVG(resid) AS avg_residual FROM ml_route_separation WHERE route_ran IS NOT NULL AND route_ran NOT IN ('NA','SCREEN') GROUP BY route_ran HAVING COUNT(*) >= 30"))
    display(spark.table('bi_route_effectiveness').limit(20))

# COMMAND ----------

# MAGIC %md
# MAGIC ### bi_model_comparison

# COMMAND ----------

deps = ['ml_wr_model_results']
missing = [t for t in deps if t not in ml_sources]
if missing:
    print("Skipped bi_model_comparison: missing " + ", ".join(missing))
else:
    spark.sql(resolve_ml_sql('CREATE OR REPLACE VIEW bi_model_comparison AS\nSELECT feature_set, model, params, cv_pearson, cv_rmse, test_pearson, test_rmse FROM ml_wr_model_results'))
    display(spark.table('bi_model_comparison').limit(20))

# COMMAND ----------

# MAGIC %md
# MAGIC ### bi_prediction_quintiles

# COMMAND ----------

deps = ['ml_wr_eval_quintiles']
missing = [t for t in deps if t not in ml_sources]
if missing:
    print("Skipped bi_prediction_quintiles: missing " + ", ".join(missing))
else:
    spark.sql(resolve_ml_sql('CREATE OR REPLACE VIEW bi_prediction_quintiles AS\nSELECT quintile, n AS receiver_count, predicted AS predicted_soe, actual AS actual_soe, actual_raw AS raw_soe, median_weight FROM ml_wr_eval_quintiles'))
    display(spark.table('bi_prediction_quintiles').limit(20))

# COMMAND ----------

# MAGIC %md
# MAGIC ### bi_separation_impact

# COMMAND ----------

deps = ['ml_wr_separation_value']
missing = [t for t in deps if t not in ml_sources]
if missing:
    print("Skipped bi_separation_impact: missing " + ", ".join(missing))
else:
    spark.sql(resolve_ml_sql('CREATE OR REPLACE VIEW bi_separation_impact AS\nSELECT separation_measure, success_measure, correlation, p_value, receivers FROM ml_wr_separation_value'))
    display(spark.table('bi_separation_impact').limit(20))

# COMMAND ----------

# MAGIC %md
# MAGIC ### Dashboard configuration
# MAGIC Use bi_gold_overview for counters; bi_gold_route_effectiveness and bi_gold_coverage_effectiveness for bar charts; bi_gold_receiver_performance for leaderboard and Combine scatter plots; bi_gold_combine_analytics and bi_gold_movement_comparison for movement charts; bi_gold_separation_bands for target/catch rate charts. Sort bands by band_order. Add ML views when available. Schedule daily refresh after upstream completion. Do not share unrestricted views with restricted groups; use separate security notebook. Verify route grain and target/pass result codes before publishing.

# COMMAND ----------

display(spark.sql("""
    SHOW VIEWS IN final_project_group_8.nfl_big_data_bowl_2027
    LIKE 'bi_*'
"""))