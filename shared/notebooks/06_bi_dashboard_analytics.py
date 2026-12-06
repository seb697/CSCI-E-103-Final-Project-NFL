# Databricks notebook source
# MAGIC %md
# MAGIC ### 06 — BI dashboard analytics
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

spark.sql("""
CREATE OR REPLACE VIEW
final_project_group_8.nfl_big_data_bowl_2027.bi_gold_separation_bands AS

WITH eligible_routes AS (
    SELECT
        r.game_id,
        r.play_id,
        r.nfl_id,
        r.separation,
        p.target,
        p.pass_result,

        CASE
            WHEN r.separation < 1 THEN 1
            WHEN r.separation < 2 THEN 2
            WHEN r.separation < 3 THEN 3
            WHEN r.separation < 5 THEN 4
            ELSE 5
        END AS band_order

    FROM final_project_group_8.nfl_big_data_bowl_2027.gold_wr_routes r

    INNER JOIN
        final_project_group_8.nfl_big_data_bowl_2027.silver_player_play p
        ON r.game_id = p.game_id
        AND r.play_id = p.play_id
        AND r.nfl_id = p.nfl_id

    WHERE r.separation IS NOT NULL
        AND r.separation >= 0
        AND p.play_nullified_by_penalty = 'N'
),

aggregated AS (
    SELECT
        band_order,

        COUNT(*) AS routes,

        COUNT_IF(target IS NOT NULL)
            AS known_target_routes,

        COUNT_IF(target = TRUE)
            AS targets,

        COUNT_IF(
            target = TRUE
            AND pass_result IN ('C', 'I', 'IN')
        ) AS known_target_outcomes,

        COUNT_IF(
            target = TRUE
            AND pass_result = 'C'
        ) AS catches

    FROM eligible_routes
    GROUP BY band_order
)

SELECT
    band_order,

    CASE band_order
        WHEN 1 THEN '0–1 yd'
        WHEN 2 THEN '1–2 yd'
        WHEN 3 THEN '2–3 yd'
        WHEN 4 THEN '3–5 yd'
        WHEN 5 THEN '5+ yd'
    END AS separation_band,

    routes,
    known_target_routes,
    targets,
    known_target_outcomes,
    catches,

    100.0 * targets /
        NULLIF(known_target_routes, 0)
        AS target_rate_pct,

    100.0 * catches /
        NULLIF(known_target_outcomes, 0)
        AS catch_rate_pct

FROM aggregated
""")

display(spark.sql("""
SELECT *
FROM final_project_group_8.nfl_big_data_bowl_2027.bi_gold_separation_bands
ORDER BY band_order
"""))

# COMMAND ----------

display(spark.sql("""
SELECT
    SUM(routes) AS eligible_routes,
    SUM(known_target_routes) AS known_target_routes,
    SUM(targets) AS total_targets,
    SUM(known_target_outcomes) AS known_target_outcomes,
    SUM(catches) AS total_catches,

    ROUND(
        100.0 * SUM(targets) /
        NULLIF(SUM(known_target_routes), 0), 2
    ) AS overall_target_rate_pct,

    ROUND(
        100.0 * SUM(catches) /
        NULLIF(SUM(known_target_outcomes), 0), 2
    ) AS overall_catch_rate_pct

FROM final_project_group_8.nfl_big_data_bowl_2027.bi_gold_separation_bands
"""))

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

spark.sql("""
CREATE OR REPLACE VIEW
final_project_group_8.nfl_big_data_bowl_2027.bi_receiver_leaderboard AS

SELECT
    nfl_id,
    display_name,
    draft_year,
    draft_overall_pick,
    combine_height,
    combine_weight,
    break_flow,

    soe AS actual_soe,
    soe_raw AS actual_soe_raw,
    soe_n AS total_routes,

    pred_soe_oof AS predicted_soe,
    pred_soe AS scouting_predicted_soe,
    pred_soe_oof AS oof_predicted_soe,
    pred_soe_holdout AS holdout_predicted_soe,

    error_oof AS prediction_error,
    ABS(error_oof) AS absolute_prediction_error,

    pred_soe_holdout - soe AS holdout_prediction_error,

    model_version,

    DENSE_RANK() OVER (
        ORDER BY pred_soe DESC NULLS LAST
    ) AS scouting_rank,

    CASE
        WHEN pred_soe_holdout IS NOT NULL THEN 'Holdout'
        ELSE 'Non-Holdout'
    END AS evaluation_group

FROM final_project_group_8.default.ml_wr_separation_predictions
""")

display(spark.sql("""
SELECT *
FROM final_project_group_8.nfl_big_data_bowl_2027.bi_receiver_leaderboard
ORDER BY scouting_rank
LIMIT 10
"""))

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

spark.sql("""
CREATE OR REPLACE VIEW
final_project_group_8.nfl_big_data_bowl_2027.bi_model_comparison AS

WITH ranked AS (
    SELECT
        feature_set,
        model,
        params,
        cv_pearson,
        cv_rmse,
        test_pearson,
        test_rmse,

        ROW_NUMBER() OVER (
            PARTITION BY model, feature_set
            ORDER BY cv_rmse ASC NULLS LAST, params
        ) AS configuration_rank,

        ROW_NUMBER() OVER (
            PARTITION BY
                CASE WHEN LOWER(model) = 'baseline'
                     THEN 'baseline'
                     ELSE 'candidate'
                END
            ORDER BY cv_rmse ASC NULLS LAST,
                     model, feature_set, params
        ) AS overall_rank

    FROM final_project_group_8.default.ml_wr_model_results
)

SELECT *,
    CASE
        WHEN LOWER(model) = 'baseline' THEN 'Baseline'
        WHEN overall_rank = 1 AND cv_rmse IS NOT NULL
            THEN 'Champion'
        WHEN configuration_rank = 1 AND cv_rmse IS NOT NULL
            THEN 'Best Configuration'
        ELSE 'Candidate'
    END AS model_status

FROM ranked
""")

display(spark.sql("""
SELECT *
FROM final_project_group_8.nfl_big_data_bowl_2027.bi_model_comparison
ORDER BY cv_rmse ASC NULLS LAST
"""))

# COMMAND ----------

display(spark.sql("""
SELECT
    model,
    feature_set,
    params,
    cv_rmse,
    cv_pearson,
    test_rmse,
    test_pearson,
    model_status
FROM final_project_group_8.nfl_big_data_bowl_2027.bi_model_comparison
WHERE model_status = 'Champion'
"""))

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

# COMMAND ----------

# MAGIC %md
# MAGIC ## Pipeline Monitoring and Incremental Processing
# MAGIC
# MAGIC Monitor record counts, unique players, and data quality across
# MAGIC the Bronze, Silver, and Gold layers to demonstrate how incremental
# MAGIC data processing propagates through the lakehouse.

# COMMAND ----------

spark.sql("""
CREATE OR REPLACE VIEW
final_project_group_8.nfl_big_data_bowl_2027.bi_pipeline_overview AS

SELECT
    1 AS layer_order,
    'Bronze' AS layer,
    COUNT(*) AS total_records,
    COUNT(DISTINCT nfl_id) AS unique_players
FROM final_project_group_8.nfl_big_data_bowl_2027.bronze_players

UNION ALL

SELECT
    2 AS layer_order,
    'Silver' AS layer,
    COUNT(*) AS total_records,
    COUNT(DISTINCT nfl_id) AS unique_players
FROM final_project_group_8.nfl_big_data_bowl_2027.silver_players

UNION ALL

SELECT
    3 AS layer_order,
    'Gold' AS layer,
    COUNT(*) AS total_records,
    COUNT(DISTINCT nfl_id) AS unique_players
FROM final_project_group_8.nfl_big_data_bowl_2027.players_dim
""")

display(spark.sql("""
SELECT *
FROM final_project_group_8.nfl_big_data_bowl_2027.bi_pipeline_overview
ORDER BY layer_order
"""))

# COMMAND ----------

# MAGIC %md
# MAGIC ### Incremental Player Monitoring
# MAGIC
# MAGIC Track simulated incremental player inserts and updates
# MAGIC across the Silver and Gold layers to verify that incoming
# MAGIC records propagate through the lakehouse.

# COMMAND ----------

spark.sql("""
CREATE OR REPLACE VIEW
final_project_group_8.nfl_big_data_bowl_2027.bi_incremental_players AS

WITH expected AS (
    SELECT * FROM VALUES
        (55867, 'Day 2', 'Update'),
        (60001, 'Day 2', 'Insert'),
        (55870, 'Day 3', 'Update'),
        (60002, 'Day 3', 'Insert')
    AS t(nfl_id, batch, expected_operation)
)

SELECT
    e.nfl_id,
    e.batch,
    e.expected_operation,
    s.display_name,
    s.nfl_position,

    CASE WHEN s.nfl_id IS NOT NULL
        THEN 'Present'
        ELSE 'Missing'
    END AS silver_status,

    CASE WHEN g.nfl_id IS NOT NULL
        THEN 'Present'
        ELSE 'Missing'
    END AS gold_status

FROM expected e

LEFT JOIN
final_project_group_8.nfl_big_data_bowl_2027.silver_players s
    ON e.nfl_id = s.nfl_id

LEFT JOIN
final_project_group_8.nfl_big_data_bowl_2027.players_dim g
    ON e.nfl_id = g.nfl_id
""")

display(spark.sql("""
SELECT *
FROM final_project_group_8.nfl_big_data_bowl_2027.bi_incremental_players
ORDER BY batch, nfl_id
"""))

# COMMAND ----------

# MAGIC %md
# MAGIC ### Pipeline Data Quality Monitoring
# MAGIC
# MAGIC Monitor duplicate player identifiers and missing IDs across
# MAGIC the Bronze, Silver, and Gold layers. Bronze retains incoming
# MAGIC records, while Silver and Gold should maintain unique player
# MAGIC identifiers following incremental upsert processing.

# COMMAND ----------

spark.sql("""
CREATE OR REPLACE VIEW
final_project_group_8.nfl_big_data_bowl_2027.bi_pipeline_data_quality AS

WITH layer_metrics AS (

    SELECT
        1 AS layer_order,
        'Bronze' AS layer,
        COUNT(*) AS total_records,
        COUNT(DISTINCT nfl_id) AS unique_players,
        COUNT(nfl_id) - COUNT(DISTINCT nfl_id)
            AS duplicate_records,
        COUNT_IF(nfl_id IS NULL) AS null_ids
    FROM final_project_group_8.nfl_big_data_bowl_2027.bronze_players

    UNION ALL

    SELECT
        2 AS layer_order,
        'Silver' AS layer,
        COUNT(*) AS total_records,
        COUNT(DISTINCT nfl_id) AS unique_players,
        COUNT(nfl_id) - COUNT(DISTINCT nfl_id)
            AS duplicate_records,
        COUNT_IF(nfl_id IS NULL) AS null_ids
    FROM final_project_group_8.nfl_big_data_bowl_2027.silver_players

    UNION ALL

    SELECT
        3 AS layer_order,
        'Gold' AS layer,
        COUNT(*) AS total_records,
        COUNT(DISTINCT nfl_id) AS unique_players,
        COUNT(nfl_id) - COUNT(DISTINCT nfl_id)
            AS duplicate_records,
        COUNT_IF(nfl_id IS NULL) AS null_ids
    FROM final_project_group_8.nfl_big_data_bowl_2027.players_dim
)

SELECT *,
    ROUND(
        100.0 * duplicate_records / NULLIF(total_records, 0),
        2
    ) AS duplicate_rate_pct,

    CASE
        WHEN total_records = 0 THEN 'FAIL'
        WHEN null_ids > 0 THEN 'FAIL'
        WHEN layer = 'Bronze' AND duplicate_records > 0
            THEN 'EXPECTED'
        WHEN duplicate_records > 0 THEN 'FAIL'
        ELSE 'PASS'
    END AS dq_status

FROM layer_metrics
""")

display(spark.sql("""
SELECT *
FROM final_project_group_8.nfl_big_data_bowl_2027.bi_pipeline_data_quality
ORDER BY layer_order
"""))

# COMMAND ----------

# MAGIC %md
# MAGIC #### Automated Dashboard Refresh
# MAGIC
# MAGIC The NFL Scouting Intelligence dashboard is configured
# MAGIC to refresh daily at 8:00 AM Eastern Time using
# MAGIC Databricks AI/BI dashboard scheduling.
# MAGIC
# MAGIC Each scheduled refresh executes the SQL queries
# MAGIC underlying the dashboard datasets, ensuring that
# MAGIC the visualizations reflect the latest available
# MAGIC Silver, Gold, and ML table contents.
# MAGIC
# MAGIC The Kaggle source dataset is static. Incremental
# MAGIC processing is demonstrated through simulated daily
# MAGIC player inserts and updates using Auto Loader,
# MAGIC Structured Streaming, and Delta MERGE operations.
# MAGIC
# MAGIC The dashboard refresh does not require full source
# MAGIC reingestion or model retraining.

# COMMAND ----------

CATALOG = "final_project_group_8"
SCHEMA = "nfl_big_data_bowl_2027"

display(spark.sql(f"""
SHOW TABLES IN {CATALOG}.{SCHEMA}
"""))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Consolidated Incremental Pipeline Monitoring
# MAGIC
# MAGIC Monitor incremental ingestion across all seven NFL source
# MAGIC entities, including table availability, ingestion metadata,
# MAGIC record counts and data quality across the lakehouse.

# COMMAND ----------

CATALOG = "final_project_group_8"
SCHEMA = "nfl_big_data_bowl_2027"
BASE = f"{CATALOG}.{SCHEMA}"

entities = [
    "players",
    "games",
    "player_play",
    "player_career_successes",
    "combine_results",
    "combine_tracking",
    "game_tracking"
]

available_tables = {
    row.tableName
    for row in spark.sql(f"SHOW TABLES IN {BASE}").collect()
}

results = []

for entity in entities:
    for layer in ["bronze", "silver"]:
        for suffix in ["", "_1"]:

            table_name = f"{layer}_{entity}{suffix}"
            exists = table_name in available_tables

            columns = (
                spark.table(f"{BASE}.{table_name}").columns
                if exists else []
            )

            metadata = [
                col for col in columns
                if any(term in col.lower() for term in [
                    "ingest",
                    "source_file",
                    "batch",
                    "updated_at",
                    "created_at"
                ])
            ]

            results.append((
                entity,
                layer,
                "Incremental" if suffix else "Main",
                table_name,
                "Available" if exists else "Not Found",
                ", ".join(metadata) or "None"
            ))

inventory_df = spark.createDataFrame(
    results,
    """
    entity STRING,
    layer STRING,
    table_type STRING,
    table_name STRING,
    table_status STRING,
    metadata_columns STRING
    """
)

display(inventory_df)

# COMMAND ----------

gold_tables = [
    "players_dim",
    "games_dim",
    "gold_wr_routes",
    "gold_wr_routes_sree",
    "gold_wr_combine_break_attempts",
    "gold_wr_combine_break__profile",
    "gold_wr_nfl_games_break_attempts"
]

gold_results = []

for table in gold_tables:
    for suffix in ["", "_1"]:

        table_name = f"{table}{suffix}"
        exists = table_name in available_tables

        gold_results.append((
            table_name,
            "Incremental" if suffix else "Main",
            "Available" if exists else "Not Found"
        ))

display(spark.createDataFrame(
    gold_results,
    """
    table_name STRING,
    table_type STRING,
    table_status STRING
    """
))

# COMMAND ----------

pipeline_queries = []

for entity in entities:
    for layer in ["bronze", "silver"]:
        for suffix in ["", "_1"]:

            table_name = f"{layer}_{entity}{suffix}"
            table_type = "Incremental" if suffix else "Main"

            if table_name in available_tables:
                query = f"""
                    SELECT
                        '{entity}' AS entity,
                        '{layer.title()}' AS layer,
                        '{table_type}' AS table_type,
                        '{table_name}' AS table_name,
                        COUNT(*) AS total_records,
                        'Available' AS table_status
                    FROM {BASE}.{table_name}
                """
            else:
                query = f"""
                    SELECT
                        '{entity}' AS entity,
                        '{layer.title()}' AS layer,
                        '{table_type}' AS table_type,
                        '{table_name}' AS table_name,
                        CAST(NULL AS BIGINT) AS total_records,
                        'Not Found' AS table_status
                """

            pipeline_queries.append(query)

spark.sql(f"""
CREATE OR REPLACE VIEW
{BASE}.bi_incremental_pipeline_status AS
{" UNION ALL ".join(pipeline_queries)}
""")

display(spark.sql(f"""
SELECT *
FROM {BASE}.bi_incremental_pipeline_status
ORDER BY entity, layer, table_type
"""))

# COMMAND ----------

ingestion_queries = []

for entity in entities:
    for suffix in ["", "_1"]:

        table_name = f"bronze_{entity}{suffix}"
        table_type = "Incremental" if suffix else "Main"

        if table_name not in available_tables:
            continue

        columns = spark.table(
            f"{BASE}.{table_name}"
        ).columns

        if "_ingested_at" in columns and "_source_file" in columns:

            ingestion_queries.append(f"""
                SELECT
                    '{entity}' AS entity,
                    '{table_type}' AS table_type,
                    '{table_name}' AS table_name,
                    COUNT(*) AS total_records,
                    COUNT(DISTINCT _source_file) AS source_files,
                    MIN(TRY_CAST(_ingested_at AS TIMESTAMP))
                        AS first_ingestion,
                    MAX(TRY_CAST(_ingested_at AS TIMESTAMP))
                        AS latest_ingestion,
                    COUNT_IF(_ingested_at IS NULL)
                        AS missing_ingestion_timestamps
                FROM {BASE}.{table_name}
            """)

spark.sql(f"""
CREATE OR REPLACE VIEW
{BASE}.bi_incremental_ingestion_activity AS
{" UNION ALL ".join(ingestion_queries)}
""")

display(spark.sql(f"""
SELECT *
FROM {BASE}.bi_incremental_ingestion_activity
ORDER BY latest_ingestion DESC
"""))

# COMMAND ----------

key_results = []

for entity in entities:
    for suffix in ["", "_1"]:

        table_name = f"silver_{entity}{suffix}"

        if table_name in available_tables:

            columns = spark.table(
                f"{BASE}.{table_name}"
            ).columns

            key_results.append((
                entity,
                table_name,
                ", ".join(columns)
            ))

display(spark.createDataFrame(
    key_results,
    """
    entity STRING,
    table_name STRING,
    available_columns STRING
    """
))

# COMMAND ----------

# MAGIC %md
# MAGIC ### Consolidated Silver Data Quality
# MAGIC
# MAGIC Validate business key uniqueness and completeness across
# MAGIC all seven source entities in the main and incremental
# MAGIC Silver tables.

# COMMAND ----------

business_keys = {
    "players": ["nfl_id"],

    "games": ["game_id"],

    "player_play": [
        "game_id", "play_id", "nfl_id"
    ],

    "player_career_successes": ["nfl_id"],

    "combine_results": [
        "draft_year", "nfl_id"
    ],

    "combine_tracking": [
        "draft_year", "event_id",
        "nfl_id", "attempt", "time"
    ],

    "game_tracking": [
        "game_id", "play_id", "nfl_id", "time"
    ]
}

dq_queries = []

for entity, keys in business_keys.items():
    for suffix in ["", "_1"]:

        table_name = f"silver_{entity}{suffix}"
        table_type = "Incremental" if suffix else "Main"

        if table_name not in available_tables:
            continue

        key_expression = ", ".join(
            f"`{key}`" for key in keys
        )

        null_condition = " OR ".join(
            f"`{key}` IS NULL" for key in keys
        )

        dq_queries.append(f"""
            SELECT
                '{entity}' AS entity,
                '{table_type}' AS table_type,
                '{table_name}' AS table_name,
                '{", ".join(keys)}' AS business_key,

                COUNT(*) AS total_records,

                COUNT_IF({null_condition})
                    AS null_key_records,

                COUNT_IF(NOT ({null_condition}))
                    - COUNT(DISTINCT
                        CASE
                            WHEN NOT ({null_condition})
                            THEN STRUCT({key_expression})
                        END
                    ) AS duplicate_records

            FROM {BASE}.{table_name}
        """)

spark.sql(f"""
CREATE OR REPLACE VIEW
{BASE}.bi_incremental_data_quality AS

WITH checks AS (
    {" UNION ALL ".join(dq_queries)}
)

SELECT
    *,
    ROUND(
        100.0 * duplicate_records
        / NULLIF(total_records, 0), 4
    ) AS duplicate_rate_pct,

    CASE
        WHEN total_records = 0 THEN 'EMPTY'
        WHEN null_key_records = 0
             AND duplicate_records = 0 THEN 'PASS'
        ELSE 'REVIEW'
    END AS dq_status

FROM checks
""")

display(spark.sql(f"""
SELECT *
FROM {BASE}.bi_incremental_data_quality
ORDER BY entity, table_type
"""))

# COMMAND ----------

spark.sql(f"""
CREATE OR REPLACE VIEW
{BASE}.bi_incremental_record_comparison AS

WITH counts AS (
    SELECT
        entity,
        layer,

        MAX(CASE
            WHEN table_type = 'Main'
            THEN total_records
        END) AS main_records,

        MAX(CASE
            WHEN table_type = 'Incremental'
            THEN total_records
        END) AS incremental_records

    FROM {BASE}.bi_incremental_pipeline_status

    GROUP BY entity, layer
)

SELECT
    *,
    incremental_records - main_records
        AS record_difference,

    CASE
        WHEN incremental_records IS NULL
            THEN 'No Separate Incremental Table'

        WHEN main_records IS NULL
            THEN 'Main Table Missing'

        WHEN incremental_records = main_records
            THEN 'Counts Match'

        ELSE 'Counts Differ'
    END AS comparison_status

FROM counts
""")

display(spark.sql(f"""
SELECT *
FROM {BASE}.bi_incremental_record_comparison
ORDER BY entity, layer
"""))

# COMMAND ----------

CATALOG = "final_project_group_8"
SCHEMA = "nfl_big_data_bowl_2027"
BASE = f"{CATALOG}.{SCHEMA}"

spark.sql(f"""
CREATE TABLE IF NOT EXISTS
{BASE}.bi_incremental_comparison_snapshot
USING DELTA
AS
SELECT
    *,
    CURRENT_TIMESTAMP() AS snapshot_timestamp
FROM {BASE}.bi_incremental_record_comparison
""")

display(spark.sql(f"""
SELECT *
FROM {BASE}.bi_incremental_comparison_snapshot
"""))

# COMMAND ----------

spark.sql(f"""
CREATE OR REPLACE VIEW
{BASE}.bi_incremental_record_comparison AS

SELECT *
FROM {BASE}.bi_incremental_comparison_snapshot
""")