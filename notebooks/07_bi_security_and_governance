# Databricks notebook source
# MAGIC %md
# MAGIC ### 07 - BI Security and Governance
# MAGIC
# MAGIC #### Objective
# MAGIC
# MAGIC Implement role-based access control using Databricks Unity
# MAGIC Catalog to restrict access to NFL data based on geographic
# MAGIC team affiliation.
# MAGIC
# MAGIC Two security groups are defined:
# MAGIC
# MAGIC - nfl_california_analysts
# MAGIC - nfl_non_california_analysts
# MAGIC
# MAGIC California analysts can access California team data.
# MAGIC Non-California analysts cannot access California team data.
# MAGIC
# MAGIC California teams include the San Francisco 49ers,
# MAGIC Los Angeles Rams, and Los Angeles Chargers.
# MAGIC
# MAGIC The security model uses Unity Catalog privileges and
# MAGIC group-aware dynamic SQL views to enforce access restrictions
# MAGIC at the data layer rather than relying on dashboard filters.

# COMMAND ----------

CATALOG = "final_project_group_8"
SOURCE_SCHEMA = "nfl_big_data_bowl_2027"
SECURE_SCHEMA = "bi_secure"

CA_GROUP = "nfl_california_analysts"
NON_CA_GROUP = "nfl_non_california_analysts"

spark.sql(f"USE CATALOG {CATALOG}")
spark.sql(f"USE SCHEMA {SOURCE_SCHEMA}")

display(spark.sql("""
SELECT
    current_user() AS current_user,
    current_catalog() AS catalog,
    current_schema() AS schema
"""))

# COMMAND ----------

# MAGIC %md
# MAGIC #### 1. Geographic Data Classification
# MAGIC
# MAGIC Inspect the team abbreviations in the Silver player-play
# MAGIC table to identify California-based NFL teams and establish
# MAGIC the geographic classification used for access control.

# COMMAND ----------

display(spark.sql(f"""
SELECT
    UPPER(TRIM(team_abbr)) AS team_abbr,
    COUNT(*) AS total_records
FROM {CATALOG}.{SOURCE_SCHEMA}.silver_player_play
GROUP BY UPPER(TRIM(team_abbr))
ORDER BY team_abbr
"""))

# COMMAND ----------

# MAGIC %md
# MAGIC #### 2. Regional Data Classification
# MAGIC
# MAGIC California records are identified using the team abbreviations
# MAGIC LA, LAR, LAC, and SF.
# MAGIC
# MAGIC Both LA and LAR are included to account for variations in
# MAGIC team abbreviations across the source data.
# MAGIC
# MAGIC This classification establishes the geographic boundary
# MAGIC used by the role-based access control model.

# COMMAND ----------

CA_TEAMS = ["LA", "LAR", "LAC", "SF"]

CA_TEAM_SQL = ", ".join(f"'{team}'" for team in CA_TEAMS)

display(spark.sql(f"""
SELECT
    CASE
        WHEN UPPER(TRIM(team_abbr)) IN ({CA_TEAM_SQL})
            THEN 'California'
        WHEN team_abbr IS NULL OR TRIM(team_abbr) = ''
            THEN 'Unknown'
        ELSE 'Non-California'
    END AS region,

    COUNT(*) AS total_records,

    COUNT(DISTINCT nfl_id) AS unique_players,

    COUNT(DISTINCT game_id) AS unique_games,

    COUNT(DISTINCT UPPER(TRIM(team_abbr)))
        AS unique_team_codes

FROM {CATALOG}.{SOURCE_SCHEMA}.silver_player_play

GROUP BY 1
ORDER BY 1
"""))

# COMMAND ----------

# MAGIC %md
# MAGIC #### 3. Secure Reporting Schema
# MAGIC
# MAGIC Create a dedicated Unity Catalog schema for secure reporting
# MAGIC views, separating access-controlled BI datasets from the
# MAGIC underlying Bronze, Silver, Gold, and ML tables.

# COMMAND ----------

spark.sql(f"""
CREATE SCHEMA IF NOT EXISTS {CATALOG}.{SECURE_SCHEMA}
COMMENT 'Access-controlled BI reporting views for NFL analytics'
""")

display(spark.sql(f"""
SHOW SCHEMAS IN {CATALOG}
"""))

# COMMAND ----------

# MAGIC %md
# MAGIC #### 4. Security Groups and Access Permissions
# MAGIC
# MAGIC The security model uses two account-level groups:
# MAGIC
# MAGIC - nfl_california_analysts
# MAGIC - nfl_non_california_analysts
# MAGIC
# MAGIC California analysts can access all regional records.
# MAGIC Non-California analysts are restricted to non-California
# MAGIC records.
# MAGIC
# MAGIC Group membership is evaluated dynamically at query time.
# MAGIC Group provisioning requires administrative permissions.

# COMMAND ----------

display(spark.sql("""
SELECT
    current_user() AS current_user,

    is_account_group_member('final-project-group-8')
        AS is_project_member,

    is_account_group_member('nfl_california_analysts')
        AS is_california_analyst,

    is_account_group_member('nfl_non_california_analysts')
        AS is_non_california_analyst
"""))

# COMMAND ----------

display(spark.sql(f"""
SHOW GRANTS ON CATALOG {CATALOG}
"""))

display(spark.sql(f"""
SHOW GRANTS ON SCHEMA {CATALOG}.{SECURE_SCHEMA}
"""))

# COMMAND ----------

# MAGIC %md
# MAGIC #### 5. Dynamic Row-Level Security
# MAGIC
# MAGIC Implement a dynamic Unity Catalog view that evaluates
# MAGIC the querying user's account-level group membership.
# MAGIC
# MAGIC California analysts can access all classified records.
# MAGIC Non-California analysts can only access non-California
# MAGIC records.
# MAGIC
# MAGIC If a user belongs to both groups, the more restrictive
# MAGIC non-California policy takes precedence.
# MAGIC
# MAGIC Users without either group membership cannot access
# MAGIC records through the secure view.
# MAGIC
# MAGIC Unclassified records are excluded by default.

# COMMAND ----------

spark.sql(f"""
CREATE OR REPLACE VIEW
{CATALOG}.{SECURE_SCHEMA}.secure_player_play AS

WITH classified AS (
    SELECT *,
        CASE
            WHEN UPPER(TRIM(team_abbr)) IN ({CA_TEAM_SQL})
                THEN 'California'
            WHEN team_abbr IS NULL OR TRIM(team_abbr) = ''
                THEN 'Unknown'
            ELSE 'Non-California'
        END AS data_region
    FROM {CATALOG}.{SOURCE_SCHEMA}.silver_player_play
)

SELECT *
FROM classified
WHERE CASE
    WHEN IS_MEMBER('{NON_CA_GROUP}')
        THEN data_region = 'Non-California'
    WHEN IS_MEMBER('{CA_GROUP}')
        THEN data_region IN ('California', 'Non-California')
    ELSE FALSE
END
""")

print("Production security view updated successfully.")

# COMMAND ----------

display(spark.sql(f"""
SELECT *
FROM {CATALOG}.{SECURE_SCHEMA}.secure_overview_kpis
"""))

display(spark.sql(f"""
SELECT *
FROM {CATALOG}.{SECURE_SCHEMA}.secure_regional_distribution
"""))

display(spark.sql(f"""
SELECT *
FROM {CATALOG}.{SECURE_SCHEMA}.secure_team_performance
"""))

# COMMAND ----------

display(spark.sql(f"""
SHOW VIEWS IN {CATALOG}.{SECURE_SCHEMA}
"""))

# COMMAND ----------

display(spark.sql(f"""
SELECT
    current_user() AS querying_user,
    COUNT(*) AS accessible_records,
    COUNT_IF(data_region = 'California')
        AS california_records,
    COUNT_IF(data_region = 'Non-California')
        AS non_california_records

FROM {CATALOG}.{SECURE_SCHEMA}.secure_player_play
"""))

# COMMAND ----------

# MAGIC %md
# MAGIC #### 6. Security Policy Validation
# MAGIC
# MAGIC Simulate four group membership scenarios to validate
# MAGIC the regional access control logic:
# MAGIC
# MAGIC 1. California analyst only
# MAGIC 2. Non-California analyst only
# MAGIC 3. Membership in both groups
# MAGIC 4. No regional group membership
# MAGIC
# MAGIC The tests verify accessible record counts and ensure
# MAGIC California records are excluded for restricted users.
# MAGIC
# MAGIC These simulations validate the policy logic independently
# MAGIC of actual account-level group provisioning.

# COMMAND ----------

display(spark.sql(f"""
WITH scenarios AS (
    SELECT * FROM VALUES
        ('California Only', TRUE, FALSE, 314197, 37454),
        ('Non-California Only', FALSE, TRUE, 276743, 0),
        ('Both Groups', TRUE, TRUE, 276743, 0),
        ('Neither Group', FALSE, FALSE, 0, 0)
    AS s(
        scenario,
        is_ca,
        is_non_ca,
        expected_total,
        expected_ca
    )
),

classified AS (
    SELECT
        CASE
            WHEN UPPER(TRIM(team_abbr)) IN ({CA_TEAM_SQL})
                THEN 'California'
            WHEN team_abbr IS NULL OR TRIM(team_abbr) = ''
                THEN 'Unknown'
            ELSE 'Non-California'
        END AS data_region
    FROM {CATALOG}.{SOURCE_SCHEMA}.silver_player_play
),

evaluated AS (
    SELECT
        s.*,
        c.data_region,

        CASE
            WHEN s.is_non_ca
                THEN c.data_region = 'Non-California'
            WHEN s.is_ca
                THEN c.data_region IN (
                    'California', 'Non-California'
                )
            ELSE FALSE
        END AS access_allowed

    FROM scenarios s
    CROSS JOIN classified c
),

results AS (
    SELECT
        scenario,
        expected_total,
        expected_ca,

        COUNT_IF(access_allowed) AS accessible_records,

        COUNT_IF(
            access_allowed AND data_region = 'California'
        ) AS california_records,

        COUNT_IF(
            access_allowed AND data_region = 'Non-California'
        ) AS non_california_records

    FROM evaluated
    GROUP BY scenario, expected_total, expected_ca
)

SELECT *,
    CASE
        WHEN accessible_records = expected_total
         AND california_records = expected_ca
        THEN 'PASS'
        ELSE 'FAIL'
    END AS test_status

FROM results
ORDER BY scenario
"""))

# COMMAND ----------

# MAGIC %md
# MAGIC #### 7. Secure BI Reporting Views
# MAGIC
# MAGIC Create reporting views for regional KPIs, team-level
# MAGIC performance, and regional data distribution.
# MAGIC
# MAGIC All reporting views are derived from the dynamic
# MAGIC security view, ensuring that aggregation occurs
# MAGIC after regional access restrictions are applied.
# MAGIC
# MAGIC These views support a dedicated regional BI dashboard.

# COMMAND ----------

spark.sql(f"""
CREATE OR REPLACE VIEW
{CATALOG}.{SECURE_SCHEMA}.secure_overview_kpis AS

SELECT
    COUNT(*) AS total_records,
    COUNT(DISTINCT nfl_id) AS unique_players,
    COUNT(DISTINCT game_id) AS unique_games,
    COUNT(DISTINCT UPPER(TRIM(team_abbr)))
        AS unique_team_codes,

    COUNT_IF(data_region = 'California')
        AS california_records,

    COUNT_IF(data_region = 'Non-California')
        AS non_california_records

FROM {CATALOG}.{SECURE_SCHEMA}.secure_player_play
""")

# COMMAND ----------

spark.sql(f"""
CREATE OR REPLACE VIEW
{CATALOG}.{SECURE_SCHEMA}.secure_team_performance AS

SELECT
    UPPER(TRIM(team_abbr)) AS team_abbr,
    data_region,

    COUNT(*) AS total_records,
    COUNT(DISTINCT nfl_id) AS unique_players,
    COUNT(DISTINCT game_id) AS unique_games,

    COUNT_IF(
        target = TRUE
        AND play_nullified_by_penalty = 'N'
    ) AS total_targets,

    COUNT_IF(
        target = TRUE
        AND pass_result = 'C'
        AND play_nullified_by_penalty = 'N'
    ) AS total_receptions,

    ROUND(
        100.0 * COUNT_IF(
            target = TRUE
            AND pass_result = 'C'
            AND play_nullified_by_penalty = 'N'
        )
        / NULLIF(
            COUNT_IF(
                target = TRUE
                AND pass_result IN ('C', 'I', 'IN')
                AND play_nullified_by_penalty = 'N'
            ), 0
        ), 2
    ) AS catch_rate_pct

FROM {CATALOG}.{SECURE_SCHEMA}.secure_player_play

GROUP BY
    UPPER(TRIM(team_abbr)),
    data_region
""")

# COMMAND ----------

spark.sql(f"""
CREATE OR REPLACE VIEW
{CATALOG}.{SECURE_SCHEMA}.secure_regional_distribution AS

SELECT
    data_region,
    COUNT(*) AS total_records,
    COUNT(DISTINCT nfl_id) AS unique_players,
    COUNT(DISTINCT game_id) AS unique_games,
    COUNT(DISTINCT UPPER(TRIM(team_abbr)))
        AS unique_team_codes

FROM {CATALOG}.{SECURE_SCHEMA}.secure_player_play

GROUP BY data_region
""")

# COMMAND ----------

display(spark.sql(f"""
SHOW VIEWS IN {CATALOG}.{SECURE_SCHEMA}
"""))

display(spark.sql(f"""
SELECT *
FROM {CATALOG}.{SECURE_SCHEMA}.secure_overview_kpis
"""))

display(spark.sql(f"""
SELECT *
FROM {CATALOG}.{SECURE_SCHEMA}.secure_team_performance
"""))

display(spark.sql(f"""
SELECT *
FROM {CATALOG}.{SECURE_SCHEMA}.secure_regional_distribution
"""))