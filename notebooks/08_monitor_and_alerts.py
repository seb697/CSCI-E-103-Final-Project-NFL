# Databricks notebook source
# MAGIC %md
# MAGIC ## Monitor the Model
# MAGIC
# MAGIC We have several options to setup up monitoring for our baseline model. We can do this via Databricks SDK, Databricks UI or utilize Databricks in house Lakehouse monitoring. 
# MAGIC
# MAGIC As we scale we will lean more into utilizing the Lakehouse monitoring feature on our `ml_wr_separation_predictions` table.  But as a proof of concept we will set this up via code and create a table called ml_wr_monitoring.
# MAGIC
# MAGIC | Type of Drift | Description | Thresholds |
# MAGIC |----|----|----|
# MAGIC | Input Drift | We want to see if the data in the WR class changes such as faster times (they got faster or there was a change in how source calculates times), biological meausrements (maybe they got bigger or smaller), a certain drill starts receiving a series of nulls or different values| Alert when values such as height/weight are > 0.2 or a particular drill start receiving more empty values|
# MAGIC | Context Drift | A new type of play or route was incorporated or a new rule change| We would do this calculation based on (expected-separation) R^2, if its under 25% then alert.|
# MAGIC |Model Drift| the mean and spread of pred_soe vs the training. | If it moves by more than one standard deviation alert|
# MAGIC |Performance Drift | RMS vs guessingthe average| Model stop beating the guesing average like it says .08 yards versus .09)|
# MAGIC
# MAGIC
# MAGIC Resource: [Databricks: How to Schedule Workflow in Python Script](https://community.databricks.com/t5/data-engineering/how-to-schedule-workflow-in-python-script/td-p/114399)

# COMMAND ----------

spark.sql("USE CATALOG final_project_group_8")
spark.sql("USE SCHEMA nfl_big_data_bowl_2027") 

# COMMAND ----------

# MAGIC %sql
# MAGIC -- SHOW TABLES IN final_project_group_8.default LIKE 'ml_*';
# MAGIC SHOW TABLES IN final_project_group_8.nfl_big_data_bowl_2027 LIKE 'ml_*';

# COMMAND ----------

# DBTITLE 1,Create scheduled job via SDK
from databricks.sdk import WorkspaceClient
from databricks.sdk.service import jobs

ws = WorkspaceClient()
model_path = "/Workspace/Shared/final_project_group_8/05_baseline_model"
monitor_path = "/Workspace/Shared/final_project_group_8/08_monitor_and_alerts"
jobs = ws.jobs.reset(job_id=1000610173367074, new_settings=jobs.JobSettings(
    name="soe_wr_model_and_monitoring",
    tasks=[
        jobs.Task(task_key="soe_wr_model",
                  notebook_task=jobs.NotebookTask(notebook_path=model_path)),
        jobs.Task(task_key="soe_wr_monitor",
                  depends_on=[jobs.TaskDependency(task_key="soe_wr_model")],
                  notebook_task=jobs.NotebookTask(notebook_path=monitor_path)),
    ],
    schedule=jobs.CronSchedule(quartz_cron_expression="0 0 6 15 3 ?", timezone_id="America/New_York"),
))

print(f'Created jobn {job.job_id}: {ws.config.host}/jobs/{job.job_id}')

# COMMAND ----------

# MAGIC %md
# MAGIC We then create a query that will scave the checks of our model to a table called `ml_wr_monitoring` This will be the table that we would create the alert in the UI to notify the team if something is not working. 

# COMMAND ----------

# DBTITLE 1,Run drift checks -> ml_wr_monitoring
# MAGIC %sql
# MAGIC -- Drift checks for the WR separation model -> written to ml_wr_monitoring
# MAGIC -- Training class = 2023-24 Combine receivers; latest class = 2025 Combine receivers
# MAGIC CREATE TABLE IF NOT EXISTS final_project_group_8.nfl_big_data_bowl_2027.ml_wr_monitoring (
# MAGIC   run_date   DATE,
# MAGIC   check_type STRING,
# MAGIC   check_name STRING,
# MAGIC   value      DOUBLE,
# MAGIC   threshold  DOUBLE,
# MAGIC   alert      BOOLEAN,
# MAGIC   details    STRING
# MAGIC );
# MAGIC DELETE FROM final_project_group_8.nfl_big_data_bowl_2027.ml_wr_monitoring WHERE run_date = current_date();
# MAGIC INSERT INTO final_project_group_8.nfl_big_data_bowl_2027.ml_wr_monitoring
# MAGIC WITH mt AS (
# MAGIC   SELECT combine_height, combine_weight, forty, ten_yd_split, vertical, broad_jump,
# MAGIC          three_cone, short_shuttle, arm_length, hand_size, draft_year
# MAGIC   FROM final_project_group_8.nfl_big_data_bowl_2027.ml_wr_model_table
# MAGIC ),
# MAGIC size_vals AS (
# MAGIC   SELECT draft_year, 'combine_height' AS col, combine_height AS val FROM mt
# MAGIC   UNION ALL
# MAGIC   SELECT draft_year, 'combine_weight', combine_weight FROM mt
# MAGIC ),
# MAGIC -- INPUT drift: 2025 class height/weight mean vs 2023-24, in training std units (alert > 0.2)
# MAGIC size_shift AS (
# MAGIC   SELECT col,
# MAGIC          ABS(AVG(CASE WHEN draft_year = 2025 THEN val END) - AVG(CASE WHEN draft_year < 2025 THEN val END))
# MAGIC            / NULLIF(STDDEV(CASE WHEN draft_year < 2025 THEN val END), 0) AS drift,
# MAGIC          AVG(CASE WHEN draft_year = 2025 THEN val END) AS new_mean,
# MAGIC          AVG(CASE WHEN draft_year < 2025 THEN val END) AS base_mean
# MAGIC   FROM size_vals GROUP BY col
# MAGIC ),
# MAGIC drill_vals AS (
# MAGIC   SELECT draft_year, drill, val FROM mt
# MAGIC   LATERAL VIEW STACK(8, 'forty', forty, 'ten_yd_split', ten_yd_split, 'vertical', vertical,
# MAGIC                      'broad_jump', broad_jump, 'three_cone', three_cone, 'short_shuttle', short_shuttle,
# MAGIC                      'arm_length', arm_length, 'hand_size', hand_size) d AS drill, val
# MAGIC ),
# MAGIC -- INPUT drift: null-rate increase per Combine drill (alert if rate grows by more than 0.2)
# MAGIC null_shift AS (
# MAGIC   SELECT drill,
# MAGIC          AVG(CASE WHEN draft_year = 2025 THEN CAST((val IS NULL) AS DOUBLE) END)
# MAGIC            - AVG(CASE WHEN draft_year < 2025 THEN CAST((val IS NULL) AS DOUBLE) END) AS rate_increase,
# MAGIC          AVG(CASE WHEN draft_year < 2025 THEN CAST((val IS NULL) AS DOUBLE) END) AS base_rate,
# MAGIC          AVG(CASE WHEN draft_year = 2025 THEN CAST((val IS NULL) AS DOUBLE) END) AS new_rate
# MAGIC   FROM drill_vals GROUP BY drill
# MAGIC ),
# MAGIC -- CONTEXT drift: R2 of separation explained by expected_sep (alert < 0.25)
# MAGIC rs AS (
# MAGIC   SELECT separation, resid, AVG(separation) OVER () AS mean_sep
# MAGIC   FROM final_project_group_8.nfl_big_data_bowl_2027.ml_route_separation
# MAGIC ),
# MAGIC context_r2 AS (
# MAGIC   SELECT 1 - SUM(resid * resid)
# MAGIC            / NULLIF(SUM((separation - mean_sep) * (separation - mean_sep)), 0) AS r2
# MAGIC   FROM rs
# MAGIC ),
# MAGIC -- MODEL drift: pred_soe mean shift in std units (alert > 1) and spread ratio (alert outside 0.5-2x)
# MAGIC pred_shift AS (
# MAGIC   SELECT ABS(AVG(CASE WHEN draft_year = 2025 THEN pred_soe END) - AVG(CASE WHEN draft_year < 2025 THEN pred_soe END))
# MAGIC            / NULLIF(STDDEV(CASE WHEN draft_year < 2025 THEN pred_soe END), 0) AS mean_shift,
# MAGIC          STDDEV(CASE WHEN draft_year = 2025 THEN pred_soe END)
# MAGIC            / NULLIF(STDDEV(CASE WHEN draft_year < 2025 THEN pred_soe END), 0) AS spread_ratio,
# MAGIC          AVG(CASE WHEN draft_year = 2025 THEN pred_soe END) AS new_mean,
# MAGIC          AVG(CASE WHEN draft_year < 2025 THEN pred_soe END) AS train_mean,
# MAGIC          STDDEV(CASE WHEN draft_year = 2025 THEN pred_soe END) AS new_sd,
# MAGIC          STDDEV(CASE WHEN draft_year < 2025 THEN pred_soe END) AS train_sd
# MAGIC   FROM final_project_group_8.nfl_big_data_bowl_2027.ml_wr_separation_predictions
# MAGIC ),
# MAGIC -- PERFORMANCE drift: 2025 holdout RMSE vs guessing the training average (alert if model stops beating it)
# MAGIC perf AS (
# MAGIC   SELECT p.soe, p.pred_soe_holdout, b.train_soe_mean
# MAGIC   FROM final_project_group_8.nfl_big_data_bowl_2027.ml_wr_separation_predictions p
# MAGIC   CROSS JOIN (SELECT AVG(soe) AS train_soe_mean
# MAGIC               FROM final_project_group_8.nfl_big_data_bowl_2027.ml_wr_separation_predictions
# MAGIC               WHERE draft_year < 2025) b
# MAGIC   WHERE p.draft_year = 2025
# MAGIC ),
# MAGIC perf_stats AS (
# MAGIC   SELECT SQRT(AVG((soe - pred_soe_holdout) * (soe - pred_soe_holdout))) AS model_rmse,
# MAGIC          SQRT(AVG((soe - train_soe_mean) * (soe - train_soe_mean))) AS baseline_rmse
# MAGIC   FROM perf
# MAGIC )
# MAGIC SELECT current_date() AS run_date, check_type, check_name, value, threshold, alert, details
# MAGIC FROM (
# MAGIC   SELECT 'input' AS check_type, CONCAT('input_drift_', col) AS check_name, drift AS value, 0.2 AS threshold,
# MAGIC          drift > 0.2 AS alert,
# MAGIC          CONCAT('2025 class mean for ', col, ' = ', ROUND(new_mean, 1), ' vs 2023-24 mean = ', ROUND(base_mean, 1)) AS details
# MAGIC   FROM size_shift
# MAGIC   UNION ALL
# MAGIC   SELECT 'input', CONCAT('null_rate_increase_', drill), rate_increase, 0.2, rate_increase > 0.2,
# MAGIC          CONCAT('null rate for ', drill, ': 2025 = ', ROUND(new_rate * 100, 1), '% vs 2023-24 = ', ROUND(base_rate * 100, 1), '%')
# MAGIC   FROM null_shift
# MAGIC   UNION ALL
# MAGIC   SELECT 'context', 'expected_separation_r2', r2, 0.25, r2 < 0.25,
# MAGIC          CONCAT('R2 of separation explained by expected_sep = ', ROUND(r2, 3))
# MAGIC   FROM context_r2
# MAGIC   UNION ALL
# MAGIC   SELECT 'model', 'pred_soe_mean_shift', mean_shift, 1.0, mean_shift > 1.0,
# MAGIC          CONCAT('2025 pred_soe mean = ', ROUND(new_mean, 3), ' vs train mean = ', ROUND(train_mean, 3), ' (train sd = ', ROUND(train_sd, 3), ')')
# MAGIC   FROM pred_shift
# MAGIC   UNION ALL
# MAGIC   SELECT 'model', 'pred_soe_spread_ratio', spread_ratio, 1.0, spread_ratio > 2 OR spread_ratio < 0.5,
# MAGIC          CONCAT('2025 pred_soe sd = ', ROUND(new_sd, 3), ' vs train sd = ', ROUND(train_sd, 3), ' (alert when ratio outside 0.5-2x)')
# MAGIC   FROM pred_shift
# MAGIC   UNION ALL
# MAGIC   SELECT 'performance', 'holdout_rmse_vs_baseline', model_rmse, baseline_rmse, model_rmse >= baseline_rmse,
# MAGIC          CONCAT('model holdout RMSE = ', ROUND(model_rmse, 3), ' vs guessing-average RMSE = ', ROUND(baseline_rmse, 3))
# MAGIC   FROM perf_stats
# MAGIC );

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT COUNT(*) AS failed_checks
# MAGIC FROM final_project_group_8.nfl_big_data_bowl_2027.ml_wr_monitoring
# MAGIC WHERE alert = true
# MAGIC   AND run_date = (SELECT MAX(run_date) FROM final_project_group_8.nfl_big_data_bowl_2027.ml_wr_monitoring)

# COMMAND ----------

# MAGIC %md
# MAGIC Setting up the Slack webhook for notification.

# COMMAND ----------

# ws.secrets.create_scope(scope="soe_monitor")
# ws.secrets.put_secret(scope="soe_monitor", key="slack_webhook",string_value="X")

# COMMAND ----------

# MAGIC %pip install polars

# COMMAND ----------

import requests
import polars as pl

latest_error = pl.from_pandas(spark.sql(f"""
                              SELECT run_date, check_type, check_name,
                              value,
                              threshold,
                              alert,
                              details
                              FROM final_project_group_8.nfl_big_data_bowl_2027.ml_wr_monitoring
                              WHERE run_date = (SELECT MAX(run_date) FROM final_project_group_8.nfl_big_data_bowl_2027.ml_wr_monitoring)
                              """).toPandas())

error = latest_error.filter(pl.col("alert"))
run_date = str(latest_error["run_date"][0])

if error.height > 0:
    lines = [f" *{r['check_name']}* ({r['check_type']}): {r['value']:.3f} vs threshold {r['threshold']:.3f}\n   {r['details']}"
             for r in error.rows(named=True)]
    text = (f":rotating_light: *WR separation model: {error.height} drift check(s) failed* ({run_date})\n"
            + "\n".join(lines))
else:
    text = f":white_check_mark: WR separation model: all {latest_error.height} drift checks passed ({run_date})"

# Notify in slack

webhook = dbutils.secrets.get(scope="soe_monitor", key="slack_webhook")
resp = requests.post(webhook, json={"text": text}, timeout=10)
print('Slack Status on message:', resp.status_code, resp.text)
print(text)