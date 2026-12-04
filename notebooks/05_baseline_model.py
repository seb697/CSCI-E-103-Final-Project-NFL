# Databricks notebook source
# MAGIC %md
# MAGIC ### Does the way a receiver makes his breaks at the Combine predict how much separation he gets in a real NFL game?
# MAGIC
# MAGIC A **wide receivers** job is to get open so that the quarterback can throw him the ball. The more **separation** he puts in between him and the defender the better opportunity of catching the ball, getting yards after catch or even better scoring.  Most routes that a receiver runs includes "**breaks**".
# MAGIC
# MAGIC **Breaks** are when a receiver runs hard, slow down, turns sharply and then speeds back up. This movement sometimes slows down the defender from keeping up with him. 
# MAGIC
# MAGIC **Separation** is the distance in yards between the receiver and the nearest defender when the ball is thrown. 
# MAGIC
# MAGIC Prior to building out the baseline model, we have to have an answer to the following:
# MAGIC
# MAGIC * Does **separation** actually go with being a good receiver?
# MAGIC * Can we use Combine data to predict how **much** separation a receiver will get?
# MAGIC * Does the Combine **break** measurements help, compared to using stopwatch times and body size?
# MAGIC
# MAGIC **Resources**
# MAGIC - [NFL Advanced Stats: How To Use Them and What They Mean](https://sumersports.com/the-zone/nfl-advanced-stats/)
# MAGIC - [Yards After Catch Over Expected: Seperating teh Catcher from the Throw](https://nflanalytic.com/explainer-yac-over-expected.html)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Setup

# COMMAND ----------

# DBTITLE 1,Install polars
# MAGIC %pip install polars

# COMMAND ----------


import os,json
import numpy as np
import polars as pl
import matplotlib.pyplot as plt
import mlflow
from mlflow import MlflowClient
from mlflow.models import infer_signature


# COMMAND ----------

me = spark.sql("SELECT current_user()").first()[0]
mlflow.set_experiment(f"/Users/{me}/nfl_wr_separation")

# COMMAND ----------

# DBTITLE 1,Set catalog and project schema
spark.sql("USE CATALOG final_project_group_8")
spark.sql("USE SCHEMA nfl_big_data_bowl_2027")   # ml_* output tables land in the project schema, not default

# COMMAND ----------



for table_name in ["nfl_big_data_bowl_2027.silver_combine_results", "nfl_big_data_bowl_2027.gold_wr_combine_break__profile", "nfl_big_data_bowl_2027.gold_wr_nfl_games_break_attempts", "nfl_big_data_bowl_2027.gold_wr_combine_break_attempts", "nfl_big_data_bowl_2027.gold_wr_routes"]:
    print(f'{table_name} exists: {spark.catalog.tableExists(table_name)}')
    print(f'{table_name} {spark.table(table_name).count()} rows')

# COMMAND ----------

routes = pl.from_pandas(spark.table("nfl_big_data_bowl_2027.gold_wr_routes").toPandas())
profile = pl.from_pandas(spark.table("nfl_big_data_bowl_2027.gold_wr_combine_break__profile").toPandas())
game_breaks = pl.from_pandas(spark.table("nfl_big_data_bowl_2027.gold_wr_nfl_games_break_attempts").toPandas())
players = pl.from_pandas(spark.table("nfl_big_data_bowl_2027.players_dim").toPandas())
outcomes = pl.from_pandas(spark.sql("""
    SELECT TRY_CAST(game_id AS BIGINT) AS game_id, TRY_CAST(play_id AS BIGINT) AS play_id, nfl_id,
           CASE WHEN LOWER(CAST(target AS STRING)) = 'true' THEN 1 ELSE 0 END AS targeted,
           pass_result,
           TRY_CAST(rec_yards AS DOUBLE) AS rec_yards
    FROM nfl_big_data_bowl_2027.silver_player_play
    WHERE TRY_CAST(game_id AS BIGINT) IS NOT NULL AND TRY_CAST(play_id AS BIGINT) IS NOT NULL
""").toPandas())

routes, profile, game_breaks, players, outcomes = (
    df.with_columns(pl.col("nfl_id").cast(pl.Int64))
    for df in (routes, profile, game_breaks, players, outcomes)
)
game_breaks = game_breaks.with_columns(
    pl.col("segment_id").str.split_exact("-", 1).struct.field("field_0").cast(pl.Int64).alias("game_id"),
    pl.col("segment_id").str.split_exact("-", 1).struct.field("field_1").cast(pl.Int64).alias("play_id"),
)

print(f"gold_wr_routes:                   {routes.height:>7,d} routes")
print(f"gold_wr_combine_break__profile:   {profile.height:>7,d} receivers")
print(f"gold_wr_nfl_games_break_attempts: {game_breaks.height:>7,d} game routes, {game_breaks.filter(pl.col('has_break').cast(pl.Boolean)).height:,d} with a break")
print(f"players_dim:                      {players.height:>7,d} players")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Building Separation Over Metric Part I
# MAGIC
# MAGIC
# MAGIC Before we can build SOE metric we must be able to interpret numerically through the data what a separation is. Raw separation can falsely label a receiver as good or bad, because much of it comes from the play call, not the player. Route type, coverage, how far off the defender lines up (cushion), and down and distance all change how open a receiver gets. For example, against man coverage with the defender within 3 yards, receivers average about 1.5 yd of separation, against zone with a 9+ yard cushion, about 3.9 yd. If we ranked receivers on raw separation, slot receivers running short routes against zone would look elite, while outside receivers running go routes would look bad.
# MAGIC
# MAGIC What we are trying to do with this model is predicts how much separation a route *usually* gets based on the play, then gives the receiver credit only for what he adds. That credit is what we call **resid**. 
# MAGIC
# MAGIC **`resid` = actual separation − expected separation**
# MAGIC
# MAGIC For example, if a receiver gets 3 yards on a route that normally gets 1.5, his `resid` is **+1.5**. Without this step we would be answering *"Do easy routes go with production?"* instead of *"Does a receiver's ability to get open go with production?"*
# MAGIC
# MAGIC To make sure the model neverls from the receiver it is scoring, we have receivers split into 5 groups (`GroupKFold`), and each group's expected separation comes from a model trained only on the other 4.
# MAGIC
# MAGIC These residuals are rolled up per receiver in the next step into our **Separation Over Expected (SOE)** metric, similar to completion % over expected (CPOE) for quarterbacks.
# MAGIC
# MAGIC output table : `ml_route_separation`
# MAGIC
# MAGIC

# COMMAND ----------

CONTEXT_CAT = ["route_ran", "team_coverage_man_zone", "team_coverage_type", "lined_up_position",
               "offense_formation", "receiver_alignment"]
CONTEXT_NUM = ["cushion", "down", "yards_to_go", "yards_to_endzone", "quarter", "score_diff", "motion"]
routes = routes.with_columns(
    *[pl.col(col).cast(pl.String).fill_null("NA").cast(pl.Categorical) for col in CONTEXT_CAT],
    *[pl.col(col).cast(pl.Float64, strict=False) for col in CONTEXT_NUM],
    pl.col("separation").cast(pl.Float64),
    pl.lit(0.0).alias("expected_sep"),
)

display(routes)

X_context = routes.select(CONTEXT_CAT + CONTEXT_NUM)

# COMMAND ----------

# MAGIC %md
# MAGIC
# MAGIC ### Chose LightGBM
# MAGIC
# MAGIC Play factors don't act alone, they interact with each other. Example, the defender's cushion matters about twice as much in man versus zone. Because of that we need to have a model that can handle *if-this-and-that* type situations. 
# MAGIC
# MAGIC Using LightGBM it builds hundreds of small decision trees one after another, each one fixing the previous trees mistake. LightGBM finds the interactions automatically, ues categories (routes, coverage) directly and handle missing values. We then train it on 40,000+ routes and have it stop at sample size 50 to prevent it from memorizing plays.
# MAGIC
# MAGIC We did perform comparison across other models like Ridge and Random Forest, please review **Appendix A** to see the routes.

# COMMAND ----------

# MAGIC %pip install lightgbm 

# COMMAND ----------

# DBTITLE 1,LGBMRegressor context model (polars)
from lightgbm import LGBMRegressor
from sklearn.model_selection import GroupKFold
from sklearn.metrics import r2_score

X_pd = X_context.to_pandas()
y = routes["separation"].to_numpy()
groups = routes["nfl_id"].to_numpy()
expected = np.full(len(routes), np.nan)

for train_idx, test_idx in GroupKFold(n_splits=5).split(X_pd, y, groups=groups):
    context_model = LGBMRegressor(n_estimators=400, learning_rate=0.05, num_leaves=31, min_child_samples=50,
                                  subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=0, verbose=-1)
    context_model.fit(X_pd.iloc[train_idx], y[train_idx])
    expected[test_idx] = context_model.predict(X_pd.iloc[test_idx])

routes = routes.with_columns(pl.Series("expected_sep", expected))
routes = routes.with_columns((pl.col("separation") - pl.col("expected_sep")).alias("resid"))

display(routes)


print(f"{len(routes):,d} routes; play facts explain {r2_score(routes["separation"], routes["expected_sep"]):.0%} "
      "of the differences in separation (R^2)")


# COMMAND ----------

# MAGIC %md
# MAGIC |Column|Meaning|
# MAGIC |---|---|
# MAGIC |`separation`| yards open when the ball was thrown compared to the nearest defender|
# MAGIC |`expected_sep`| models prediction on how open the receiver usually is on that type of play|
# MAGIC | `resid` | separation - expected_sep |

# COMMAND ----------

(spark.createDataFrame(routes[["game_id", "play_id", "nfl_id", "route_ran", "separation", "expected_sep", "resid"]]
                       .with_columns(pl.col("route_ran").cast(pl.String))
                       .to_pandas())
      .write.mode("overwrite").option("overwriteSchema", "true").saveAsTable("ml_route_separation"))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Building Separation Over Expected Metric Part II
# MAGIC
# MAGIC Despite our LightGBM calculating the impact of coverage, routes and formation in a receivers separation, it still comes short from instances such as `luck`. Every resid has some form of `luck`, i.e a defender can slip, coverage breaks down or the QB timing which changes when separation can be measured.  We don't want to have that `luck` be calculcated because it doesnt accurately reflect the receivers `skill`. 
# MAGIC
# MAGIC Example:
# MAGIC
# MAGIC `Receiver A`: They have over 10 routes but had two lucky plays. Those two lucky plays can inflate his average and make his numbers look great. 
# MAGIC
# MAGIC So we adjust our `resid` by shrinking the averages. The way this works is that each receiver keeps a part of their raw average but that depends on how many routes they ran.
# MAGIC
# MAGIC **`soe` = raw average x routes / (routes + 127)** (measured in yards)
# MAGIC
# MAGIC We arrive to the number **127** as the baseline. So if a receiver has about 127 routes then we can trust his average.
# MAGIC
# MAGIC This method is just a **reliability** check on the metric. We split each receuver's routes in two halves and check whether the halves agree. The range goes from **0-1** where 0 is luck and 1 is pure skill.
# MAGIC
# MAGIC Interpret the `SOE` value as this
# MAGIC * **SOE = 0** gets open as expected
# MAGIC * **SOE = +.3** gets .3 yards more open than the expted on an average route
# MAGIC * **SOE = -.3** gets .3 yards less open than expected on an average route
# MAGIC
# MAGIC
# MAGIC > Note: We filter out `screens` because those plays are designed to have a receiver get open. 
# MAGIC
# MAGIC output table: `ml_wr_soe`

# COMMAND ----------

wr_routes = routes.filter((pl.col("combine_position") == "WR") & (pl.col("route_ran").cast(pl.String) != "SCREEN"))

per_wr = wr_routes.group_by("nfl_id").agg(
    pl.col("resid").mean().alias("soe_raw"),
    pl.col("resid").count().alias("soe_n"),
)
noise_var = wr_routes["resid"].var() # route-to-route luck
true_var = max(1e-6, per_wr["soe_raw"].var() - (noise_var / per_wr["soe_n"]).mean())  # real player differences
shrink_k = noise_var / true_var # routes needed to trust an average -> 127
soe = per_wr.with_columns(
    (pl.col("soe_raw") * pl.col("soe_n") / (pl.col("soe_n") + shrink_k)).alias("soe")
)

halves = wr_routes.sort(["nfl_id", "game_id", "play_id"]).with_columns(
    (pl.int_range(pl.len()).over("nfl_id") % 2).alias("half")
)
enough = per_wr.filter(pl.col("soe_n") >= 30)["nfl_id"]
h = (halves.filter(pl.col("nfl_id").is_in(enough))
      .group_by("nfl_id")
      .agg(pl.col("resid").filter(pl.col("half") == 0).mean().alias("first"),
           pl.col("resid").filter(pl.col("half") == 1).mean().alias("second"))
      .drop_nulls())
r_half = h.select(pl.corr("first", "second")).item()
RELIABILITY = 2 * r_half / (1 + r_half)

print(f"{wr_routes.height:,d} WR routes, {soe.height} receivers | a receiver needs about {shrink_k:.0f} routes before his average is trusted")
print(f"reliability {RELIABILITY:.2f} ({h.height} receivers with 30+ routes) -> best possible correlation ≈ {RELIABILITY ** 0.5:.2f}")

display(soe)

# COMMAND ----------

(spark.createDataFrame(soe.with_columns(pl.col("soe_n").cast(pl.Int64)).to_pandas())
      .write.mode("overwrite").option("overwriteSchema", "true").saveAsTable("ml_wr_soe"))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Test Separation Over Expected Metric
# MAGIC
# MAGIC **Is separation valuable?**
# MAGIC
# MAGIC Before we implement `SOE` into the baseline model we need to test if its worthy. We do this by calculating the separation value. This will be our measuring stick and ask whether receivers with higher SOE are better at football. This only produces correlations. We apply this measurement to two parts of the data
# MAGIC
# MAGIC 1. **Single Play** - Group receivers by how open they are (0-1, 1-2, 2-3, 3-5, 5+ yards)
# MAGIC 2. **Across a career** - Only looking at receivers with 30+ routes
# MAGIC
# MAGIC Respectively, those two parts asks "Are more open receicers thrown to more often and are those throws caught more often?" and "Do receivers with a higher SOE earn more *targets per route* or *more yards per route*?"
# MAGIC
# MAGIC As we measure this we also test for **separation when targeted**, asking "How open was the receiver when he was thrown to?" 
# MAGIC
# MAGIC Read the measure ment as this:
# MAGIC * `0` no link
# MAGIC * `1` perfect link
# MAGIC * _Negative_ numbers mean the opposite direction
# MAGIC
# MAGIC > Note: **Starter Rate = games started / games available (17 games)** (capped at 1)
# MAGIC
# MAGIC output table: `ml_wr_separation_value`
# MAGIC

# COMMAND ----------

from scipy.stats import pearsonr

plays = (wr_routes.select("game_id", "play_id", "nfl_id", "separation", "resid")
         .join(outcomes, on=["game_id", "play_id", "nfl_id"], how="left")
         .with_columns(
             pl.col("targeted").fill_null(0),
             pl.when(pl.col("separation") < 1).then(pl.lit("0–1 yd"))
              .when(pl.col("separation") < 2).then(pl.lit("1–2 yd"))
              .when(pl.col("separation") < 3).then(pl.lit("2–3 yd"))
              .when(pl.col("separation") < 5).then(pl.lit("3–5 yd"))
              .otherwise(pl.lit("5+ yd")).alias("sep_band"),
         ))
thrown = plays.filter(pl.col("targeted") == 1).with_columns(
    (pl.col("pass_result") == "C").cast(pl.Int64).alias("caught"))
by_band = (plays.group_by("sep_band").agg(
               pl.len().alias("routes"),
               pl.col("targeted").mean().alias("target_rate"))
           .join(thrown.group_by("sep_band").agg(pl.col("caught").mean().alias("catch_rate")),
                 on="sep_band")
           .sort("sep_band"))
print("1. Single plays: how often the receiver is thrown to, and how often those throws are caught")
display(by_band.with_columns(pl.col(pl.Float64).round(3)))

career = (plays.group_by("nfl_id").agg(
              pl.len().alias("routes"),
              pl.col("targeted").mean().alias("target_rate"),
              pl.col("rec_yards").fill_null(0).sum().alias("yards_per_route"))
          .with_columns((pl.col("yards_per_route") / pl.col("routes")).alias("yards_per_route"))
          .join(thrown.group_by("nfl_id").agg(pl.col("separation").mean().alias("sep_when_targeted")),
                on="nfl_id", how="left")
          .join(soe, on="nfl_id", how="left")
          .join(players.select("nfl_id", "draft_year", "career_games_started"), on="nfl_id", how="left")
          .with_columns(
              pl.min_horizontal(pl.col("career_games_started") / (17 * (2026 - pl.col("draft_year"))),
                                pl.lit(1.0)).alias("starter_rate"))
          .filter(pl.col("routes") >= 30))                     # enough routes to judge

value_rows = []
for measure in ["target_rate", "yards_per_route", "starter_rate"]:
    for sep_measure in ["soe", "sep_when_targeted"]:
        m = career.select(sep_measure, measure).drop_nulls()
        r, p = pearsonr(m[sep_measure].to_numpy(), m[measure].to_numpy())
        value_rows.append({"separation_measure": sep_measure, "success_measure": measure,
                           "correlation": r, "p_value": p, "receivers": m.height})
separation_value = pl.DataFrame(value_rows)

print("2. Receivers with 30+ routes: does more separation go with more production? (correlation: 0 = no link, 1 = perfect)")
display(separation_value.with_columns(pl.col(pl.Float64).round(3)))

# COMMAND ----------

(spark.createDataFrame(separation_value.to_pandas()).write.mode("overwrite").option("overwriteSchema", "true")
      .saveAsTable("ml_wr_separation_value"))

# COMMAND ----------

# MAGIC %md
# MAGIC # Baseline Model
# MAGIC
# MAGIC In this section we build a table that will have each receivers **SOE** and the Combine data. This the following:
# MAGIC * **Size** - combine recorded height and weight
# MAGIC * **Stopwatch Times** - 40 yard dash, 10 yard split, verticals, broad jump, 3-cone, short shuttle, arm length, hand size
# MAGIC * **Break Measurements** - All columns with `brk_` prefix from the combine
# MAGIC
# MAGIC |Feature Set| Meaning|
# MAGIC |---|---|
# MAGIC | `size_only`| Combine Weight + Height|
# MAGIC |`stopwatch` | Traditional combine numbers on the drills|
# MAGIC |`break_tracking`| Break measurements from tracking data|
# MAGIC |`size_plus_flow`| Combine size and break measurements|
# MAGIC |`all`| everything all together|
# MAGIC
# MAGIC output table: `ml_wr_model_table`
# MAGIC

# COMMAND ----------

SIZE = ["combine_height", "combine_weight"]
STOPWATCH = SIZE + ["forty", "ten_yd_split", "vertical", "broad_jump", "three_cone", "short_shuttle",
                    "arm_length", "hand_size"]
METRICS = ["entry_speed", "speed_retained", "peak_decel", "decel_time", "peak_reaccel", "speed_regained_1s",
           "peak_lateral_accel", "path_efficiency", "stop_distance"]
BREAK = ["brk_" + m for m in METRICS]
FLOW = ["brk_speed_retained", "brk_path_efficiency", "brk_peak_decel"]
FEATURE_SETS = {                       
    "stopwatch": STOPWATCH, # traditional Combine numbers
    "break_tracking": BREAK, # only the new break measurements
    "size_only": SIZE, # just height and weight
    "size_plus_flow": SIZE + FLOW, # size + the three parts of Break Flow
    "all": STOPWATCH + BREAK} # everything all together

model_table = (soe.join(profile, on="nfl_id")
                  .join(players.select(["nfl_id", "display_name", "draft_year", "draft_overall_pick"] + STOPWATCH),
                        on="nfl_id", how="left")
                  .with_columns(
                      [pl.col(c).cast(pl.Float64, strict=False) for c in set(STOPWATCH + BREAK)]
                      + [pl.col("draft_year").cast(pl.Int64, strict=False)]))

display(model_table)



# COMMAND ----------

# MAGIC %md
# MAGIC ## Train/Test Split
# MAGIC
# MAGIC The train/test split is 2023-2024 Combine data is the train and test will be 2025 Combine data. We are setting this up to mimic use in real time.

# COMMAND ----------

(spark.createDataFrame(model_table.with_columns(pl.col("soe_n").cast(pl.Int64)).to_pandas())
      .write.mode("overwrite").option("overwriteSchema", "true")
      .saveAsTable("ml_wr_model_table"))
y = model_table["soe"].to_numpy()
is_train = (model_table["draft_year"] < 2025).fill_null(False).to_numpy()
print(f"{model_table.height} receivers: learn from 2023–24 = {is_train.sum()}, final exam 2025 = {(~is_train).sum()}")

# COMMAND ----------

# MAGIC %md
# MAGIC We are learning from **69** receivers and testing against **37** receivers. There is some concern about such a small sample size. We will address this later in the train portion but there is some concern about the model swinging widely to a certain way.

# COMMAND ----------

# MAGIC %md
# MAGIC ## Train/Compare Models
# MAGIC
# MAGIC The gameplan for training our baseline model follows these two components. 
# MAGIC
# MAGIC We have **5 feature sets** and we are going to use **2 model types**. For each model type we will have a total of **6 different settings**. So in total we will have **30 different models**. 
# MAGIC
# MAGIC |Type|Settings|
# MAGIC |---|---|
# MAGIC |`Ridge`| **alpha** = 1,10,50,200|
# MAGIC |`Random Forest`|**min_samples_lead** = 5,15|
# MAGIC
# MAGIC We are going to score each model on this metric:
# MAGIC * **CV Correlation** - calculcating if predicted `SOE` lines up with actual SOE.
# MAGIC * **CV RMSE** - Size of the error in yards (ideally lower)
# MAGIC * **2025 Correlation /RMSE** - calculated if predicted `SOE` lines up with actual SOE for the 2025 class.
# MAGIC
# MAGIC output table: `ml_wr_model_results`

# COMMAND ----------

import mlflow
from sklearn.model_selection import RepeatedKFold


# COMMAND ----------

N_REPEATS=10
N_ESTIMATORS=500

# COMMAND ----------

GRID = [("ridge", {"alpha": a}) for a in (1, 10, 50, 200)] + \
       [("random_forest", {"min_samples_leaf": m}) for m in (5, 15)]
folds = list(RepeatedKFold(n_splits=5, n_repeats=N_REPEATS, random_state=42).split(model_table))
results = []

# COMMAND ----------

# MAGIC %md
# MAGIC ## Guess the Average
# MAGIC
# MAGIC This is establishing the baseline of the model predicting everyones `SOE` average. If the model can't beat this then that means the Combien data is not telling everything.
# MAGIC
# MAGIC > Note: Doesnt use "Combine data"

# COMMAND ----------

with mlflow.start_run(run_name="baseline_mean") as run:
    base_pred = np.zeros(len(y))
    for tr_idx, va_idx in folds:
        base_pred[va_idx] = y[tr_idx].mean()
    base = {"cv_rmse": float(np.sqrt(np.mean((y - base_pred) ** 2))),
            "test_rmse": float(np.sqrt(np.mean((y[~is_train] - y[is_train].mean()) ** 2)))}
    mlflow.log_params({"model": "mean", "feature_set": "none"})
    mlflow.log_metrics(base)
    results.append({"run_id": run.info.run_id, "model": "baseline", "feature_set": "none", "params": "{}", **base})

# COMMAND ----------

# MAGIC %md
# MAGIC ## 30 Models
# MAGIC
# MAGIC In every feature set and each model setting:
# MAGIC 1. Fill any missing Combine results with the media, along with marking it as having missing data.
# MAGIC 2. Ridge related models scales every columns so no column dominates just because of its units.
# MAGIC 3. Score it whtin repeated 5-fold CV and the 2025 data. (Helps with small sample size)
# MAGIC 4. Train a final version on all receivers and save to MLFlow with scores.

# COMMAND ----------

from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.compose import ColumnTransformer
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error, mean_absolute_percentage_error
from scipy.stats import pearsonr, spearmanr
from sklearn.base import clone


# COMMAND ----------

mt = model_table.to_pandas()         

for feature_set, cols in FEATURE_SETS.items():
    for model_type, params in GRID:
        # fill missing test results with the median (+ a flag that it was missing), then fit
        if model_type == "ridge":
            prep = Pipeline([("impute", SimpleImputer(strategy="median", add_indicator=True)), ("scale", StandardScaler())])
            estimator = Ridge(alpha=params["alpha"])
        else:
            prep = SimpleImputer(strategy="median", add_indicator=True)
            estimator = RandomForestRegressor(n_estimators=N_ESTIMATORS, min_samples_leaf=params["min_samples_leaf"],
                                              max_features=0.5, random_state=0, n_jobs=-1)
        model = Pipeline([("prep", ColumnTransformer([("num", prep, cols)])), ("model", estimator)])

        with mlflow.start_run(run_name=f"{model_type}__{feature_set}") as run:
            oof = np.zeros((10, len(y)))                                     # cross-validation
            for k, (tr_idx, va_idx) in enumerate(folds):
                oof[k // 5, va_idx] = clone(model).fit(mt.iloc[tr_idx][cols], y[tr_idx]) \
                                                  .predict(mt.iloc[va_idx][cols])
            cv_pred = oof.mean(axis=0)
            test_pred = clone(model).fit(mt[is_train][cols], y[is_train]) \
                                    .predict(mt[~is_train][cols])  # 2025 final exam
            y_test = y[~is_train]
            metrics = {
                "cv_pearson": pearsonr(y, cv_pred)[0],
                "cv_pearson_sd": float(np.std([pearsonr(y, o)[0] for o in oof])),
                "cv_spearman": spearmanr(y, cv_pred).statistic,
                "cv_rmse": float(np.sqrt(np.mean((y - cv_pred) ** 2))),
                "cv_r2": r2_score(y, cv_pred),
                "test_pearson": pearsonr(y_test, test_pred)[0],
                "test_rmse": float(np.sqrt(np.mean((y_test - test_pred) ** 2))),
                "test_r2": r2_score(y_test, test_pred)}
            final_model = clone(model).fit(mt[cols], y)                  # production version: all receivers
            mlflow.log_params({"model": model_type, "feature_set": feature_set, "n_features": len(cols), **params})
            mlflow.log_metrics(metrics)
            mlflow.sklearn.log_model(final_model, name="model", serialization_format="cloudpickle",
                                     input_example=mt[cols].head(3),
                                     signature=infer_signature(mt[cols], final_model.predict(mt[cols])))
            results.append({"run_id": run.info.run_id, "model": model_type, "feature_set": feature_set,
                            "params": json.dumps(params), **metrics})

(spark.createDataFrame(pl.DataFrame(results).to_pandas())      # cache so future runs skip training
      .write.mode("overwrite").option("overwriteSchema", "true").saveAsTable("ml_wr_model_results"))

# COMMAND ----------

try:
    results = pl.DataFrame(results) if results else None   # use in-memory results if training just ran
except NameError:
    results = None
if results is None or results.is_empty():                 # otherwise load the cached table
    results = pl.from_pandas(spark.table("ml_wr_model_results").toPandas())
best_per_set = (results.filter(pl.col("model") != "baseline")
                .sort("cv_rmse")
                .unique(subset="feature_set", keep="first", maintain_order=True))
display(best_per_set.select("feature_set", "model", "params", "cv_pearson", "cv_pearson_sd", "cv_rmse",
                            "test_pearson", "test_rmse")
                .with_columns(pl.col(pl.Float64).round(3)))


# COMMAND ----------

# MAGIC %md
# MAGIC ### Results
# MAGIC
# MAGIC **`SIZE_ONLY` - Does size alone predict a good SOE?**
# MAGIC
# MAGIC Yes, with a CV of `.265` and a correlation of `.432`
# MAGIC
# MAGIC **Which one did worst in predicting SOE?**
# MAGIC
# MAGIC `BREAK_TRACKING` is worst and `-.22`, then `ALL` and `STOPWATCH` (.168, .187) afterwards.
# MAGIC
# MAGIC **Ridge** beats Random Forest at every level so its better suit for this small dataset.

# COMMAND ----------

# MAGIC %md
# MAGIC ## Best Model
# MAGIC
# MAGIC Our champion model is **`SIZE_ONLY`/ Ridge (alpha=50)**. It has the lowest CV RMSE error.

# COMMAND ----------

from mlflow import MlflowClient

# COMMAND ----------

mlflow.set_registry_uri("databricks-uc") # register models in Unity 
MODEL_NAME = "final_project_group_8.nfl_big_data_bowl_2027.nfl_wr_separation_model"



# COMMAND ----------

client = MlflowClient()
for row in best_per_set.rows(named=True):
    version = mlflow.register_model(f"runs:/{row['run_id']}/model", MODEL_NAME, tags={"feature_set": row["feature_set"]})
    client.set_registered_model_alias(MODEL_NAME, f"best_{row['feature_set']}", version.version)

champion_row = best_per_set.sort("cv_rmse").row(0, named=True)
champion_version = client.get_model_version_by_alias(MODEL_NAME, f"best_{champion_row['feature_set']}").version
client.set_registered_model_alias(MODEL_NAME, "champion", champion_version)
print(f"champion = {champion_row['feature_set']} / {champion_row['model']} {champion_row['params']} (version {champion_version})")

# COMMAND ----------

# MAGIC %md
# MAGIC ## View and write predictions 
# MAGIC
# MAGIC Then we load the score of every prediction from the `@champion` model into a new table.
# MAGIC
# MAGIC |Column|Meaning|
# MAGIC |--|--|
# MAGIC |`pred_soe`|prediction on the final model|
# MAGIC |`pred_soe_oof`|out-of-fold prediction. use this for fair predicted vs. actual check|
# MAGIC |`pred_soe_holdout`|2025 receivers only when the model is trained on 2023-2024|
# MAGIC |`error_oof`|pred_soe_off - soe how far off from teh fair prediction|
# MAGIC
# MAGIC ouput table: `ml_wr_separation_predictions`

# COMMAND ----------

champion = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}@champion")
champion_cols = FEATURE_SETS[champion_row["feature_set"]]
mt = model_table.to_pandas()          

predictions = pl.from_pandas(mt[["nfl_id", "display_name", "draft_year", "draft_overall_pick", "combine_height",
                                  "combine_weight", "break_flow", "soe", "soe_raw", "soe_n"]]).with_columns(
    pl.Series("pred_soe", champion.predict(mt[champion_cols])))

oof = np.zeros((10, len(y)))
for k, (tr_idx, va_idx) in enumerate(folds):
    oof[k // 5, va_idx] = clone(champion).fit(mt.iloc[tr_idx][champion_cols], y[tr_idx]) \
                                         .predict(mt.iloc[va_idx][champion_cols])
predictions = predictions.with_columns(
    pl.Series("pred_soe_oof", oof.mean(axis=0)))
holdout_model = clone(champion).fit(mt[is_train][champion_cols], y[is_train])
predictions = predictions.with_columns(
    pl.Series("pred_soe_holdout", np.where(~is_train, holdout_model.predict(mt[champion_cols]), np.nan)))
predictions = predictions.with_columns(
    (pl.col("pred_soe_oof") - pl.col("soe")).alias("error_oof"),
    pl.lit(str(champion_version)).alias("model_version"))

display(predictions)

# COMMAND ----------

(spark.createDataFrame(predictions.with_columns(pl.col("soe_n").cast(pl.Int64)).to_pandas())
      .write.mode("overwrite").option("overwriteSchema", "true")
      .saveAsTable("ml_wr_separation_predictions"))
display(predictions.sort("pred_soe", descending=True).head(10).with_columns(pl.col(pl.Float64).round(3)))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Predicted vs Actual
# MAGIC
# MAGIC Through here we compare our rpediction with each receivers actual SOE, and with the baseline. We look at **Correlation** (Does the model rank receivers in the right order???) and **RMSE vs RMSE Correlation** (How much error the model cuts compared with guessing?) 
# MAGIC
# MAGIC What we are looking for is that with the receivers ranked in quintiles by SOE in each split we expect its SOE value to increase, if it doesn't then the model didnt work.
# MAGIC
# MAGIC output table: `ml_wr_eval_quintiles`

# COMMAND ----------

hold = predictions.filter(pl.Series(~is_train))
evaluation = {
    "oof_pearson": pearsonr(predictions["soe"].to_numpy(), predictions["pred_soe_oof"].to_numpy())[0],
    "oof_rmse": float(np.sqrt(np.mean(predictions["error_oof"].to_numpy() ** 2))),
    "oof_rmse_baseline": float(np.sqrt(np.mean((y - y.mean()) ** 2))),
    "holdout_pearson": pearsonr(hold["soe"].to_numpy(), hold["pred_soe_holdout"].to_numpy())[0],
    "holdout_rmse": float(np.sqrt(np.mean((hold["soe"].to_numpy() - hold["pred_soe_holdout"].to_numpy()) ** 2))),
    "holdout_rmse_baseline": float(np.sqrt(np.mean((hold["soe"].to_numpy() - y[is_train].mean()) ** 2))),
    "target_reliability": float(RELIABILITY)}

n = predictions.height
predictions = predictions.with_columns(
    (((pl.col("pred_soe_oof").rank(method="ordinal") - 1) * 5) // n + 1).cast(pl.Int64).alias("quintile"))
quintiles = (predictions.group_by("quintile").agg(
        n=pl.len().cast(pl.Int64),
        predicted=pl.col("pred_soe_oof").mean(),
        actual=pl.col("soe").mean(),
        actual_raw=pl.col("soe_raw").mean(),
        median_weight=pl.col("combine_weight").median())
    .sort("quintile"))
evaluation["lightest_minus_heaviest_fifth_yd"] = float(quintiles["actual_raw"][-1] - quintiles["actual_raw"][0])


# COMMAND ----------

with mlflow.start_run(run_name=f"evaluation_v{champion_version}"):
    mlflow.log_params({"stage": "evaluation", "champion_version": champion_version,
                       "feature_set": champion_row["feature_set"]})
    mlflow.log_metrics(evaluation)
    mlflow.log_table(quintiles.to_pandas(), "eval_quintiles.json")
    if "translation" in globals():
        mlflow.log_table(translation.to_pandas(), "break_translation.json")
    mlflow.log_table(separation_value.to_pandas(), "separation_value.json")

display(quintiles)
display(quintiles.with_columns(pl.col(pl.Float64).round(3)))
print(json.dumps({k: round(v, 3) for k, v in evaluation.items()}, indent=1))

# COMMAND ----------

(spark.createDataFrame(quintiles.to_pandas()).write.mode("overwrite").option("overwriteSchema", "true")
      .saveAsTable("ml_wr_eval_quintiles"))

# COMMAND ----------

# MAGIC %md
# MAGIC Potentially can be used for dashboard.

# COMMAND ----------

# MAGIC %md
# MAGIC ## Charts
# MAGIC
# MAGIC

# COMMAND ----------

# DBTITLE 1,Chart colors
BLUE, ORANGE, INK = "#2a78d6", "#eb6834", "#1B2430"

# COMMAND ----------

# MAGIC %md
# MAGIC
# MAGIC ### Yes or No: Open Receivers get the ball more?
# MAGIC
# MAGIC **Blue** -> How often the receiver is thrown to?
# MAGIC
# MAGIC **Orange** -> How often those throws are caught?
# MAGIC
# MAGIC Both factors rise as yards goes up.

# COMMAND ----------

# DBTITLE 1,Chart 1: open receivers
fig1, ax1 = plt.subplots(figsize=(7, 5))
xb = np.arange(len(by_band))
ax1.bar(xb - 0.2, by_band["target_rate"].to_numpy(), 0.38, color=BLUE, label="Thrown to")
ax1.bar(xb + 0.2, by_band["catch_rate"].to_numpy(), 0.38, color=ORANGE, label="Caught, when thrown to")
ax1.set_xticks(xb, by_band["sep_band"].to_numpy()); ax1.legend(frameon=False)
ax1.set(title="Do open receivers get the ball??", xlabel="Separation when the ball is thrown", ylabel="Share of routes / throws")
fig1.tight_layout()
display(fig1)

# COMMAND ----------

# MAGIC %md
# MAGIC ### Which feature predicts separation the best???
# MAGIC
# MAGIC **Bars** -> Cross-Validation correlation
# MAGIC
# MAGIC **Orange** -> Champion Model
# MAGIC
# MAGIC **Diamonds** -> 2025 class
# MAGIC
# MAGIC > **Note**: If bar is on the left....bad guessing

# COMMAND ----------

# DBTITLE 1,Chart 2: feature-set correlations
order = ["break_tracking", "all", "stopwatch", "size_plus_flow", "size_only"]
labels = ["Break measurements", "Stopwatch + breaks", "Stopwatch + size", "Size + Break Flow", "Height + weight"]
b = best_per_set.join(pl.DataFrame({"feature_set": order, "ord": range(5)}), on="feature_set").sort("ord")
fig2, ax2 = plt.subplots(figsize=(7, 5))
ax2.barh(range(5), b["cv_pearson"].to_numpy(), xerr=b["cv_pearson_sd"].to_numpy(),
         color=[ORANGE if o == champion_row["feature_set"] else BLUE for o in order])
ax2.scatter(b["test_pearson"].to_numpy(), range(5), marker="D", s=80, color=INK, zorder=3)
ax2.set_yticks(range(5), labels); ax2.axvline(0, color="grey")
ax2.set(title="Q2/Q3: correlation with NFL separation", xlabel="r (bars: CV, diamonds: 2025)")
fig2.tight_layout()
display(fig2)

# COMMAND ----------

# MAGIC %md
# MAGIC #### 5-Fold Predicted vs Actual
# MAGIC
# MAGIC Receiver sorted in 5 groups
# MAGIC
# MAGIC **Orange** -> Actual SOE
# MAGIC
# MAGIC **Blue** -> Predicted SOE

# COMMAND ----------

# DBTITLE 1,Chart 3: predicted vs actual
fig3, ax3 = plt.subplots(figsize=(7, 5))
ax3.bar(np.arange(5) - 0.2, quintiles["predicted"].to_numpy(), 0.38, color=BLUE, label="Predicted")
ax3.bar(np.arange(5) + 0.2, quintiles["actual"].to_numpy(), 0.38, color=ORANGE, label="Actual")
ax3.set_xticks(range(5), [f"Q{q}\n{w:.0f} lb" for q, w in zip(quintiles["quintile"], quintiles["median_weight"])])
ax3.axhline(0, color="grey"); ax3.legend(frameon=False)
ax3.set(title="Predicted vs actual (out-of-fold)", ylabel="Separation over expected (yd)")
fig3.tight_layout()
display(fig3)

# COMMAND ----------

soe_vs = {(r["separation_measure"], r["success_measure"]): r["correlation"] for r in separation_value.rows(named=True)}
if "translation" in globals():
    link_a = [round(translation["combine_to_game_r"].min(), 2), round(translation["combine_to_game_r"].max(), 2)]
    link_b = round(translation["game_break_to_separation_r"].abs().max(), 2)
else:
    link_a = link_b = None
print(json.dumps({
    "Q1 single plays: thrown-to rate, 0–1 yd vs 5+ yd open": [round(by_band["target_rate"][0], 2), round(by_band["target_rate"][-1], 2)],
    "Q1 single plays: catch rate, 0–1 yd vs 5+ yd open": [round(by_band["catch_rate"][0], 2), round(by_band["catch_rate"][-1], 2)],
    "Q1 receivers: SOE vs targets per route (r)": round(soe_vs[("soe", "target_rate")], 2),
    "Q1 receivers: SOE vs yards per route (r)": round(soe_vs[("soe", "yards_per_route")], 2),
    "Q1 receivers: SOE vs starter rate (r)": round(soe_vs[("soe", "starter_rate")], 2),
    "Q1 receivers: separation when targeted vs yards per route (r)": round(soe_vs[("sep_when_targeted", "yards_per_route")], 2),
    "SOE reliability (30+ routes)": round(RELIABILITY, 2),
    "Q2 champion": f"{champion_row['feature_set']} / {champion_row['model']}",
    "Q2 CV correlation": round(evaluation["oof_pearson"], 2),
    "Q2 2025 exam correlation": round(evaluation["holdout_pearson"], 2),
    "Q2 error cut vs guessing the average, CV %": round(100 * (1 - evaluation["oof_rmse"] / evaluation["oof_rmse_baseline"]), 1),
    "Q2 error cut vs guessing the average, 2025 %": round(100 * (1 - evaluation["holdout_rmse"] / evaluation["holdout_rmse_baseline"]), 1),
    "Q3 break measurements alone, CV correlation": round(best_per_set.filter(pl.col("feature_set") == "break_tracking")["cv_pearson"][0], 2),
    "Q3 link A (Combine cut -> game cut), r range": link_a,
    "Q3 link B (game cut -> separation), largest |r|": link_b}, indent=1))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Conclusion
# MAGIC
# MAGIC **Main question**: does the way a receiver makes his breaks at the Combine predict how much separation he gets in the NFL, and does that separation make him a good receiver? No, on both counts.
# MAGIC
# MAGIC Our study tests a chain of ideas:
# MAGIC
# MAGIC **`Combine data → Separation Over Expected (SOE) → good NFL receiver`**
# MAGIC
# MAGIC We built one metric, SOE (how much more open than expected a receiver gets), tested whether it goes with being a good receiver (Q1), then tried to predict it from Combine data (Q2/Q3). The chain breaks at both links.
# MAGIC
# MAGIC #### Does separation go with being a good receiver? 
# MAGIC
# MAGIC **On single plays, yes**. _Across a career, no_.
# MAGIC
# MAGIC * On any one play, being open matters a lot. Receivers 5+ yards open are thrown to about twice as often as receivers within 1 yard (27% vs 14%), and those throws are caught about three times as often (79% vs 27%).
# MAGIC
# MAGIC * But receivers with a higher SOE **_don’t_** earn more targets per route (r = −0.02), gain more yards per route (r = −0.05) or start more often (r = −0.13). **_All are close to 0_**. Being “the receiver who’s usually more open than expected” doesn’t, by itself, make someone a productive NFL receiver.
# MAGIC
# MAGIC * The one link: receivers who are more open on the plays they’re targeted gain more yards per route (r = 0.23).
# MAGIC
# MAGIC * `SOE` is a partly repeatable skill (reliability 0.58), but catching in traffic, yards after the catch and the quarterback’s trust matter too.
# MAGIC
# MAGIC #### Can Combine data predict SOE? 
# MAGIC
# MAGIC **_Only a little._**
# MAGIC
# MAGIC The best model is **_Ridge regression on just height and weight_**. Its correlation is **0.27** in cross-validation and **0.43** on the 2025 class, and it cuts prediction error by only 3.6% (CV) to 7.6% (2025) compared with guessing the average.  Lighter receivers get slightly more open than expected: the fifth of receivers the model ranks highest (median 176 lb) beat the fifth it ranks lowest (median 214 lb) by about 0.15 yd.  Because SOE is only partly consistent, the best any model could reach is a correlation of about 0.76. Most of what makes a receiver get open isn’t captured at the Combine.
# MAGIC
# MAGIC #### Do Combine break measurements help? 
# MAGIC
# MAGIC **_No._**
# MAGIC
# MAGIC On their own they predict SOE worse than guessing the average (correlation −0.22).
# MAGIC Adding them to other Combine data makes predictions worse, not better: size alone 0.27 vs. size + Break Flow 0.25, and stopwatch 0.19 vs. stopwatch + breaks 0.17.
# MAGIC
# MAGIC To put it all together, even if the Combine could predict separation perfectly, a receiver’s average separation still wouldn’t tell us who becomes a good NFL receiver. In practice, the Combine predicts separation only weakly, and the new break measurements don’t help at all.
# MAGIC
# MAGIC ##### So what does this mean?
# MAGIC
# MAGIC * **Height and weight** give a small edge: lighter receivers tend to get slightly more open than expected.
# MAGIC
# MAGIC * Being open matters on each play, but a _receiver’s average separation isn’t enough to judge him_. Look at what he does when targeted: catches, yards after the catch and production per route.
# MAGIC
# MAGIC #### Limitations
# MAGIC
# MAGIC * Only 106 receivers from three draft classes (37 in the 2025 test), so results can shift with more data.
# MAGIC * Separation is measured only at the moment the ball is thrown.
# MAGIC