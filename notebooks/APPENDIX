# Databricks notebook source
# MAGIC %pip install polars

# COMMAND ----------

# MAGIC %pip install lightgbm 

# COMMAND ----------

spark.sql("USE CATALOG final_project_group_8")

# COMMAND ----------

# MAGIC %md
# MAGIC ## A: `ml_route_separation` Model Comparison
# MAGIC * Random Forst 
# MAGIC * LightGBM
# MAGIC * Ridge

# COMMAND ----------

import numpy as np
import polars as pl
from sklearn.model_selection import GroupKFold
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from lightgbm import LGBMRegressor

# COMMAND ----------

# load the gold table
CONTEXT_CAT = ["route_ran", "team_coverage_man_zone", "team_coverage_type", "lined_up_position",
               "offense_formation", "receiver_alignment"]
CONTEXT_NUM = ["cushion", "down", "yards_to_go", "yards_to_endzone", "quarter", "score_diff", "motion"]

routes_pl = pl.from_pandas(spark.table("nfl_big_data_bowl_2027.gold_wr_routes").toPandas())
routes_pl = routes_pl.with_columns(
    [pl.col(c).cast(pl.Utf8).fill_null("NA") for c in CONTEXT_CAT]
    + [pl.col(c).cast(pl.Float64, strict=False) for c in CONTEXT_NUM + ["separation"]]
)
routes_pl = routes_pl.with_columns(pl.col(CONTEXT_NUM).fill_nan(None))   

y = routes_pl["separation"].to_numpy()
players_group = routes_pl["nfl_id"].to_numpy()
route_ran = routes_pl["route_ran"]

# build feature matrix: ridge and rf
dummies = routes_pl.select(CONTEXT_CAT).to_dummies()
num_raw = routes_pl.select(CONTEXT_NUM).to_numpy()                      
dummy_array = dummies.to_numpy().astype(float)

# build feature matrix: lgbm
lgbm_frame = routes_pl.select(
    [pl.col(c).cast(pl.Categorical).to_physical().alias(c) for c in CONTEXT_CAT] + CONTEXT_NUM
)
X_lgbm = lgbm_frame.to_numpy().astype(float)
cat_index = list(range(len(CONTEXT_CAT))) 

# build prediction column
pred_mean = np.zeros(len(y))
pred_route = np.zeros(len(y))
pred_ridge = np.zeros(len(y))
pred_rf = np.zeros(len(y))
pred_lgbm = np.zeros(len(y))

for fold, (train_idx, test_idx) in enumerate(GroupKFold(n_splits=5).split(X_lgbm, y, groups=players_group), start=1):
    y_train = y[train_idx]

    train_means = np.nanmean(num_raw[train_idx], axis=0)
    num_filled = np.where(np.isnan(num_raw), train_means, num_raw)
    X_onehot = np.hstack([dummy_array, num_filled])

    # overall avg
    pred_mean[test_idx] = y_train.mean()

    # calculate avg serpation based on rotue type
    route_avg = (pl.DataFrame({"route_ran": route_ran.gather(train_idx), "separation": y_train})
                 .group_by("route_ran").agg(pl.col("separation").mean().alias("route_avg")))
    pred_route[test_idx] = (pl.DataFrame({"route_ran": route_ran.gather(test_idx)})
                            .join(route_avg, on="route_ran", how="left", maintain_order="left")
                            ["route_avg"].fill_null(y_train.mean()).to_numpy())

    # ridge
    scaler = StandardScaler().fit(X_onehot[train_idx])
    ridge = Ridge(alpha=1.0).fit(scaler.transform(X_onehot[train_idx]), y_train)
    pred_ridge[test_idx] = ridge.predict(scaler.transform(X_onehot[test_idx]))

    # rf
    rf = RandomForestRegressor(n_estimators=300, min_samples_leaf=50, n_jobs=-1, random_state=0)
    rf.fit(X_onehot[train_idx], y_train)
    pred_rf[test_idx] = rf.predict(X_onehot[test_idx])

    # lgbm
    lgbm = LGBMRegressor(n_estimators=400, learning_rate=0.05, num_leaves=31, min_child_samples=50,
                         subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=0, verbose=-1)
    lgbm.fit(X_lgbm[train_idx], y_train, categorical_feature=cat_index)
    pred_lgbm[test_idx] = lgbm.predict(X_lgbm[test_idx])

    print(f"fold {fold} done")

# comparison table
approaches = ["Guess the overall average", "Average for that route type only", "Ridge (straight-line model)",
              "Random forest", "LightGBM"]
predictions = [pred_mean, pred_route, pred_ridge, pred_rf, pred_lgbm]

model_comparison_context = pl.DataFrame({
    "approach": approaches,
    "r2_pct": [round(100 * r2_score(y, p), 1) for p in predictions],
    "typical_error_yd": [round(float(np.sqrt(mean_squared_error(y, p))), 2) for p in predictions],
})

print(f"{routes_pl.height:,d} routes from {routes_pl['nfl_id'].n_unique()} receivers")
display(model_comparison_context)


# COMMAND ----------

