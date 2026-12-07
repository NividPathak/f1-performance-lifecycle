# every supervised model on the site, scored on the same 440 driver-races from 2023
# run all the other model scripts first (this reads their results files)

import json

import numpy as np
import pandas as pd
from sklearn.ensemble import AdaBoostClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

import plot_style as ps
from paths import M3_DATA, M4_DATA, M5_DATA, M5_IMG
from prep_supervised import CLASSES, FEATURES

plt = ps.plt
nb = json.loads((M3_DATA / "nb_results.json").read_text())
dt = json.loads((M3_DATA / "dt_results.json").read_text())
reg = json.loads((M4_DATA / "regression_results.json").read_text())
ada = json.loads((M4_DATA / "adaboost_results.json").read_text())
gb = json.loads((M5_DATA / "gb_results.json").read_text())
xg = json.loads((M5_DATA / "xgb_results.json").read_text())

train = pd.read_csv(M3_DATA / "train.csv")
test = pd.read_csv(M3_DATA / "test.csv")
for df in (train, test):
    df["log_team_form"] = np.log1p(df["team_form"])
    df["log_driver_form"] = np.log1p(df["driver_form"])
y_train, y_test = train["result"], test["result"]
two = lambda y: (y != "No points").astype(int)

# logistic regression only did top 10 or not in part 4, so fit the 3-class (multinomial) version here
LOG_FEATURES = ["quali_position", "grid_penalty", "log_team_form", "log_driver_form"]
logit3 = LogisticRegression(max_iter=5000).fit(train[LOG_FEATURES], y_train)
logit3_acc = logit3.score(test[LOG_FEATURES], y_test)

teams = sorted(train["constructor_name"].unique())
ada_train = pd.read_csv(M4_DATA / "ada_train.csv")
ada_test = pd.read_csv(M4_DATA / "ada_test.csv")
X_train, X_test = ada_train.drop(columns="result"), ada_test.drop(columns="result")
ada2 = AdaBoostClassifier(DecisionTreeClassifier(max_depth=1), n_estimators=ada["all"]["n_estimators"],
                          learning_rate=ada["all"]["learning_rate"], random_state=0).fit(X_train, two(y_train))
ada2_acc = ada2.score(X_test, two(y_test))

rows = [
    ("Baseline: always 'No points'", "none", 0.5, 0.5),
    ("Baseline: grid-only rule", "grid", nb["accuracy"]["Grid-only rule"], nb["two_class"]["Grid-only rule"]),
    ("Multinomial Naive Bayes", "5 pre-race, binned", nb["accuracy"]["Multinomial NB"], nb["two_class"]["Multinomial NB"]),
    ("Bernoulli Naive Bayes", "5 pre-race, binned", nb["accuracy"]["Bernoulli NB"], nb["two_class"]["Bernoulli NB"]),
    ("Gaussian Naive Bayes", "5 pre-race", nb["accuracy"]["Gaussian NB (raw numbers)"], None),
    ("Decision tree A (depth 3)", "5 pre-race", dt["trees"]["A"]["test_acc"], dt["two_class"]["test_acc"]),
    ("Decision tree B (depth 3)", "all 8", dt["trees"]["B"]["test_acc"], None),
    ("Logistic regression", "4 pre-race", logit3_acc, reg["logistic"]["compare"]["Logistic regression"]["accuracy"]),
    ("AdaBoost (281 stumps)", "all 8 + team", ada["all"]["test_acc"], ada2_acc),
    (f"Gradient boosting ({gb['n_estimators']} trees)", "all 8 + team", gb["test_acc"], gb["two_class_acc"]),
    (f"XGBoost ({xg['n_trees']} trees)", "all 8 + team", xg["test_acc"], xg["two_class_acc"]),
]
board = pd.DataFrame(rows, columns=["model", "features", "acc3", "acc2"])
print(board.to_string())

# how sure is the gap between xgboost and the best single tree? bootstrap the 440 test rows
tree_b = DecisionTreeClassifier(criterion="entropy", max_depth=3, random_state=0).fit(train[FEATURES], y_train)
right_tree = (tree_b.predict(test[FEATURES]) == y_test).values
xgb_pred = pd.read_csv(M5_DATA / "xgb_test_pred.csv")["pred"].values
right_xgb = (np.array(CLASSES)[xgb_pred] == y_test.values)
rng = np.random.default_rng(0)
diffs = []
for _ in range(5000):
    i = rng.integers(0, len(y_test), len(y_test))
    diffs.append(right_xgb[i].mean() - right_tree[i].mean())
lo, hi = np.percentile(diffs, [2.5, 97.5])
out = {"table": board.round(4).replace({np.nan: None}).to_dict(orient="records"),
       "xgb_vs_tree_b": {"diff": round(float(right_xgb.mean() - right_tree.mean()), 4), "ci95": [round(lo, 4), round(hi, 4)],
                         "xgb_only_right": int((right_xgb & ~right_tree).sum()), "tree_only_right": int((right_tree & ~right_xgb).sum())}}
print(out["xgb_vs_tree_b"])
(M5_DATA / "model_comparison.json").write_text(json.dumps(out, indent=1))

fig, ax = plt.subplots(figsize=(10, 5.6))
b = board.sort_values("acc3")
col = [ps.RED if "XGBoost" in m or "Gradient" in m else "#6b6b75" if "Baseline" in m else ps.ICE for m in b["model"]]
ax.barh(b["model"], b["acc3"], color=col)
for i, v in enumerate(b["acc3"]):
    ax.text(v + 0.004, i, f"{v:.1%}", va="center", fontsize=10)
ax.set_xlim(0.45, 0.8)
ax.set_xlabel("accuracy on the 2023 season (Podium / Points / No points)")
ax.grid(axis="y", visible=False)
ax.set_title("Every supervised model on the same 440 driver-races", loc="left")
ps.save(fig, M5_IMG / "model_comparison.png")
