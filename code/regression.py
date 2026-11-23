# linear regression (finishing position) + logistic regression (top 10 or not)
# uses the same 2021-22 / 2023 split as milestone 3, run prep_supervised.py first

import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, log_loss, mean_absolute_error,
                             mean_squared_error, r2_score, roc_auc_score)
from sklearn.naive_bayes import MultinomialNB

import plot_style as ps
from paths import CLEANED_CSV, M3_DATA, M4_DATA, M4_IMG
from sample_format import table_rows

plt = ps.plt
M4_DATA.mkdir(parents=True, exist_ok=True)

# grid = quali + penalty, so grid itself is left out (it would be perfectly collinear)
LIN_FEATURES = ["quali_position", "grid_penalty", "team_form", "driver_form"]
LOG_FEATURES = ["quali_position", "grid_penalty", "log_team_form", "log_driver_form"]
NICE = {"quali_position": "quali position", "grid_penalty": "grid penalty", "team_form": "team form",
        "driver_form": "driver form", "log_team_form": "log(1 + team form)", "log_driver_form": "log(1 + driver form)"}


def load(name):
    d = pd.read_csv(M3_DATA / name)
    clean = pd.read_csv(CLEANED_CSV)[["season", "round", "driver_code", "final_position_num", "did_not_finish"]]
    d = d.merge(clean, on=["season", "round", "driver_code"], how="left")
    d["finish_position"] = d["final_position_num"].where(~d["did_not_finish"])
    d["scored_points"] = (d["result"] != "No points").astype(int)
    # form is very skewed (lots of 0s, a few teams on 15+) so log it for the logistic model
    d["log_team_form"] = np.log1p(d["team_form"])
    d["log_driver_form"] = np.log1p(d["driver_form"])
    return d


train = load("train.csv")
test = load("test.csv")
keep = ["season", "round", "driver_code", "constructor_name", "grid"] + LIN_FEATURES
keep += ["log_team_form", "log_driver_form", "finish_position", "scored_points"]
pd.concat([train, test])[keep].round(3).to_csv(M4_DATA / "regression_data.csv", index=False)
train[keep].round(3).to_csv(M4_DATA / "reg_train.csv", index=False)
test[keep].round(3).to_csv(M4_DATA / "reg_test.csv", index=False)

results = {}

# linear regression, finishers only (a DNF has no finishing position)
lin_train = train[train["finish_position"].notna()]
lin_test = test[test["finish_position"].notna()]
lin = LinearRegression().fit(lin_train[LIN_FEATURES], lin_train["finish_position"])
pred = lin.predict(lin_test[LIN_FEATURES])
base = LinearRegression().fit(lin_train[["grid"]], lin_train["finish_position"])
base_pred = base.predict(lin_test[["grid"]])
results["linear"] = {
    "n_train": len(lin_train), "n_test": len(lin_test),
    "rmse": round(mean_squared_error(lin_test["finish_position"], pred) ** 0.5, 3),
    "mae": round(mean_absolute_error(lin_test["finish_position"], pred), 3),
    "r2": round(r2_score(lin_test["finish_position"], pred), 3),
    "train_r2": round(lin.score(lin_train[LIN_FEATURES], lin_train["finish_position"]), 3),
    "grid_only": {"rmse": round(mean_squared_error(lin_test["finish_position"], base_pred) ** 0.5, 3),
                  "mae": round(mean_absolute_error(lin_test["finish_position"], base_pred), 3),
                  "r2": round(r2_score(lin_test["finish_position"], base_pred), 3)},
    "intercept": round(lin.intercept_, 3),
    "coef": dict(zip(LIN_FEATURES, lin.coef_.round(3))),
}
# the same coefficients on standardized inputs, to compare size
std = lin_train[LIN_FEATURES].std()
results["linear"]["coef_per_sd"] = dict(zip(LIN_FEATURES, (lin.coef_ * std.values).round(3)))
print("linear:", json.dumps(results["linear"], indent=1, default=float))


# logistic regression: top 10 or not
y_train = train["scored_points"]
y_test = test["scored_points"]
logit = LogisticRegression(max_iter=5000).fit(train[LOG_FEATURES], y_train)
p_test = logit.predict_proba(test[LOG_FEATURES])[:, 1]
log_pred = (p_test >= 0.5).astype(int)
raw = LogisticRegression(max_iter=5000).fit(train[LIN_FEATURES], y_train)

nb_train = pd.read_csv(M3_DATA / "nb_train.csv")
nb_test = pd.read_csv(M3_DATA / "nb_test.csv")
Xb_train = nb_train.drop(columns="result")
Xb_test = nb_test.drop(columns="result")
mnb = MultinomialNB(alpha=1.0).fit(Xb_train, y_train)
p_nb = mnb.predict_proba(Xb_test)[:, 1]
logit_bins = LogisticRegression(max_iter=5000).fit(Xb_train, y_train)
p_bins = logit_bins.predict_proba(Xb_test)[:, 1]

compare = {}
for name, p in [("Logistic regression", p_test), ("Logistic, raw form", raw.predict_proba(test[LIN_FEATURES])[:, 1]),
                ("Logistic on NB's bins", p_bins), ("Multinomial NB (Part 3)", p_nb)]:
    compare[name] = {"accuracy": round(accuracy_score(y_test, p >= 0.5), 4), "log_loss": round(log_loss(y_test, p), 4),
                     "auc": round(roc_auc_score(y_test, p), 4)}
compare["Grid-only rule"] = {"accuracy": round(((test["grid"] <= 10).astype(int) == y_test).mean(), 4)}
results["logistic"] = {
    "intercept": round(logit.intercept_[0], 3),
    "coef": dict(zip(LOG_FEATURES, logit.coef_[0].round(4))),
    "odds_ratio": dict(zip(LOG_FEATURES, np.exp(logit.coef_[0]).round(3))),
    "cm": confusion_matrix(y_test, log_pred, labels=[1, 0]).tolist(),
    "train_acc": round(logit.score(train[LOG_FEATURES], y_train), 4),
    "compare": compare,
}
print("logistic:", json.dumps(results["logistic"], indent=1, default=float))
(M4_DATA / "regression_results.json").write_text(json.dumps(results, indent=1, default=float))


tables_file = M4_DATA / "sample_tables.json"
tables = json.loads(tables_file.read_text()) if tables_file.exists() else {}
show = ["season", "round", "driver_code", "constructor_name"] + LIN_FEATURES + ["finish_position", "scored_points"]
race = train[(train["season"] == 2022) & (train["round"] == 1)]
tables["reg_labeled"] = table_rows(pd.concat([race[race["finish_position"].notna()].head(6), race[race["finish_position"].isna()]])[show])
model_cols = LIN_FEATURES + ["log_team_form", "log_driver_form", "finish_position", "scored_points"]
tables["reg_train"] = table_rows(train[model_cols].sample(6, random_state=3))
tables["reg_test"] = table_rows(test[model_cols].sample(6, random_state=3))
tables_file.write_text(json.dumps(tables, indent=1))


# overview: same quali column, two kinds of target
rng = np.random.default_rng(0)
fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
ax = axes[0]
ax.scatter(lin_train["quali_position"] + rng.uniform(-0.25, 0.25, len(lin_train)), lin_train["finish_position"], s=10,
           color=ps.ICE, alpha=0.5, edgecolor="none")
one = LinearRegression().fit(lin_train[["quali_position"]], lin_train["finish_position"])
xs = np.linspace(1, 20, 50)
ax.plot(xs, one.predict(pd.DataFrame({"quali_position": xs})), color=ps.RED, lw=2.6,
        label=f"finish = {one.intercept_:.2f} + {one.coef_[0]:.2f} x quali")
ax.set_xlabel("qualifying position")
ax.set_ylabel("finishing position")
ax.invert_yaxis()
ax.legend(frameon=False, loc="lower right")
ax.set_title("Linear: predicts a number", loc="left")
ax = axes[1]
ax.scatter(train["quali_position"] + rng.uniform(-0.25, 0.25, len(train)), y_train + rng.uniform(-0.05, 0.05, len(train)),
           s=10, color=ps.ICE, alpha=0.4, edgecolor="none")
one_log = LogisticRegression().fit(train[["quali_position"]], y_train)
ax.plot(xs, one_log.predict_proba(pd.DataFrame({"quali_position": xs}))[:, 1], color=ps.RED, lw=2.6, label="P(top 10)")
cut = -one_log.intercept_[0] / one_log.coef_[0][0]
ax.axhline(0.5, color=ps.DIM, ls="--", lw=1)
ax.axvline(cut, color=ps.DIM, ls=":", lw=1)
ax.text(cut + 0.3, 0.55, f"p = 0.5 at quali P{cut:.1f}", color=ps.DIM, fontsize=9)
ax.set_yticks([0, 0.5, 1], ["0  no points", "0.5", "1  top 10"])
ax.set_xlabel("qualifying position")
ax.legend(frameon=False, loc="upper right")
ax.set_title("Logistic: predicts a probability, then a class", loc="left")
fig.tight_layout()
ps.save(fig, M4_IMG / "reg_concept_linear_vs_logistic.png")

z = np.linspace(-6, 6, 300)
fig, ax = plt.subplots(figsize=(10, 4.4))
ax.plot(z, 1 / (1 + np.exp(-z)), color=ps.RED, lw=2.6)
ax.axhline(0.5, color=ps.DIM, ls="--", lw=1)
ax.fill_between(z, 0, 1, where=z >= 0, color=ps.ICE, alpha=0.08)
ax.text(3.2, 0.12, "predict: top 10", color=ps.ICE, fontsize=11)
ax.text(-5.6, 0.85, "predict: no points", color=ps.DIM, fontsize=11)
examples = [("NOR '23 Singapore\nQ P4, McLaren", test[(test["round"] == 15) & (test["driver_code"] == "NOR")]),
            ("SAR '23 Singapore\nQ P18, Williams", test[(test["round"] == 15) & (test["driver_code"] == "SAR")])]
for label, row in examples:
    zz = logit.decision_function(row[LOG_FEATURES])[0]
    pp = 1 / (1 + np.exp(-zz))
    ax.scatter([zz], [pp], s=70, color=ps.AMBER, zorder=5)
    ax.annotate(f"{label}\nz = {zz:.2f}, p = {pp:.2f}", (zz, pp), xytext=(zz + (0.6 if zz < 0 else -3.6), pp + (0.12 if zz < 0 else -0.33)),
                fontsize=9, color=ps.TEXT, arrowprops=dict(arrowstyle="-", color=ps.DIM))
ax.set_xlabel("linear score  z = b0 + b1 x quali + b2 x penalty + b3 x log team form + b4 x log driver form")
ax.set_ylabel("p = 1 / (1 + e^-z)")
ax.set_title("The sigmoid turns any score into a probability between 0 and 1", loc="left")
ps.save(fig, M4_IMG / "reg_concept_sigmoid.png")


# results: predicted vs actual
fig, ax = plt.subplots(figsize=(8.6, 7))
cols = [ps.TEAM_COLORS[t] for t in lin_test["constructor_name"]]
ax.scatter(pred, lin_test["finish_position"] + rng.uniform(-0.2, 0.2, len(lin_test)), c=cols, s=24, edgecolor="white",
           linewidth=0.3)
ax.plot([1, 20], [1, 20], color=ps.DIM, ls="--", lw=1.2, label="perfect prediction")
ax.set_xlim(0, 21)
ax.set_ylim(21, 0)
ax.set_xlabel("predicted finishing position")
ax.set_ylabel("actual finishing position")
ax.set_title(f"2023 finishers: MAE {results['linear']['mae']:.2f} places, R² {results['linear']['r2']:.2f}", loc="left")
ps.team_legend(ax, loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False)
ps.save(fig, M4_IMG / "reg_pred_vs_actual.png")

fig, ax = plt.subplots(figsize=(10, 4))
resid = lin_test["finish_position"] - pred
bins = lin_test["finish_position"].astype(int)
mean_resid = resid.groupby(bins).mean()
ax.bar(mean_resid.index, mean_resid.values, color=[ps.ICE if v < 0 else ps.RED for v in mean_resid.values])
ax.axhline(0, color=ps.DIM, lw=1)
ax.set_xticks(range(1, 21))
ax.set_xlabel("actual finishing position")
ax.set_ylabel("actual minus predicted")
ax.set_title("Average miss by where drivers actually finished", loc="left")
ax.grid(axis="x", visible=False)
ps.save(fig, M4_IMG / "reg_residuals.png")

fig, ax = plt.subplots(figsize=(9, 3.4))
vals = [results["linear"]["coef_per_sd"][f] for f in LIN_FEATURES]
ax.barh([NICE[f] for f in LIN_FEATURES], vals, color=[ps.RED if v > 0 else ps.ICE for v in vals])
for i, (f, v) in enumerate(zip(LIN_FEATURES, vals)):
    ax.text(v + (0.05 if v > 0 else -0.05), i, f"{v:+.2f}  (raw: {results['linear']['coef'][f]:+.3f} per unit)",
            va="center", ha="left" if v > 0 else "right", fontsize=9.5)
ax.axvline(0, color=ps.DIM, lw=1)
ax.set_xlim(-4.2, 4.2)
ax.invert_yaxis()
ax.set_xlabel("change in predicted finishing position for +1 standard deviation (positive = further back)")
ax.grid(axis="y", visible=False)
ax.set_title("Linear regression coefficients", loc="left")
ps.save(fig, M4_IMG / "reg_coefficients.png")


fig, ax = plt.subplots(figsize=(5.6, 4.8))
cm = np.array(results["logistic"]["cm"])
rec = cm / cm.sum(axis=1, keepdims=True)
ax.imshow(rec, cmap="magma", vmin=0, vmax=1)
for i in range(2):
    for j in range(2):
        ax.text(j, i, f"{cm[i, j]}\n{rec[i, j]:.0%}", ha="center", va="center", fontsize=12,
                color="black" if rec[i, j] > 0.55 else "white")
ax.set_xticks([0, 1], ["Top 10", "No points"])
ax.set_yticks([0, 1], ["Top 10", "No points"])
ax.set_xlabel("predicted")
ax.set_ylabel("actual")
ax.set_title(f"Logistic regression ({compare['Logistic regression']['accuracy']:.1%})", loc="left", fontsize=12)
ax.grid(False)
ps.save(fig, M4_IMG / "reg_logit_confusion.png")

fig, ax = plt.subplots(figsize=(10, 4.6))
q = np.arange(1, 21)
for tf, col, lab in [(0.5, "#9a9aa3", "team form 0.5 (backmarker)"), (4, ps.ICE, "team form 4 (midfield)"),
                     (14, ps.RED, "team form 14 (front-runner)")]:
    grid_df = pd.DataFrame({"quali_position": q, "grid_penalty": 0, "log_team_form": np.log1p(tf), "log_driver_form": np.log1p(tf)})
    ax.plot(q, logit.predict_proba(grid_df[LOG_FEATURES])[:, 1], marker="o", color=col, label=lab)
ax.axhline(0.5, color=ps.DIM, ls="--", lw=1)
ax.set_xticks(q)
ax.set_xlabel("qualifying position (no penalty, driver form = team form)")
ax.set_ylabel("P(finish top 10)")
ax.legend(frameon=False)
ax.set_title("Same qualifying slot, very different odds depending on the car", loc="left")
ps.save(fig, M4_IMG / "reg_logit_curves.png")

fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
ax = axes[0]
names = ["Grid-only rule", "Logistic, raw form", "Multinomial NB (Part 3)", "Logistic regression", "Logistic on NB's bins"]
vals = [compare[n]["accuracy"] for n in names]
ax.barh(names, vals, color=["#5a5a64", "#6b6b75", ps.ICE, ps.RED, ps.AMBER])
for i, n in enumerate(names):
    extra = f"   log loss {compare[n]['log_loss']:.3f}" if "log_loss" in compare[n] else ""
    ax.text(vals[i] + 0.008, i, f"{vals[i]:.1%}{extra}", va="center", fontsize=9.5)
ax.set_xlim(0, 1.15)
ax.set_xlabel("accuracy on 2023 (top 10 or not)")
ax.grid(axis="y", visible=False)
ax.set_title("Accuracy (and log loss, lower = better)", loc="left", fontsize=12)
ax = axes[1]
edges = np.linspace(0, 1, 11)
for name, p, col in [("Logistic regression", p_test, ps.RED), ("Multinomial NB", p_nb, ps.ICE)]:
    idx = np.clip(np.digitize(p, edges) - 1, 0, 9)
    xs, ys, ns = [], [], []
    for b in range(10):
        m = idx == b
        if m.sum() >= 5:
            xs.append(p[m].mean())
            ys.append(y_test.values[m].mean())
            ns.append(m.sum())
    ax.plot(xs, ys, marker="o", color=col, label=name)
ax.plot([0, 1], [0, 1], color=ps.DIM, ls="--", lw=1, label="perfectly calibrated")
ax.set_xlabel("predicted P(top 10)")
ax.set_ylabel("actual share that finished top 10")
ax.legend(frameon=False)
ax.set_title("Calibration: do the probabilities mean what they say?", loc="left", fontsize=12)
fig.tight_layout()
ps.save(fig, M4_IMG / "reg_logit_vs_nb.png")
