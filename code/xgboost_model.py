# xgboost on the same 3-class label and season split, with early stopping on a validation set
# (not called xgboost.py because that would shadow the package)
# run prep_supervised.py and gradient_boosting.py first

import json

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, log_loss
from sklearn.model_selection import GroupKFold
from xgboost import XGBClassifier

import plot_style as ps
from paths import M3_DATA, M5_DATA, M5_IMG
from prep_supervised import CLASSES, FEATURES
from sample_format import table_rows

plt = ps.plt
LABEL = {c: i for i, c in enumerate(CLASSES)}
DEPTHS = [2, 3, 4, 6]
RATES = [0.03, 0.1, 0.3]
LAMBDAS = [0, 1, 5, 20, 50]
GAMMAS = [0, 0.5, 1, 2, 5]


def encode(df, teams):
    onehot = pd.get_dummies(df["constructor_name"], prefix="constructor").astype(int)
    onehot = onehot.reindex(columns=[f"constructor_{t}" for t in teams], fill_value=0)
    return pd.concat([df[FEATURES].reset_index(drop=True), onehot.reset_index(drop=True)], axis=1)


def model(**kw):
    params = dict(n_estimators=1000, learning_rate=0.1, max_depth=3, objective="multi:softprob",
                  eval_metric="mlogloss", early_stopping_rounds=30, random_state=0, n_jobs=4)
    params.update(kw)
    return XGBClassifier(**params)


train = pd.read_csv(M3_DATA / "train.csv")
test = pd.read_csv(M3_DATA / "test.csv")
teams = sorted(train["constructor_name"].unique())
X_train = encode(train, teams)
X_test = encode(test, teams)
y_train = train["result"].map(LABEL)
y_test = test["result"].map(LABEL)
COLS = list(X_train.columns)
races = (train["season"].astype(str) + "-" + train["round"].astype(str)).values
folds = list(GroupKFold(n_splits=5).split(X_train, y_train, races))

pd.concat([X_train, y_train.rename("label")], axis=1).to_csv(M5_DATA / "xgb_train.csv", index=False)
pd.concat([X_test, y_test.rename("label")], axis=1).to_csv(M5_DATA / "xgb_test.csv", index=False)


def cv_score(**kw):
    # each held-out fold is also the early stopping set for that fold
    accs, trees = [], []
    for a, b in folds:
        m = model(**kw).fit(X_train.iloc[a], y_train.iloc[a], eval_set=[(X_train.iloc[b], y_train.iloc[b])], verbose=False)
        accs.append(accuracy_score(y_train.iloc[b], m.predict(X_train.iloc[b])))
        trees.append(m.best_iteration + 1)
    return float(np.mean(accs)), int(np.median(trees))


grid = {}
for d in DEPTHS:
    for lr in RATES:
        grid[(d, lr)] = cv_score(max_depth=d, learning_rate=lr)
        print("depth", d, "rate", lr, grid[(d, lr)])
best_d, best_lr = max(grid, key=lambda k: grid[k][0])

reg_lambda = {lam: cv_score(max_depth=best_d, learning_rate=best_lr, reg_lambda=lam) for lam in LAMBDAS}
best_lam = max(reg_lambda, key=lambda k: reg_lambda[k][0])
reg_gamma = {g: cv_score(max_depth=best_d, learning_rate=best_lr, reg_lambda=best_lam, gamma=g) for g in GAMMAS}
best_gamma = max(reg_gamma, key=lambda k: reg_gamma[k][0])
print("lambda", reg_lambda, "gamma", reg_gamma)
best = dict(max_depth=best_d, learning_rate=best_lr, reg_lambda=best_lam, gamma=best_gamma)
print("best", best)

# final model: the last 8 races of 2022 are the early stopping set, the rest of 2021-22 trains it
val_mask = ((train["season"] == 2022) & (train["round"] >= 15)).values
xgb = model(**best)
xgb.fit(X_train[~val_mask], y_train[~val_mask], eval_set=[(X_train[~val_mask], y_train[~val_mask]), (X_train[val_mask], y_train[val_mask])],
        verbose=False)
n_trees = xgb.best_iteration + 1
history = xgb.evals_result()
pred = xgb.predict(X_test)
order_gap = np.abs(y_test.values - pred)
pd.DataFrame({"actual": y_test, "pred": pred}).to_csv(M5_DATA / "xgb_test_pred.csv", index=False)

# refit on all of 2021-22 with the number of rounds early stopping picked
params = {k: v for k, v in best.items()}
refit = XGBClassifier(n_estimators=n_trees, objective="multi:softprob", random_state=0, n_jobs=4, **params).fit(X_train, y_train)

results = {"params": best, "n_trees": n_trees, "val_rows": int(val_mask.sum()),
           "cv_acc": round(reg_gamma[best_gamma][0], 4),
           "train_acc": round(accuracy_score(y_train, xgb.predict(X_train)), 4),
           "val_acc": round(accuracy_score(y_train[val_mask], xgb.predict(X_train[val_mask])), 4),
           "test_acc": round(accuracy_score(y_test, pred), 4),
           "test_logloss": round(log_loss(y_test, xgb.predict_proba(X_test)), 4),
           "within_one": round(float((order_gap <= 1).mean()), 4),
           "cm": confusion_matrix(y_test, pred, labels=[0, 1, 2]).tolist(),
           "refit_test_acc": round(refit.score(X_test, y_test), 4),
           "grid": {f"{d}|{lr}": {"cv_acc": round(v[0], 4), "trees": v[1]} for (d, lr), v in grid.items()},
           "lambda": {str(k): round(v[0], 4) for k, v in reg_lambda.items()},
           "gamma": {str(k): round(v[0], 4) for k, v in reg_gamma.items()}}

# no regularization and no early stopping, same depth and rate, 1000 trees
plain = XGBClassifier(n_estimators=1000, max_depth=best_d, learning_rate=best_lr, reg_lambda=0, gamma=0,
                      objective="multi:softprob", random_state=0, n_jobs=4).fit(X_train, y_train)
results["no_reg_1000_test_acc"] = round(plain.score(X_test, y_test), 4)
results["no_reg_1000_train_acc"] = round(plain.score(X_train, y_train), 4)

y2_train = (y_train != LABEL["No points"]).astype(int)
y2_test = (y_test != LABEL["No points"]).astype(int)
xgb2 = XGBClassifier(n_estimators=1000, objective="binary:logistic", eval_metric="logloss", early_stopping_rounds=30,
                     random_state=0, n_jobs=4, **best)
xgb2.fit(X_train[~val_mask], y2_train[~val_mask], eval_set=[(X_train[val_mask], y2_train[val_mask])], verbose=False)
results["two_class_acc"] = round(xgb2.score(X_test, y2_test), 4)

gain = pd.Series(xgb.get_booster().get_score(importance_type="gain")).reindex(COLS).fillna(0)
gain = gain / gain.sum()
results["importance_gain"] = {k: round(float(v), 4) for k, v in gain.sort_values(ascending=False).items()}
gb = json.loads((M5_DATA / "gb_results.json").read_text())
print(json.dumps({k: v for k, v in results.items() if k not in ("grid", "cm", "importance_gain")}))
(M5_DATA / "xgb_results.json").write_text(json.dumps(results, indent=1))

tables_file = M5_DATA / "sample_tables.json"
tables = json.loads(tables_file.read_text()) if tables_file.exists() else {}
first = train[(train["season"] == 2022) & (train["round"] == 1)].head(8)
tables["xgb_labeled"] = table_rows(first[["season", "round", "driver_code", "constructor_name"] + FEATURES + ["result"]])
enc = encode(first, teams)
step = pd.concat([first[["driver_code", "constructor_name", "result"]].reset_index(drop=True),
                  first["result"].map(LABEL).rename("label").reset_index(drop=True), enc[[c for c in COLS if c.startswith("constructor_")]]], axis=1)
tables["xgb_encoded"] = table_rows(step)
rows = train.sample(6, random_state=7).index
tables["xgb_train"] = table_rows(pd.concat([X_train, y_train.rename("label")], axis=1).loc[rows])
rows = test.sample(6, random_state=7).index
tables["xgb_test"] = table_rows(pd.concat([X_test, y_test.rename("label")], axis=1).loc[rows])
tables_file.write_text(json.dumps(tables, indent=1))


# overview figure 1: the regularized objective on real data (top 10 or not, first tree, first split on quali)
q = train["quali_position"].values
yb = (train["result"] != "No points").astype(int).values
p0 = yb.mean()
g = p0 - yb
h = np.full(len(yb), p0 * (1 - p0))
fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
ax = axes[0]
lams = np.linspace(0, 50, 200)
scored = np.where(yb == 1)[0]
for n_leaf, col in [(4, ps.RED), (40, ps.AMBER), (400, ps.ICE)]:
    idx = scored[:n_leaf]
    G, H = g[idx].sum(), h[idx].sum()
    ax.plot(lams, -G / (H + lams), color=col, lw=2.4, label=f"leaf of {n_leaf} drivers who all scored")
ax.set_xlabel("λ (L2 penalty on leaf weights)")
ax.set_ylabel("leaf weight  w = -G / (H + λ)")
ax.legend(frameon=False)
ax.set_title("λ shrinks small leaves the most", loc="left", fontsize=12)
ax = axes[1]
cuts = np.arange(1.5, 20, 1)
G, H = g.sum(), h.sum()
gains = []
for c in cuts:
    left = q <= c
    GL, HL = g[left].sum(), h[left].sum()
    GR, HR = G - GL, H - HL
    gains.append(0.5 * (GL ** 2 / (HL + 1) + GR ** 2 / (HR + 1) - G ** 2 / (H + 1)))
gains = np.array(gains)
gamma_demo = 40
ax.bar(cuts, gains, width=0.7, color=[ps.GREEN if v > gamma_demo else "#6b6b75" for v in gains])
ax.axhline(gamma_demo, color=ps.RED, lw=2, ls="--")
ax.text(0.8, gamma_demo + 3, f"γ = {gamma_demo}", color=ps.RED)
ax.set_xlabel("split: quali ≤ cut")
ax.set_ylabel("gain before subtracting γ")
ax.set_title("A split is only kept if its gain beats γ", loc="left", fontsize=12)
ax.grid(axis="x", visible=False)
fig.suptitle("XGBoost objective = loss + γ·(number of leaves) + ½λ·(sum of squared leaf weights)", x=0.01, ha="left",
             fontsize=13, fontweight="bold")
fig.tight_layout()
ps.save(fig, M5_IMG / "xgb_concept_objective.png")

# overview figure 2: early stopping on the validation races
tr = history["validation_0"]["mlogloss"]
va = history["validation_1"]["mlogloss"]
fig, ax = plt.subplots(figsize=(10, 4.4))
ax.plot(range(1, len(tr) + 1), tr, color=ps.ICE, lw=1.6, ls="--", label="training races")
ax.plot(range(1, len(va) + 1), va, color=ps.RED, lw=2.4, label="validation races (2022 R15-22)")
ax.axvline(n_trees, color=ps.GREEN, lw=1.5)
ax.axvspan(n_trees, len(va), color=ps.GREEN, alpha=0.08)
ax.text(n_trees + 1, max(va) - 0.02, f"best round: {n_trees}\nwaits 30 more rounds\nfor an improvement, then stops",
        color=ps.GREEN, fontsize=9.5, va="top")
ax.set_xlabel("boosting round")
ax.set_ylabel("log loss")
ax.legend(frameon=False, loc="lower left")
ax.set_title("Early stopping: stop adding trees once validation loss stops improving", loc="left")
ps.save(fig, M5_IMG / "xgb_concept_early_stopping.png")


# results figures
fig, axes = plt.subplots(1, 3, figsize=(16, 4.6), gridspec_kw={"width_ratios": [1, 1, 1]})
ax = axes[0]
heat = np.array([[grid[(d, lr)][0] for lr in RATES] for d in DEPTHS])
ax.imshow(heat, cmap="magma", vmin=0.66, vmax=0.73)
for i, d in enumerate(DEPTHS):
    for j, lr in enumerate(RATES):
        ax.text(j, i, f"{heat[i, j]:.1%}\n{grid[(d, lr)][1]} trees", ha="center", va="center", fontsize=9.5,
                color="black" if heat[i, j] > 0.705 else "white")
ax.set_xticks(range(len(RATES)), [f"rate {r}" for r in RATES])
ax.set_yticks(range(len(DEPTHS)), [f"depth {d}" for d in DEPTHS])
ax.grid(False)
ax.set_title("1. depth x learning rate", loc="left", fontsize=12)
for ax, vals, keys, col, name in [(axes[1], reg_lambda, LAMBDAS, ps.ICE, "2. λ, L2 penalty on leaf weights"),
                                  (axes[2], reg_gamma, GAMMAS, ps.AMBER, "3. γ, cost per extra leaf")]:
    ax.plot(range(len(keys)), [vals[k][0] for k in keys], color=col, marker="o", lw=2)
    ax.set_xticks(range(len(keys)), [str(k) for k in keys])
    ax.set_ylim(0.70, 0.735)
    ax.set_title(name, loc="left", fontsize=12)
axes[1].set_ylabel("validation accuracy")
axes[1].set_xlabel(f"λ  (depth {best_d}, rate {best_lr})")
axes[2].set_xlabel(f"γ  (λ = {best_lam})")
fig.tight_layout()
ps.save(fig, M5_IMG / "xgb_tuning.png")


def draw_cm(ax, cm, title):
    cm = np.array(cm)
    rec = cm / cm.sum(axis=1, keepdims=True)
    ax.imshow(rec, cmap="magma", vmin=0, vmax=1)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{cm[i, j]}\n{rec[i, j]:.0%}", ha="center", va="center", fontsize=10,
                    color="black" if rec[i, j] > 0.55 else "white")
    ax.set_xticks(range(3), CLASSES)
    ax.set_yticks(range(3), CLASSES)
    ax.set_xlabel("predicted")
    ax.set_ylabel("actual")
    ax.set_title(title, loc="left", fontsize=12)
    ax.grid(False)


fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
draw_cm(axes[0], results["cm"], f"XGBoost  ({results['test_acc']:.1%})")
draw_cm(axes[1], gb["cm"], f"Gradient boosting  ({gb['test_acc']:.1%})")
fig.tight_layout()
ps.save(fig, M5_IMG / "xgb_confusion.png")

NICE = {"grid": "grid", "quali_position": "quali", "grid_penalty": "grid penalty", "team_form": "team form",
        "driver_form": "driver form", "num_pitstops": "pit stops", "first_stop_pct": "first stop %",
        "avg_pit_lane_s": "pit lane time"}
top = gain.sort_values(ascending=False).head(12)[::-1]
fig, ax = plt.subplots(figsize=(8.5, 4.8))
ax.barh([NICE.get(c, "team: " + ps.TEAM_SHORT.get(c[12:], c[12:])) for c in top.index], top.values,
        color=[ps.RED if c in NICE else ps.VIOLET for c in top.index])
for i, v in enumerate(top.values):
    ax.text(v + 0.003, i, f"{v:.0%}", va="center", fontsize=9)
ax.set_xlabel("share of total gain")
ax.grid(axis="y", visible=False)
ax.set_title("XGBoost feature importance (gain)", loc="left")
ps.save(fig, M5_IMG / "xgb_importance.png")
