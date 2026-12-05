# gradient boosting on the same 3-class label, split and 18 columns as adaboost
# run prep_supervised.py, decision_tree.py and adaboost.py first

import json

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, log_loss
from sklearn.model_selection import GroupKFold
from sklearn.tree import DecisionTreeRegressor

import plot_style as ps
from paths import M3_DATA, M4_DATA, M5_DATA, M5_IMG
from prep_supervised import CLASSES, FEATURES
from sample_format import table_rows

plt = ps.plt
M5_DATA.mkdir(parents=True, exist_ok=True)
RATES = [0.02, 0.05, 0.1, 0.3]
DEPTHS = [1, 2, 3, 4]
MAX_TREES = 500


def encode(df, teams):
    onehot = pd.get_dummies(df["constructor_name"], prefix="constructor").astype(int)
    onehot = onehot.reindex(columns=[f"constructor_{t}" for t in teams], fill_value=0)
    return pd.concat([df[FEATURES].reset_index(drop=True), onehot.reset_index(drop=True)], axis=1)


train = pd.read_csv(M3_DATA / "train.csv")
test = pd.read_csv(M3_DATA / "test.csv")
teams = sorted(train["constructor_name"].unique())
X_train = encode(train, teams)
X_test = encode(test, teams)
y_train = train["result"]
y_test = test["result"]
COLS = list(X_train.columns)
races = (train["season"].astype(str) + "-" + train["round"].astype(str)).values
folds = list(GroupKFold(n_splits=5).split(X_train, y_train, races))

pd.concat([X_train, y_train], axis=1).to_csv(M5_DATA / "gb_train.csv", index=False)
pd.concat([X_test, y_test], axis=1).to_csv(M5_DATA / "gb_test.csv", index=False)

# validation accuracy and log loss after every tree, for each learning rate x depth
acc_curves, loss_curves = {}, {}
for lr in RATES:
    for d in DEPTHS:
        acc = np.zeros((5, MAX_TREES))
        loss = np.zeros((5, MAX_TREES))
        for k, (a, b) in enumerate(folds):
            m = GradientBoostingClassifier(n_estimators=MAX_TREES, learning_rate=lr, max_depth=d, random_state=0)
            m.fit(X_train.iloc[a], y_train.iloc[a])
            yb = y_train.iloc[b]
            for i, p in enumerate(m.staged_predict_proba(X_train.iloc[b])):
                acc[k, i] = (m.classes_[p.argmax(axis=1)] == yb.values).mean()
                loss[k, i] = log_loss(yb, p, labels=m.classes_)
        acc_curves[(lr, d)] = acc.mean(axis=0)
        loss_curves[(lr, d)] = loss.mean(axis=0)
        print(lr, d, round(acc_curves[(lr, d)].max(), 4), int(acc_curves[(lr, d)].argmax()) + 1)

best_lr, best_d = max(acc_curves, key=lambda key: acc_curves[key].max())
best_n = int(np.argmax(acc_curves[(best_lr, best_d)])) + 1
print("best:", best_lr, best_d, best_n)

gb = GradientBoostingClassifier(n_estimators=best_n, learning_rate=best_lr, max_depth=best_d, random_state=0)
gb.fit(X_train, y_train)
pred = gb.predict(X_test)
order = {c: i for i, c in enumerate(CLASSES)}
gap = np.abs(y_test.map(order).values - pd.Series(pred).map(order).values)

results = {"learning_rate": best_lr, "max_depth": best_d, "n_estimators": best_n,
           "cv_acc": round(float(acc_curves[(best_lr, best_d)][best_n - 1]), 4),
           "train_acc": round(gb.score(X_train, y_train), 4),
           "test_acc": round(accuracy_score(y_test, pred), 4),
           "test_logloss": round(log_loss(y_test, gb.predict_proba(X_test), labels=gb.classes_), 4),
           "within_one": round((gap <= 1).mean(), 4),
           "cm": confusion_matrix(y_test, pred, labels=CLASSES).tolist(),
           "grid": {f"{lr}|{d}": {"cv_acc": round(float(acc_curves[(lr, d)].max()), 4),
                                  "trees": int(acc_curves[(lr, d)].argmax()) + 1,
                                  "min_loss_trees": int(loss_curves[(lr, d)].argmin()) + 1}
                    for lr, d in acc_curves}}

# same settings without the team columns
no_team = GradientBoostingClassifier(n_estimators=best_n, learning_rate=best_lr, max_depth=best_d, random_state=0)
results["no_team_test_acc"] = round(no_team.fit(X_train[FEATURES], y_train).score(X_test[FEATURES], y_test), 4)

# what happens if you keep adding trees past the best point
long = GradientBoostingClassifier(n_estimators=MAX_TREES, learning_rate=best_lr, max_depth=best_d, random_state=0)
long.fit(X_train, y_train)
results["test_acc_500"] = round(long.score(X_test, y_test), 4)
results["train_acc_500"] = round(long.score(X_train, y_train), 4)

# top 10 or not with the same settings
y2_train = (y_train != "No points").astype(int)
y2_test = (y_test != "No points").astype(int)
gb2 = GradientBoostingClassifier(n_estimators=best_n, learning_rate=best_lr, max_depth=best_d, random_state=0)
gb2.fit(X_train, y2_train)
results["two_class_acc"] = round(gb2.score(X_test, y2_test), 4)

imp = pd.Series(gb.feature_importances_, index=COLS).sort_values(ascending=False)
results["importance"] = {k: round(float(v), 4) for k, v in imp.items()}
ada = json.loads((M4_DATA / "adaboost_results.json").read_text())
results["adaboost"] = {"test_acc": ada["all"]["test_acc"], "cm": ada["all"]["cm"]}
print(json.dumps({k: v for k, v in results.items() if k not in ("grid", "cm", "importance", "adaboost")}))
(M5_DATA / "gb_results.json").write_text(json.dumps(results, indent=1))

tables_file = M5_DATA / "sample_tables.json"
tables = json.loads(tables_file.read_text()) if tables_file.exists() else {}
first = train[(train["season"] == 2022) & (train["round"] == 1)].head(8)
tables["gb_labeled"] = table_rows(first[["season", "round", "driver_code", "constructor_name"] + FEATURES + ["result"]])
rows = train.sample(6, random_state=5).index
tables["gb_train"] = table_rows(pd.concat([X_train, y_train], axis=1).loc[rows])
rows = test.sample(6, random_state=5).index
tables["gb_test"] = table_rows(pd.concat([X_test, y_test], axis=1).loc[rows])
tables_file.write_text(json.dumps(tables, indent=1))


# results figures
cols = [ps.DIM, ps.ICE, ps.GREEN, ps.RED]
trees = np.arange(1, MAX_TREES + 1)
fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
for lr, col in zip(RATES, cols):
    axes[0].plot(trees, acc_curves[(lr, best_d)], color=col, lw=1.8, label=f"learning rate {lr}")
    axes[1].plot(trees, loss_curves[(lr, best_d)], color=col, lw=1.8, label=f"learning rate {lr}")
axes[0].scatter([best_n], [results["cv_acc"]], s=90, color="white", zorder=5)
axes[0].annotate(f"best: {best_n} trees, rate {best_lr}\nCV accuracy {results['cv_acc']:.1%}", (best_n, results["cv_acc"]),
                 xytext=(best_n + 120, 0.6), fontsize=9.5, arrowprops=dict(arrowstyle="-", color=ps.DIM))
axes[0].set_ylim(0.55, 0.74)
axes[0].set_ylabel("validation accuracy")
axes[0].set_title(f"Validation accuracy as trees are added (depth {best_d})", loc="left", fontsize=12)
axes[1].set_ylabel("validation log loss (lower is better)")
axes[1].set_ylim(0.6, 1.0)
axes[1].set_title("Validation error as trees are added", loc="left", fontsize=12)
for ax in axes:
    ax.set_xlabel("number of trees")
axes[1].legend(frameon=False, loc="upper right")
fig.tight_layout()
ps.save(fig, M5_IMG / "gb_tuning.png")

heat = np.array([[acc_curves[(lr, d)].max() for d in DEPTHS] for lr in RATES])
fig, ax = plt.subplots(figsize=(6.4, 4.4))
ax.imshow(heat, cmap="magma", vmin=0.66, vmax=0.73)
for i in range(len(RATES)):
    for j in range(len(DEPTHS)):
        n = int(acc_curves[(RATES[i], DEPTHS[j])].argmax()) + 1
        ax.text(j, i, f"{heat[i, j]:.1%}\n{n} trees", ha="center", va="center", fontsize=9.5,
                color="black" if heat[i, j] > 0.705 else "white")
ax.set_xticks(range(len(DEPTHS)), [f"depth {d}" for d in DEPTHS])
ax.set_yticks(range(len(RATES)), [f"rate {r}" for r in RATES])
ax.grid(False)
ax.set_title("Best validation accuracy for each setting", loc="left", fontsize=12)
ps.save(fig, M5_IMG / "gb_heatmap.png")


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
draw_cm(axes[0], results["cm"], f"Gradient boosting  ({results['test_acc']:.1%})")
draw_cm(axes[1], ada["all"]["cm"], f"AdaBoost from Part 4  ({ada['all']['test_acc']:.1%})")
fig.tight_layout()
ps.save(fig, M5_IMG / "gb_confusion.png")

NICE = {"grid": "grid", "quali_position": "quali", "grid_penalty": "grid penalty", "team_form": "team form",
        "driver_form": "driver form", "num_pitstops": "pit stops", "first_stop_pct": "first stop %",
        "avg_pit_lane_s": "pit lane time"}
top = imp.head(10)[::-1]
fig, ax = plt.subplots(figsize=(8.5, 4.4))
ax.barh([NICE.get(c, "team: " + ps.TEAM_SHORT.get(c[12:], c[12:])) for c in top.index], top.values,
        color=[ps.RED if c in NICE else ps.VIOLET for c in top.index])
ax.set_xlabel("share of total impurity reduction")
ax.grid(axis="y", visible=False)
ax.set_title("What the gradient boosted trees split on", loc="left")
ps.save(fig, M5_IMG / "gb_importance.png")

fig, ax = plt.subplots(figsize=(9.5, 3.6))
board = {"AdaBoost, 281 stumps (Part 4)": ada["all"]["test_acc"],
         "Tree B, one depth-3 tree (Part 3)": json.loads((M3_DATA / "dt_results.json").read_text())["trees"]["B"]["test_acc"],
         f"Gradient boosting, {best_n} depth-{best_d} trees": results["test_acc"]}
ax.barh(list(board), list(board.values()), color=["#6b6b75", "#6b6b75", ps.RED])
for i, v in enumerate(board.values()):
    ax.text(v + 0.004, i, f"{v:.1%}", va="center", fontsize=10)
ax.set_xlim(0.5, 0.78)
ax.invert_yaxis()
ax.set_xlabel("accuracy on 2023 (3 classes)")
ax.grid(axis="y", visible=False)
ax.set_title("Gradient boosting vs AdaBoost, same 18 columns", loc="left")
ps.save(fig, M5_IMG / "gb_vs_ada.png")


# overview figure 1: a running sum of small trees, done by hand on finish position vs quali
reg = pd.read_csv(M4_DATA / "reg_train.csv").dropna(subset=["finish_position"])
x = reg[["quali_position"]].values
y = reg["finish_position"].values
rng = np.random.default_rng(0)
jitter = x[:, 0] + rng.uniform(-0.3, 0.3, len(x))
xs = np.linspace(1, 20, 400).reshape(-1, 1)
F = np.full(len(y), y.mean())
Fs = np.full(len(xs), y.mean())
nu = 0.5
snap = {}
for m in range(1, 51):
    r = y - F
    h = DecisionTreeRegressor(max_depth=1).fit(x, r)
    if m in (1, 2, 3):
        snap[m] = (F.copy(), Fs.copy(), r.copy(), h.predict(xs))
    F += nu * h.predict(x)
    Fs += nu * h.predict(xs)
    if m == 50:
        snap[50] = (F.copy(), Fs.copy(), None, None)

fig, axes = plt.subplots(2, 4, figsize=(17, 7.4), sharex=True)
for j, m in enumerate([1, 2, 3]):
    _, Fs_m, r, hs = snap[m]
    ax = axes[0, j]
    ax.scatter(jitter, y, s=6, color=ps.DIM, alpha=0.35, edgecolor="none")
    ax.plot(xs, Fs_m, color=ps.ICE, lw=2.4)
    ax.set_title(f"Model before tree {m}" if m > 1 else "Start: everyone gets the average", loc="left", fontsize=11.5)
    ax.set_ylim(21, 0)
    ax = axes[1, j]
    ax.scatter(jitter, r, s=6, color=ps.AMBER, alpha=0.35, edgecolor="none")
    ax.plot(xs, hs, color=ps.RED, lw=2.4)
    ax.axhline(0, color=ps.DIM, lw=0.8)
    ax.set_title(f"Tree {m} is fit to these residuals", loc="left", fontsize=11.5)
    ax.set_ylim(-14, 14)
    ax.set_xlabel("qualifying position")
ax = axes[0, 3]
ax.scatter(jitter, y, s=6, color=ps.DIM, alpha=0.35, edgecolor="none")
ax.plot(xs, snap[50][1], color=ps.ICE, lw=2.4)
ax.set_title("After 50 trees", loc="left", fontsize=11.5)
ax.set_ylim(21, 0)
axes[1, 3].axis("off")
axes[1, 3].text(0.02, 0.5, "F(x) = average\n   + 0.5 · tree 1(x)\n   + 0.5 · tree 2(x)\n   + 0.5 · tree 3(x)\n   + ...\n\n"
                "each tree is a one-split stump\nfit to what is still wrong",
                fontsize=12, va="center", color=ps.TEXT, family="monospace")
axes[0, 0].set_ylabel("finish position")
axes[1, 0].set_ylabel("residual (actual - model)")
fig.suptitle(f"Gradient boosting by hand on {len(y)} real finishes: each new tree fixes what the sum so far gets wrong",
             x=0.01, ha="left", fontsize=13, fontweight="bold")
fig.tight_layout()
ps.save(fig, M5_IMG / "gb_concept_residuals.png")

# overview figure 2: learning rate and too many trees, on one fold with deep-ish trees
a, b = folds[0]
fig, ax = plt.subplots(figsize=(10, 4.6))
for lr, col in [(0.05, ps.ICE), (0.3, ps.AMBER), (1.0, ps.RED)]:
    m = GradientBoostingClassifier(n_estimators=300, learning_rate=lr, max_depth=3, random_state=0)
    m.fit(X_train.iloc[a], y_train.iloc[a])
    tr = [log_loss(y_train.iloc[a], p, labels=m.classes_) for p in m.staged_predict_proba(X_train.iloc[a])]
    va = [log_loss(y_train.iloc[b], p, labels=m.classes_) for p in m.staged_predict_proba(X_train.iloc[b])]
    ax.plot(range(1, 301), tr, color=col, lw=1.4, ls="--")
    ax.plot(range(1, 301), va, color=col, lw=2.2, label=f"learning rate {lr}")
    i = int(np.argmin(va))
    ax.scatter([i + 1], [va[i]], color=col, s=50, zorder=5)
ax.set_ylim(0, 1.6)
ax.set_xlabel("number of trees")
ax.set_ylabel("log loss")
ax.legend(frameon=False, loc="upper right")
ax.text(200, 0.08, "dashed = training data", color=ps.DIM, fontsize=9.5)
ax.set_title("Training loss keeps falling, validation loss turns back up", loc="left")
ps.save(fig, M5_IMG / "gb_concept_overfit.png")
