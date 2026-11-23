# adaboost with decision stumps, same 3-class label and season split as the milestone 3 trees
# run prep_supervised.py and decision_tree.py first

import json

import numpy as np
import pandas as pd
from sklearn.ensemble import AdaBoostClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import GroupKFold
from sklearn.tree import DecisionTreeClassifier

import plot_style as ps
from paths import M3_DATA, M4_DATA, M4_IMG
from prep_supervised import CLASS_COLORS, CLASSES, FEATURES, PRE_RACE
from sample_format import table_rows

plt = ps.plt
M4_DATA.mkdir(parents=True, exist_ok=True)
RATES = [0.05, 0.1, 0.2, 0.5, 1.0]
MAX_ROUNDS = 400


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
TEAM_COLS = [c for c in X_train.columns if c.startswith("constructor_")]
races = (train["season"].astype(str) + "-" + train["round"].astype(str)).values

pd.concat([X_train, y_train], axis=1).to_csv(M4_DATA / "ada_train.csv", index=False)
pd.concat([X_test, y_test], axis=1).to_csv(M4_DATA / "ada_test.csv", index=False)


def tune(cols):
    curves = {}
    for lr in RATES:
        scores = np.zeros((5, MAX_ROUNDS))
        for k, (a, b) in enumerate(GroupKFold(n_splits=5).split(X_train, y_train, races)):
            m = AdaBoostClassifier(DecisionTreeClassifier(max_depth=1), n_estimators=MAX_ROUNDS, learning_rate=lr,
                                   random_state=0).fit(X_train.iloc[a][cols], y_train.iloc[a])
            staged = list(m.staged_score(X_train.iloc[b][cols], y_train.iloc[b]))
            staged += [staged[-1]] * (MAX_ROUNDS - len(staged))
            scores[k] = staged
        curves[lr] = scores.mean(axis=0)
    best_lr = max(curves, key=lambda r: curves[r].max())
    best_n = int(np.argmax(curves[best_lr])) + 1
    return curves, best_lr, best_n


results = {}
models = {}
for name, cols in [("all", FEATURES + TEAM_COLS), ("pre_race", PRE_RACE + TEAM_COLS)]:
    curves, lr, n = tune(cols)
    m = AdaBoostClassifier(DecisionTreeClassifier(max_depth=1), n_estimators=n, learning_rate=lr, random_state=0)
    m.fit(X_train[cols], y_train)
    pred = m.predict(X_test[cols])
    models[name] = (m, cols, curves)
    order = {c: i for i, c in enumerate(CLASSES)}
    gap = np.abs(y_test.map(order).values - pd.Series(pred).map(order).values)
    results[name] = {"learning_rate": lr, "n_estimators": n, "cv_acc": round(float(curves[lr][n - 1]), 4),
                     "train_acc": round(m.score(X_train[cols], y_train), 4),
                     "test_acc": round(accuracy_score(y_test, pred), 4),
                     "within_one": round((gap <= 1).mean(), 4),
                     "cm": confusion_matrix(y_test, pred, labels=CLASSES).tolist(),
                     "cv_best_by_rate": {str(r): round(float(curves[r].max()), 4) for r in RATES}}
    print(name, json.dumps({k: v for k, v in results[name].items() if k != "cm"}))

# same model without the team columns, to see if the one-hot step mattered
m_noteam = AdaBoostClassifier(DecisionTreeClassifier(max_depth=1), n_estimators=results["all"]["n_estimators"],
                              learning_rate=results["all"]["learning_rate"], random_state=0).fit(X_train[FEATURES], y_train)
results["all_no_team"] = {"test_acc": round(m_noteam.score(X_test[FEATURES], y_test), 4)}
print("without team columns:", results["all_no_team"])

dt = json.loads((M3_DATA / "dt_results.json").read_text())
results["trees"] = {k: dt["trees"][k]["test_acc"] for k in "ABC"}
results["ceiling"] = dt["ceiling"]

main, main_cols, main_curves = models["all"]
stumps = []
for i, (est, w) in enumerate(zip(main.estimators_, main.estimator_weights_)):
    f = est.tree_.feature[0]
    stumps.append({"round": i + 1, "feature": main_cols[f] if f >= 0 else "none",
                   "threshold": round(float(est.tree_.threshold[0]), 3), "alpha": round(float(w), 4)})
results["first_stumps"] = stumps[:12]
used = pd.DataFrame(stumps).groupby("feature")["alpha"].agg(["count", "sum"]).sort_values("sum", ascending=False)
results["alpha_by_feature"] = {f: {"stumps": int(r["count"]), "alpha_total": round(r["sum"], 3)} for f, r in used.iterrows()}
print(used.head(10))
(M4_DATA / "adaboost_results.json").write_text(json.dumps(results, indent=1, default=float))


tables_file = M4_DATA / "sample_tables.json"
tables = json.loads(tables_file.read_text()) if tables_file.exists() else {}
first = train[(train["season"] == 2022) & (train["round"] == 1)].head(8)
tables["ada_labeled"] = table_rows(first[["season", "round", "driver_code", "constructor_name"] + FEATURES + ["result"]])
enc = encode(first, teams)
tables["ada_encoded"] = table_rows(pd.concat([first[["driver_code", "constructor_name"]].reset_index(drop=True), enc[TEAM_COLS]], axis=1))
rows = train.sample(6, random_state=3).index
tables["ada_train"] = table_rows(pd.concat([X_train, y_train], axis=1).loc[rows])
rows = test.sample(6, random_state=3).index
tables["ada_test"] = table_rows(pd.concat([X_test, y_test], axis=1).loc[rows])
tables_file.write_text(json.dumps(tables, indent=1))


# tuning curves
fig, ax = plt.subplots(figsize=(11, 4.6))
cols = [ps.DIM, ps.ICE, ps.GREEN, ps.AMBER, ps.RED]
rounds = np.arange(1, MAX_ROUNDS + 1)
for lr, col in zip(RATES, cols):
    ax.plot(rounds, main_curves[lr], color=col, lw=1.8, label=f"learning rate {lr}")
b = results["all"]
ax.scatter([b["n_estimators"]], [b["cv_acc"]], s=90, color="white", zorder=5)
ax.annotate(f"best: {b['n_estimators']} rounds, rate {b['learning_rate']}\nCV accuracy {b['cv_acc']:.1%}",
            (b["n_estimators"], b["cv_acc"]), xytext=(b["n_estimators"] + 25, b["cv_acc"] - 0.05), fontsize=9.5,
            arrowprops=dict(arrowstyle="-", color=ps.DIM))
ax.set_xlabel("boosting rounds (number of stumps)")
ax.set_ylabel("validation accuracy (5-fold, by race)")
ax.set_ylim(0.55, 0.73)
ax.legend(frameon=False, ncol=3, loc="lower right")
ax.set_title("Validation accuracy as stumps are added", loc="left")
ps.save(fig, M4_IMG / "ada_tuning.png")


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
draw_cm(axes[0], results["all"]["cm"], f"AdaBoost  ({results['all']['test_acc']:.1%})")
draw_cm(axes[1], dt["trees"]["B"]["cm"], f"Tree B from Part 3  ({dt['trees']['B']['test_acc']:.1%})")
fig.tight_layout()
ps.save(fig, M4_IMG / "ada_confusion.png")


NICE = {"grid": "grid", "quali_position": "quali", "grid_penalty": "grid penalty", "team_form": "team form",
        "driver_form": "driver form", "num_pitstops": "pit stops", "first_stop_pct": "first stop %",
        "avg_pit_lane_s": "pit lane s"}
feat_cols = {"quali_position": ps.RED, "team_form": ps.ICE, "first_stop_pct": ps.AMBER, "grid": ps.GREEN,
             "driver_form": ps.VIOLET}
fig, ax = plt.subplots(figsize=(12, 4.2))
show = stumps[:30]
for s in show:
    ax.bar(s["round"], s["alpha"], color=feat_cols.get(s["feature"], "#6b6b75"))
handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in feat_cols.values()] + [plt.Rectangle((0, 0), 1, 1, color="#6b6b75")]
ax.legend(handles, [NICE[f] for f in feat_cols] + ["other"], frameon=False, ncol=6, loc="upper right", fontsize=9)
ax.set_xlabel("round")
ax.set_ylabel("stump weight α")
ax.set_xticks(range(1, 31))
ax.grid(axis="x", visible=False)
ax.set_title("The first 30 stumps: which feature each one split on, and how much say it got", loc="left")
ps.save(fig, M4_IMG / "ada_stumps.png")

fig, ax = plt.subplots(figsize=(9.5, 4.4))
board = {"Tree A (pre-race, Part 3)": dt["trees"]["A"]["test_acc"],
         "AdaBoost (pre-race + team)": results["pre_race"]["test_acc"],
         "Tree B (all 8, Part 3)": dt["trees"]["B"]["test_acc"],
         "AdaBoost (all 8 + team)": results["all"]["test_acc"],
         "Random forest (ceiling check)": dt["ceiling"]["Random forest, all 8"]}
colors = ["#6b6b75", ps.RED, "#6b6b75", ps.RED, ps.VIOLET]
ax.barh(list(board), list(board.values()), color=colors)
for i, v in enumerate(board.values()):
    ax.text(v + 0.005, i, f"{v:.1%}", va="center", fontsize=10)
ax.set_xlim(0.5, 0.78)
ax.invert_yaxis()
ax.set_xlabel("accuracy on 2023 (3 classes)")
ax.grid(axis="y", visible=False)
ax.set_title("AdaBoost vs the Part 3 trees, same features", loc="left")
ps.save(fig, M4_IMG / "ada_vs_tree.png")


# overview figures
fig, ax = plt.subplots(figsize=(13, 5.4))
ax.set_xlim(0, 13)
ax.set_ylim(0, 6)
ax.axis("off")


def box(x, y, w, h, text, col, tc="black"):
    ax.add_patch(plt.Rectangle((x, y), w, h, facecolor=col, edgecolor="none"))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=9.5, color=tc)


def arrow(x1, y1, x2, y2):
    ax.annotate("", (x2, y2), (x1, y1), arrowprops=dict(arrowstyle="->", color=ps.DIM, lw=1.3))


ax.text(0, 5.75, "Bagging (random forest): trees built in parallel, then averaged", fontsize=12, fontweight="bold", color=ps.TEXT)
box(0.2, 3.7, 1.6, 1, "training\ndata", "#3a3a44", ps.TEXT)
for i, y in enumerate([4.75, 3.95, 3.15]):
    box(3, y - 0.3, 2.1, 0.62, f"random sample {i + 1}", ps.ICE)
    arrow(1.8, 4.2, 3, y)
    box(6.2, y - 0.3, 1.9, 0.62, f"full tree {i + 1}", ps.ICE)
    arrow(5.1, y, 6.2, y)
    arrow(8.1, y, 9.5, 4.0)
box(9.5, 3.7, 3.2, 0.9, "equal vote\n(average)", "#3a3a44", ps.TEXT)

ax.text(0, 2.55, "Boosting (AdaBoost): stumps built one after another, each fixing the last one's mistakes", fontsize=12,
        fontweight="bold", color=ps.TEXT)
box(0.2, 0.9, 1.6, 1, "data,\nequal weights", "#3a3a44", ps.TEXT)
xs = [2.4, 5.0, 7.6]
for i, x in enumerate(xs):
    box(x, 1.05, 1.7, 0.7, f"stump {i + 1}  (α{i + 1})", ps.RED, "white")
    arrow(x - 0.6 if i else 1.8, 1.4, x, 1.4)
    if i < 2:
        ax.text(x + 2.15, 1.95, "reweight:\nmisses count\nmore", ha="center", fontsize=8, color=ps.AMBER)
box(10.0, 0.95, 2.7, 0.9, "weighted vote\nα1·h1 + α2·h2 + α3·h3", "#3a3a44", ps.TEXT)
arrow(9.3, 1.4, 10.0, 1.4)
ps.save(fig, M4_IMG / "ada_concept_bagging_vs_boosting.png")

# a tiny hand-rolled adaboost on 42 drivers so the reweighting is visible
small = pd.concat([d.sample(14, random_state=1) for _, d in train.groupby("result")])
Xs = small[["grid", "team_form"]].values
ys = np.where(small["result"] == "No points", -1, 1)
w = np.ones(len(ys)) / len(ys)
fig, axes = plt.subplots(1, 4, figsize=(17, 4.6), sharey=True)
alphas, learners = [], []
for r in range(3):
    ax = axes[r]
    st = DecisionTreeClassifier(max_depth=1).fit(Xs, ys, sample_weight=w)
    h = st.predict(Xs)
    err = w[h != ys].sum()
    alpha = 0.5 * np.log((1 - err) / err)
    alphas.append(alpha)
    learners.append(st)
    for lab, col in [(1, ps.ICE), (-1, "#9a9aa3")]:
        m = ys == lab
        ax.scatter(Xs[m, 0], Xs[m, 1], s=w[m] * 2200, color=col, edgecolor="none", alpha=0.85)
    miss = h != ys
    ax.scatter(Xs[miss, 0], Xs[miss, 1], s=w[miss] * 2200, facecolor="none", edgecolor=ps.RED, linewidth=1.6)
    f, t = st.tree_.feature[0], st.tree_.threshold[0]
    if f == 0:
        ax.axvline(t, color=ps.AMBER, lw=2)
    else:
        ax.axhline(t, color=ps.AMBER, lw=2)
    ax.set_title(f"Round {r + 1}: error {err:.2f}, α = {alpha:.2f}", loc="left", fontsize=11.5)
    ax.set_xlabel("grid")
    ax.grid(False)
    w = w * np.exp(-alpha * ys * h)
    w = w / w.sum()
axes[0].set_ylabel("team form")
ax = axes[3]
gx, gy = np.meshgrid(np.linspace(0, 22, 200), np.linspace(-0.5, 21, 200))
grid_pts = np.c_[gx.ravel(), gy.ravel()]
vote = sum(a * l.predict(grid_pts) for a, l in zip(alphas, learners)).reshape(gx.shape)
ax.contourf(gx, gy, vote, levels=[-10, 0, 10], colors=["#9a9aa3", ps.ICE], alpha=0.25)
for lab, col in [(1, ps.ICE), (-1, "#9a9aa3")]:
    m = ys == lab
    ax.scatter(Xs[m, 0], Xs[m, 1], s=30, color=col, edgecolor="none")
final = np.sign(sum(a * l.predict(Xs) for a, l in zip(alphas, learners)))
ax.set_title(f"Weighted vote of all 3: {(final == ys).mean():.0%} right", loc="left", fontsize=11.5)
ax.set_xlabel("grid")
ax.grid(False)
handles = [plt.Line2D([], [], marker="o", ls="", color=ps.ICE, label="top 10"),
           plt.Line2D([], [], marker="o", ls="", color="#9a9aa3", label="no points"),
           plt.Line2D([], [], marker="o", ls="", markerfacecolor="none", markeredgecolor=ps.RED, label="missed this round")]
fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.06))
fig.suptitle(f"AdaBoost on {len(ys)} real driver-races: dot size = weight going into the round", x=0.01, ha="left",
             fontsize=13, fontweight="bold")
fig.tight_layout()
ps.save(fig, M4_IMG / "ada_concept_rounds.png")

e = np.linspace(0.01, 0.8, 300)
fig, ax = plt.subplots(figsize=(8, 4.2))
ax.plot(e, 0.5 * np.log((1 - e) / e), color=ps.ICE, lw=2.4, label="2 classes: ½ ln((1-e)/e)")
ax.plot(e, np.log((1 - e) / e) + np.log(2), color=ps.RED, lw=2.4, label="3 classes (SAMME): ln((1-e)/e) + ln 2")
ax.axhline(0, color=ps.DIM, lw=1)
ax.axvline(0.5, color=ps.ICE, ls=":", lw=1)
ax.axvline(2 / 3, color=ps.RED, ls=":", lw=1)
ax.text(0.505, 2.2, "coin flip\n(2 classes)", color=ps.ICE, fontsize=9)
ax.text(0.672, 2.2, "random guess\n(3 classes)", color=ps.RED, fontsize=9)
ax.set_xlabel("weighted error of the stump, e")
ax.set_ylabel("stump weight α")
ax.set_ylim(-1.5, 3)
ax.legend(frameon=False, loc="upper right", bbox_to_anchor=(1, 0.8))
ax.set_title("Better stumps get a bigger say", loc="left")
ps.save(fig, M4_IMG / "ada_concept_alpha.png")
