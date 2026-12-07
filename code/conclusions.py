# plain-language figures for the conclusions tab + the numbers behind the Q&A answers
# run xgboost_model.py and gradient_boosting.py first

import glob
import json

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import plot_style as ps
from paths import CLEANED_CSV, DATA, M3_DATA, M5_DATA, M5_IMG
from prep_supervised import CLASSES

plt = ps.plt
df = pd.read_csv(CLEANED_CSV)
df = df[df["grid"] > 0]
fin = df[~df["did_not_finish"]].copy()
df["top10"] = (~df["did_not_finish"]) & (df["final_position_num"] <= 10)
df["podium"] = (~df["did_not_finish"]) & (df["final_position_num"] <= 3)
qa = {}

# Q1 grid vs finish
qa["q1_rho_all"] = spearmanr(fin["grid"], fin["final_position_num"])[0]
qa["q1_rho_season"] = {int(s): spearmanr(g["grid"], g["final_position_num"])[0] for s, g in fin.groupby("season")}
per = fin.groupby("circuit_name").apply(lambda g: spearmanr(g["grid"], g["final_position_num"])[0], include_groups=False)
qa["q1_by_circuit"] = per.sort_values().round(3).to_dict()
qa["q1_pole_win"] = float((df[df["grid"] == 1]["final_position_num"] == 1).mean())

# Q2 which teams turn a top 10 qualifying into points
q10 = df[df["quali_position"] <= 10]
qa["q2_conversion"] = q10.groupby("constructor_name")["top10"].mean().sort_values().round(3).to_dict()
qa["q2_places_gained"] = (fin["grid"] - fin["final_position_num"]).groupby(fin["constructor_name"]).mean().round(2).to_dict()

# Q3 / Q4 pit stops and timing
qa["q3_finish_by_stops"] = fin.groupby("num_pitstops")["final_position_num"].agg(["mean", "count"]).round(2).to_dict(orient="index")
fin["race_laps"] = df.groupby(["season", "round"])["laps_completed"].transform("max")[fin.index]
fin["timing"] = pd.cut(fin["first_pitstop_lap"] / fin["race_laps"], [0, 0.25, 0.4, 0.55, 1], labels=["very early", "early", "middle", "late"])
fin["gained"] = fin["grid"] - fin["final_position_num"]
qa["q4_gained_by_timing"] = fin.groupby("timing", observed=True)["gained"].mean().round(2).to_dict()

# Q5 tyres, from the fastf1 stint pulls (only some races have them)
stints = []
for f in glob.glob(str(DATA / "raw_pulls" / "fastf1" / "*.json")):
    d = json.loads(open(f).read())
    for s in d.get("stints") or []:
        stints.append({"season": d["season"], "round": d["round"], "driver_code": s["Driver"], "stint": s["Stint"], "compound": s["Compound"]})
st = pd.DataFrame(stints)
start = st[st["stint"] == 1].merge(fin, on=["season", "round", "driver_code"])
start["back"] = np.where(start["grid"] > 10, "P11+", "top 10")
qa["q5_races_with_stints"] = int(st.groupby(["season", "round"]).ngroups)
qa["q5_gained_by_start_tyre"] = start.pivot_table(index="compound", columns="back", values="gained", aggfunc="mean").round(2).to_dict()
qa["q5_gained_by_compounds"] = fin.groupby("num_compounds_used")["gained"].agg(["mean", "count"]).round(2).to_dict(orient="index")

# Q6 weather
race_w = df.groupby(["season", "round"]).agg(rain=("rainfall", "first"), track=("track_temp_mean", "first"))
w = fin.merge(race_w, left_on=["season", "round"], right_index=True)
qa["q6_rho_rain"] = {str(k): spearmanr(g["grid"], g["final_position_num"])[0] for k, g in w.groupby(w["rain"].astype(str))}
w = w[w["track"].notna()]
qa["q6_rho_hot"] = {("hot" if k else "cooler"): spearmanr(g["grid"], g["final_position_num"])[0] for k, g in w.groupby(w["track"] > w["track"].median())}
qa["q6_races_with_weather"] = int(race_w["track"].notna().sum())

# Q7 fast tracks vs tight tracks (my own grouping)
FAST = ["monza", "spa", "silverstone", "jeddah", "red_bull_ring", "baku", "vegas"]
TIGHT = ["monaco", "marina_bay", "hungaroring", "zandvoort", "imola"]
for name, c in [("fast", FAST), ("tight", TIGHT)]:
    g = fin[fin["circuit_id"].isin(c)]
    qa[f"q7_{name}"] = {"rho": spearmanr(g["grid"], g["final_position_num"])[0], "avg_places_moved": g["gained"].abs().mean(),
                        "pole_win": float((df[df["circuit_id"].isin(c) & (df["grid"] == 1)]["final_position_num"] == 1).mean())}

# Q8 constructor strength across seasons
qa["q8_team_rank"] = df.groupby(["season", "constructor_name"])["points"].sum().unstack(0).rank(ascending=False).astype(int).to_dict()

# Q9 no lap-by-lap data, so use drivers who started well behind where they qualified (penalties) as the setback
pen = fin[fin["grid"] > fin["quali_position"] + 2]
qa["q9_penalty"] = {"n": len(pen), "places_gained": pen["gained"].mean(), "finish_minus_quali": (pen["final_position_num"] - pen["quali_position"]).mean()}
(M5_DATA / "qa_results.json").write_text(json.dumps(qa, indent=1, default=float))
print(json.dumps({k: v for k, v in qa.items() if k in ("q1_rho_all", "q1_pole_win", "q6_rho_rain", "q6_rho_hot", "q7_fast", "q7_tight", "q9_penalty")}, default=float, indent=1))


# figure 1: chance of points / podium from each starting spot
rate = df[df["grid"] <= 20].groupby("grid")[["top10", "podium"]].mean()
fig, ax = plt.subplots(figsize=(11, 4.4))
ax.bar(rate.index, rate["top10"], color=ps.ICE, label="scored points (top 10)")
ax.bar(rate.index, rate["podium"], color=ps.AMBER, label="finished on the podium")
for g, v in rate["top10"].items():
    ax.text(g, v + 0.015, f"{v:.0%}", ha="center", fontsize=8.5, color=ps.DIM)
ax.set_xticks(range(1, 21), [f"P{i}" for i in range(1, 21)])
ax.set_ylim(0, 1)
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
ax.set_xlabel("starting spot")
ax.grid(axis="x", visible=False)
ax.legend(frameon=False, loc="upper right")
ax.set_title("Where a driver starts, and how often they score from there (2021-2023)", loc="left")
ps.save(fig, M5_IMG / "concl_start_spot.png")

# figure 2: how often the best pre-race-plus-strategy guess was right in 2023
xp = pd.read_csv(M5_DATA / "xgb_test_pred.csv")
gap = (xp["actual"] - xp["pred"]).abs()
parts = {"called it exactly": (gap == 0).sum(), "one step off\n(e.g. said podium, got P5)": (gap == 1).sum(),
         "badly wrong\n(said podium, got nothing)": (gap == 2).sum()}
fig, ax = plt.subplots(figsize=(11, 2.6))
left = 0
for (lab, n), col in zip(parts.items(), [ps.GREEN, ps.AMBER, ps.RED]):
    ax.barh([0], [n], left=left, color=col)
    if n > 20:
        ax.text(left + n / 2, 0, f"{lab}\n{n} of {len(xp)}", ha="center", va="center", fontsize=10, color="black")
    left += n
ax.text(left + 4, 0, f"badly wrong: {(gap == 2).sum()}", va="center", fontsize=10, color=ps.RED)
ax.set_xlim(0, len(xp) + 70)
ax.axis("off")
ax.set_title("Calling every 2023 result as Podium, Points or No points", loc="left")
ps.save(fig, M5_IMG / "concl_calls.png")

# figure 3: what the result depends on, in plain words (gradient boosting importance, grouped)
gb = json.loads((M5_DATA / "gb_results.json").read_text())["importance"]
groups = {"Where they qualified / started": ["quali_position", "grid", "grid_penalty"],
          "How the car has been scoring lately": ["team_form"] + [k for k in gb if k.startswith("constructor_")],
          "How the driver has been scoring lately": ["driver_form"],
          "Pit stops (when and how many)": ["num_pitstops", "first_stop_pct", "avg_pit_lane_s"]}
share = {k: sum(gb.get(c, 0) for c in v) for k, v in groups.items()}
fig, ax = plt.subplots(figsize=(10, 3.4))
names = list(share)[::-1]
ax.barh(names, [share[n] for n in names], color=[ps.VIOLET, ps.AMBER, ps.ICE, ps.RED])
for i, n in enumerate(names):
    ax.text(share[n] + 0.01, i, f"{share[n]:.0%}", va="center", fontsize=11)
ax.set_xlim(0, 0.75)
ax.set_xticks([])
ax.grid(False)
ax.set_title("How much each part of a race weekend says about the result", loc="left")
ps.save(fig, M5_IMG / "concl_what_matters.png")

# figure 4: the misses, why they happened
full = pd.read_csv(CLEANED_CSV)
t = pd.read_csv(M3_DATA / "test.csv").merge(full[["season", "round", "driver_code", "final_position_num", "did_not_finish"]],
                                            on=["season", "round", "driver_code"])
t["pred"] = np.array(CLASSES)[xp["pred"].values]
miss = t[t["pred"] != t["result"]]
close = miss["final_position_num"].isin([3, 4, 10, 11]) & ~miss["did_not_finish"]
kinds = {"car retired or crashed": int(miss["did_not_finish"].sum()),
         "missed by one place\n(P4 instead of P3, P11 instead of P10)": int(close.sum()),
         "a real surprise on the day": int(len(miss) - miss["did_not_finish"].sum() - close.sum())}
qa_miss = {k.split("\n")[0]: v for k, v in kinds.items()}
print("misses", len(miss), qa_miss)
fig, ax = plt.subplots(figsize=(6.4, 4.6))
ax.pie(list(kinds.values()), colors=[ps.RED, ps.AMBER, ps.ICE], startangle=90, counterclock=False,
       wedgeprops=dict(width=0.38, edgecolor=ps.BG), labels=[f"{k}  ({v})" for k, v in kinds.items()],
       textprops=dict(color=ps.TEXT, fontsize=9.5))
ax.text(0, 0, f"{len(miss)}\nwrong calls", ha="center", va="center", fontsize=13, fontweight="bold")
ax.set_title("Why the 2023 calls went wrong", loc="left")
ps.save(fig, M5_IMG / "concl_misses.png")
qa["misses"] = qa_miss
(M5_DATA / "qa_results.json").write_text(json.dumps(qa, indent=1, default=float))

# figure 5: same starting area, different car
mid = df[df["grid"].between(6, 10)].copy()
pts = df.groupby(["season", "constructor_name"])["points"].sum()
rank = pts.groupby(level=0).rank(ascending=False)
mid["tier"] = [rank[(s, c)] for s, c in zip(mid["season"], mid["constructor_name"])]
mid["tier"] = pd.cut(mid["tier"], [0, 3, 6, 10], labels=["top 3 team that year", "teams 4-6", "teams 7-10"])
tier = mid.groupby("tier", observed=True).agg(points=("top10", "mean"), n=("top10", "size"))
print(tier)
fig, ax = plt.subplots(figsize=(8.5, 3.6))
ax.barh(tier.index.astype(str)[::-1], tier["points"][::-1], color=[ps.DIM, ps.ICE, ps.AMBER])
for i, (v, n) in enumerate(zip(tier["points"][::-1], tier["n"][::-1])):
    ax.text(v + 0.01, i, f"{v:.0%}  ({n} starts)", va="center", fontsize=10)
ax.set_xlim(0, 1.1)
ax.set_xticks([])
ax.grid(False)
ax.set_title("Starting P6-P10: chance of scoring points, by how good the car is", loc="left")
ps.save(fig, M5_IMG / "concl_car_matters.png")
