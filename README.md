# F1 Race Performance & Strategy

Course project for Data Science Lifecycle at CU Boulder. The question: how much do grid position, pit strategy, tyres, team, and weather each matter to where an F1 driver finishes?

Live site: https://nividpathak.github.io/f1-performance-lifecycle/

All tabs are done: Introduction with Q&A, Data Prep & EDA (Milestone 1), Clustering and PCA (Milestone 2), Naive Bayes and Decision Trees (Milestone 3), Regression and AdaBoost (Milestone 4), and GradientBoosting, XGBoost and Conclusions (Milestone 5).

## Data

- [Jolpica-F1 API](https://github.com/jolpica/jolpica-f1): results, qualifying, and pit stops for every race from 2021 to 2023 (66 races).
- [FastF1](https://docs.fastf1.dev/): tyre compounds and weather for 38 of those races (the public timing feed hit its rate limit before the rest), plus the Bahrain track outline used on the Introduction tab.

## Layout

```
index.html                  the site
assets/style.css            styles
assets/script.js            tab switching, cleaning log loader
assets/motion.js            background speed lines + hero car (anime.js)
assets/track.js             animated Bahrain track map (anime.js + SVG)
assets/charts.js            the 12 EDA charts (Chart.js)
assets/calendar.js          2026 calendar table
assets/vendor_*.min.js      anime.js 3.2.2 and Chart.js, vendored
assets/samples.js           raw / cleaned sample tables
assets/img/                 photo
data/raw_pulls/             raw API responses
data/combined_raw_snapshot.csv
data/f1_driver_race_cleaned.csv
data/cleaning_log.txt
data/chart_data.json        aggregates behind the charts
data/track_bahrain.json     track outline + corner numbers
data/sample_tables.json     rows shown in the before/after tables
data/milestone2/            clustering + PCA inputs, assignments, scores, results JSON
assets/img/m2/              clustering + PCA figures
data/milestone3/            labeled data, 2021-22 train / 2023 test split, NB + tree results
assets/img/m3/              naive bayes + decision tree figures
data/milestone4/            regression + adaboost inputs, encoded sets, results
assets/img/m4/              regression + adaboost figures
data/milestone5/            gradient boosting + xgboost sets, results, model comparison, Q&A numbers
assets/img/m5/              gradient boosting, xgboost and conclusions figures
code/                       fetch, clean, chart-prep, clustering, PCA, NB, tree, regression and boosting scripts
```

## Rebuilding the data

Scripts find their files through `code/paths.py`, so run them from anywhere. You need Python 3 with `pandas`, `numpy`, and `matplotlib`, plus `fastf1` for the FastF1 scripts and `scikit-learn` and `scipy` for Milestones 2 to 5, and `xgboost` for Milestone 5.

```bash
python code/fetch_jolpica.py            # results + qualifying -> data/raw_pulls/
python code/fetch_pitstops.py           # pit stops -> data/raw_pulls/ (needs schedule_*.json)
python code/fetch_fastf1.py             # tyres + weather -> data/raw_pulls/fastf1/ (resumable)
python code/build_dataset.py            # merge + clean -> data/*.csv, data/cleaning_log.txt
python code/make_chart_data.py          # data/chart_data.json
python code/make_sample_tables.py       # data/sample_tables.json
python code/make_track_data.py          # data/track_bahrain.json
python code/clustering.py               # k-means + hierarchical (cosine) on driver-seasons
python code/pca.py                      # PCA on driver-races with weather data
python code/prep_supervised.py          # label + form features + season split
python code/naive_bayes.py              # multinomial + bernoulli NB
python code/decision_tree.py            # three trees + pruning + overfitting check
python code/extra_features.py           # do 6 more pre-race features help?
python code/regression.py               # linear (finish position) + logistic (top 10)
python code/adaboost.py                 # adaboost with stumps, tuned by grouped CV
python code/gradient_boosting.py        # gradient boosting, rate x depth x trees tuned by grouped CV
python code/xgboost_model.py            # xgboost with early stopping on the last 8 races of 2022
python code/compare_models.py           # every supervised model on the 2023 test set
python code/conclusions.py              # plain-language figures + numbers for the Q&A
```

The raw pulls are already committed, so you only need `build_dataset.py` onward to regenerate what the site uses.

## Hosting

GitHub Pages serves the root of `master`. Pushing to `master` redeploys the site within a minute or two.

## Credits

Introduction photos from Wikimedia Commons: starting grid at Spa by Mark McArdle (CC BY-SA 2.0), Honda pit stop in Malaysia by Mohd Nor Azmil Abdul Rahman (CC BY 2.0).

Font: Titillium Web (Google Fonts). Animation: [anime.js](https://animejs.com/) (MIT). Charts: [Chart.js](https://www.chartjs.org/) (MIT).
