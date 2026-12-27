# Credit Default Risk

Predict whether a credit card client will default next month, from the
previous six months of account history.

Programming for AI, Project 2: an end-to-end scikit-learn Pipeline
combining preprocessing and a model, with cross-validated hyperparameter
search, evaluated on a held-out test set.

## Data

UCI Default of Credit Card Clients, Taiwan, April to September 2005,
target month October 2005. 30,000 clients, 25 columns in the raw file,
6,636 defaults (22.12%), no missing values.

Source: https://www.kaggle.com/datasets/uciml/default-of-credit-card-clients-dataset

The raw file is kept at `data/raw/UCI_Credit_Card.csv`. Cleaning drops
`ID`, renames the target to `default`, and maps undocumented codes to
"others": EDUCATION 0, 5, 6 become 4 (345 rows) and MARRIAGE 0 becomes
3 (54 rows).

## Method

- Stratified 80/20 split: 24,000 train, 6000 held-out test.
- One Pipeline: median imputation and standard scaling for numeric
  columns, most-frequent imputation and one-hot encoding for coded
  categorical columns, then LogisticRegression with balanced class
  weights.
- GridSearchCV over `C` in [0.01, 0.1, 1.0], 5-fold stratified
  cross-validation, scored by ROC-AUC. The test set is used once,
  after tuning.
- Main metric is ROC-AUC, not accuracy: predicting "no default" for
  everyone is already 0.7788 accurate on the test set because only
  22.12% default. That majority-class accuracy is the baseline; the
  random-guess ROC-AUC baseline is 0.5.


## Run

```
pip install -r requirements.txt
python data.py
python train.py
python evaluate.py
streamlit run app.py
```

`train.py` saves the full preprocessing and model pipeline to
`models/model.joblib` and the scores to `models/metrics.json`, so the
app applies exactly the same scaling and encoding as training.
`evaluate.py` is optional: it reloads the saved pipeline with joblib
and re-scores it on the held-out test set as a check. The trained
model is committed to this repository so the deployed Streamlit app
can load it directly; retraining with `train.py` regenerates it.

## Files

| File | Job |
|---|---|
| `config.py` | Paths, feature lists, split and search settings |
| `data.py` | Load, clean, split, and summarise the data |
| `pipeline.py` | Build the preprocessing and model pipeline |
| `train.py` | Tune, train, evaluate, and save the model |
| `evaluate.py` | Score the saved model on the held-out test set |
| `app.py` | Streamlit app for one client at a time |
| `style.css` | App design, loaded by app.py |
| `.streamlit/config.toml` | Base Streamlit theme |
| `requirements.txt` | Pinned package versions |
| `.gitignore` | Keeps caches and generated files out of git |
| `data/raw/UCI_Credit_Card.csv` | Raw dataset, 30,000 clients |
| `models/model.joblib` | Trained pipeline saved by train.py |
| `models/metrics.json` | Search and test scores saved by train.py |
| `README.md` | This file |



## Limits

The data is from Taiwan in 2005, so the model shows the method, not a
current bank's risk. Balanced class weights improve recall on the
minority default class, so the app probability is a risk score for
ranking clients, not a calibrated real-world default rate.

## App design

The Streamlit app loads style.css for its design and .streamlit/config.toml for the base theme. Python: inputs, model loading, prediction and result. No extra dependencies.
