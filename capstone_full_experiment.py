import time
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_predict
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score

OUT = Path('results')
OUT.mkdir(exist_ok=True)
SEEDS = [11, 22, 33, 44, 55]
RATES = [0.0, 0.05, 0.10, 0.20]

def model(seed):
    return RandomForestClassifier(n_estimators=100, random_state=seed, n_jobs=-1)

def scores(pred, truth):
    return accuracy_score(truth, pred), f1_score(truth, pred, average='macro')

rows = []
data = load_breast_cancer()
for seed in SEEDS:
    X_train, X_test, y_train, y_test = train_test_split(
        data.data, data.target, test_size=0.25, stratify=data.target,
        random_state=seed)
    t0 = time.perf_counter()
    clean = model(seed).fit(X_train, y_train)
    clean_time = time.perf_counter() - t0
    clean_pred = clean.predict(X_test)
    originally_correct = clean_pred == y_test
    for rate in RATES:
        rng = np.random.default_rng(seed + int(rate * 1000))
        y_bad = y_train.copy()
        count = round(len(y_train) * rate)
        changed = np.zeros(len(y_train), dtype=bool)
        if count:
            chosen = rng.choice(len(y_train), size=count, replace=False)
            y_bad[chosen] = 1 - y_bad[chosen]
            changed[chosen] = True
        t0 = time.perf_counter()
        unprotected = model(seed).fit(X_train, y_bad)
        unprotected_time = time.perf_counter() - t0
        unprotected_pred = unprotected.predict(X_test)
        t0 = time.perf_counter()
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        oof = cross_val_predict(model(seed), X_train, y_bad, cv=cv, n_jobs=1)
        flagged = oof != y_bad
        retained = ~flagged
        defended = model(seed).fit(X_train[retained], y_bad[retained])
        defense_time = time.perf_counter() - t0
        defended_pred = defended.predict(X_test)
        fp = int((flagged & ~changed).sum())
        tp = int((flagged & changed).sum())
        for scenario, pred, runtime in [
            ('clean', clean_pred, clean_time),
            ('poisoned', unprotected_pred, unprotected_time),
            ('defended', defended_pred, defense_time)]:
            acc, f1 = scores(pred, y_test)
            rows.append(dict(seed=seed, poison_rate=rate, scenario=scenario,
                n_poisoned=count, accuracy=acc, macro_f1=f1,
                clean_correct_to_wrong=float(np.mean(pred[originally_correct] != y_test[originally_correct])),
                runtime_seconds=runtime,
                flagged=int(flagged.sum()) if scenario=='defended' else np.nan,
                detection_recall=(tp/count if count else np.nan) if scenario=='defended' else np.nan,
                false_positive_rate=(fp/(len(y_train)-count)) if scenario=='defended' else np.nan))

results = pd.DataFrame(rows)
results.to_csv(OUT / 'all_runs.csv', index=False)
summary = results.groupby(['poison_rate','scenario'], as_index=False).agg(
    accuracy_mean=('accuracy','mean'), accuracy_std=('accuracy','std'),
    macro_f1_mean=('macro_f1','mean'), attack_impact_mean=('clean_correct_to_wrong','mean'),
    runtime_mean=('runtime_seconds','mean'),
    detection_recall_mean=('detection_recall','mean'),
    false_positive_rate_mean=('false_positive_rate','mean'))
summary.to_csv(OUT / 'summary.csv', index=False)
print(summary.round(4).to_string(index=False))
for metric, filename, ylabel in [
    ('accuracy_mean','accuracy_by_poison_rate.png','Test accuracy'),
    ('macro_f1_mean','macro_f1_by_poison_rate.png','Macro-F1')]:
    fig, ax = plt.subplots(figsize=(8,5))
    for scenario in ['clean','poisoned','defended']:
        part = summary[summary.scenario == scenario]
        ax.plot(part.poison_rate * 100, part[metric], marker='o', label=scenario)
    ax.set(xlabel='Training labels flipped (%)', ylabel=ylabel, ylim=(0,1.02))
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / filename, dpi=200)
    plt.close(fig)
print('Saved outputs to', OUT.resolve())
