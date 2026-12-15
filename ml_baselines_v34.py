#!/usr/bin/env python3
"""
EV-IDS-Agent V34 -- classifier baselines on the same split.

Answers the reviewer question "why are the classifiers so small?" with data.
It changes nothing in the pipeline: the agent keeps using the deployed
classifiers. This script trains, on exactly the same training partition and
features, the same seven algorithms with scikit-learn DEFAULT settings, and
reports both configurations side by side:

  deployed      the pickled models the agent used (tiny settings, V23)
  default       the same seven algorithms with scikit-learn defaults
  default+ratio the defaults plus the delivery ratio as a fifth feature
                (shows how much of the gap is the missing ratio feature
                rather than the small settings)
  ratio rule    delivered / requested > 1.3  -> Attack
  majority      the deployed ensemble's majority vote (what the LLM sees)

Each is scored on the whole test partition and, if a results JSON is given,
on the evaluated sample, next to the three LLM agents.

    python ml_baselines_v34.py --results triple_llm_v6_v33_A_..._040134.json

Outputs in ml_baselines/: ml_baselines.csv, ml_baselines.json,
ml_baselines.tex (LaTeX table), ml_baselines.txt.
"""
import argparse
import json
import os
import pickle
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score,
                             matthews_corrcoef, confusion_matrix)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

VERSION = "V34 ML baselines 2026-12-15"
DEFAULT_DATA = (r"D:\OneDrive - Hamad bin Khalifa University\project 2"
                r"\ev_mil_framework_corrected\dataset"
                r"\Processed_ACNdata_CMA6_1_fu_4_test.csv")
DEFAULT_WS = "./ev_ids_workspace_v6"
FEATURE_NAMES = ['connectionTime', 'disconnectTime', 'RequestedDemand', 'kWhDelivered']
RATIO_THRESHOLD = 1.3

# File names exactly as auto_train_models_v6 writes them.
DEPLOYED = {
    'Random Forest': 'ev_rf_model.pkl', 'Logistic Regression': 'ev_lr_model.pkl',
    'K-Nearest Neighbors': 'ev_knn_model.pkl', 'Decision Tree': 'ev_dt_model.pkl',
    'MLP': 'ev_mlp_model.pkl', 'Support Vector Classifier': 'ev_svc_model.pkl',
    'Gradient Boosting': 'ev_gb_model.pkl',
}
SHORT = {'Random Forest': 'RF', 'Logistic Regression': 'LR', 'K-Nearest Neighbors': 'KNN',
         'Decision Tree': 'DT', 'MLP': 'MLP', 'Support Vector Classifier': 'SVC',
         'Gradient Boosting': 'GB'}
DEPLOYED_SETTINGS = {
    'RF': 'n_estimators=10, max_depth=1, min_samples_split=10, balanced',
    'LR': 'max_iter=1, C=0.09, balanced',
    'KNN': 'n_neighbors=100, weights=distance',
    'DT': 'max_depth=1, balanced',
    'MLP': 'hidden=(4, 8), max_iter=1, alpha=0.9',
    'SVC': 'C=0.005, balanced',
    'GB': 'n_estimators=5, max_depth=1, learning_rate=0.009',
}


def default_models(rs):
    """scikit-learn defaults; only random_state is fixed, for reproducibility."""
    return {
        'Random Forest': RandomForestClassifier(random_state=rs),
        'Logistic Regression': LogisticRegression(random_state=rs),
        'K-Nearest Neighbors': KNeighborsClassifier(),
        'Decision Tree': DecisionTreeClassifier(random_state=rs),
        'MLP': MLPClassifier(random_state=rs),
        'Support Vector Classifier': SVC(random_state=rs),
        'Gradient Boosting': GradientBoostingClassifier(random_state=rs),
    }


# Copied verbatim from the agent so the preprocessing is identical.
def parse_datetime_to_timestamp(dt_str):
    try:
        dt = pd.to_datetime(dt_str, utc=True)
        return float(dt.timestamp())
    except Exception:
        return 0.0


def get_column_mapping(df):
    mapping = {}
    column_variations = {
        'connectionTime':  ['connectionTime', 'connection_time', 'ConnectionTime'],
        'disconnectTime':  ['disconnectTime', 'disconnect_time', 'DisconnectTime', 'doneChargingTime'],
        'RequestedDemand': ['RequestedDemand', 'RequstedDemand', 'requested_demand'],
        'kWhDelivered':    ['kWhDelivered', 'kwh_delivered', 'KwhDelivered'],
        'label':           ['label', 'Label', 'class', 'Class', 'catt']
    }
    for standard_name, variations in column_variations.items():
        found = None
        for variant in variations:
            if variant in df.columns:
                found = variant
                break
        mapping[standard_name] = found if found else standard_name
    return mapping


def features(df, cm, idx):
    X = df.loc[idx, [cm[c] for c in FEATURE_NAMES]].copy()
    X.columns = FEATURE_NAMES
    for col in ('connectionTime', 'disconnectTime'):
        X[col] = X[col].apply(parse_datetime_to_timestamp)
    return X.fillna(0)


def ratio_of(df, cm, idx):
    return (df.loc[idx, cm['kWhDelivered']] /
            df.loc[idx, cm['RequestedDemand']].replace(0, np.nan)).fillna(0).values


def scores(y, p):
    y, p = np.asarray(y).astype(int), np.asarray(p).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, p, labels=[0, 1]).ravel()
    return {
        'accuracy': accuracy_score(y, p),
        'balanced_accuracy': balanced_accuracy_score(y, p),
        'macro_f1': f1_score(y, p, average='macro', zero_division=0),
        'mcc': matthews_corrcoef(y, p) if len(set(p)) > 1 or len(set(y)) > 1 else 0.0,
        'detection_rate': tp / (tp + fn) if tp + fn else float('nan'),
        'false_alarm_rate': fp / (fp + tn) if fp + tn else float('nan'),
        'single_class': len(set(p.tolist())) < 2,
    }


def locate(path):
    if path and os.path.exists(path):
        return path
    for root, _, files in os.walk(os.path.join(DEFAULT_WS, 'results')):
        if os.path.basename(path) in files:
            return os.path.join(root, os.path.basename(path))
    return None


def main(argv=None):
    ap = argparse.ArgumentParser(description="Deployed vs default-configured classifiers.")
    ap.add_argument('--results', help='main results JSON (adds the evaluated sample and the LLM agents)')
    ap.add_argument('--data', default=DEFAULT_DATA)
    ap.add_argument('--workspace', default=DEFAULT_WS)
    ap.add_argument('--out', default='ml_baselines')
    a = ap.parse_args(argv)
    print(VERSION)
    warnings.filterwarnings('ignore')

    models_dir = os.path.join(a.workspace, 'models')
    if not os.path.exists(a.data):
        print(f"dataset not found: {a.data}  (use --data)")
        return 1
    sp = os.path.join(models_dir, 'split_info_v6.pkl')
    if not os.path.exists(sp):
        print(f"split file not found: {sp}  (run the study once first, or use --workspace)")
        return 1
    df = pd.read_csv(a.data)
    cm = get_column_mapping(df)
    with open(sp, 'rb') as f:
        si = pickle.load(f)
    rs = si.get('random_state', 42)
    tr, te = list(si['train_indices']), list(si['test_indices'])
    y = df[cm['label']].astype(int)
    Xtr, Xte = features(df, cm, tr), features(df, cm, te)

    with open(os.path.join(models_dir, 'ev_scaler.pkl'), 'rb') as f:
        dep_scaler = pickle.load(f)

    # Evaluation sets: whole test partition, and the evaluated sample.
    sets = {'test partition': te}
    agents = {}
    if a.results:
        p = locate(a.results)
        if not p:
            print(f"results file not found: {a.results}")
            return 1
        with open(p, encoding='utf-8') as f:
            R = json.load(f)
        sample = [int(r['index']) for r in (R.get('results_llama') or R.get('results_qwen')
                                             or R.get('results_glm') or [])]
        sets[f'evaluated sample (n={len(sample)})'] = sample
        for key, name in (('results_llama', 'Llama3 agent'), ('results_qwen', 'Qwen3.5 agent'),
                          ('results_glm', 'GLM-4.7-flash agent')):
            rows = R.get(key) or []
            if rows:
                agents[name] = {int(r['index']): (1 if r['predicted'] == 'Malicious' else 0)
                                for r in rows}

    # Predictions per configuration, indexed by session.
    preds = {}   # (config, model) -> pd.Series over test indices
    Xte_dep = dep_scaler.transform(Xte.values)
    dep_votes = []
    for name, fn in DEPLOYED.items():
        with open(os.path.join(models_dir, fn), 'rb') as f:
            m = pickle.load(f)
        pr = m.predict(Xte_dep).astype(int)
        preds[('deployed', SHORT[name])] = pd.Series(pr, index=te)
        dep_votes.append(pr)
    maj = (np.sum(dep_votes, axis=0) > len(dep_votes) / 2).astype(int)
    preds[('deployed', 'majority vote')] = pd.Series(maj, index=te)

    sc = StandardScaler().fit(Xtr.values)
    for name, m in default_models(rs).items():
        m.fit(sc.transform(Xtr.values), y.loc[tr].values)
        preds[('default', SHORT[name])] = pd.Series(m.predict(sc.transform(Xte.values)).astype(int), index=te)

    Xtr_r = Xtr.assign(ratio=ratio_of(df, cm, tr))
    Xte_r = Xte.assign(ratio=ratio_of(df, cm, te))
    sc_r = StandardScaler().fit(Xtr_r.values)
    for name, m in default_models(rs).items():
        m.fit(sc_r.transform(Xtr_r.values), y.loc[tr].values)
        preds[('default+ratio', SHORT[name])] = pd.Series(
            m.predict(sc_r.transform(Xte_r.values)).astype(int), index=te)

    preds[('rule', 'ratio > 1.3')] = pd.Series((ratio_of(df, cm, te) > RATIO_THRESHOLD).astype(int), index=te)

    rows = []
    for set_name, idx in sets.items():
        yy = y.loc[idx].values
        for (cfg, model), s in preds.items():
            r = scores(yy, s.loc[idx].values)
            rows.append({'set': set_name, 'config': cfg, 'model': model,
                         'settings': DEPLOYED_SETTINGS.get(model, '') if cfg == 'deployed'
                         else ('scikit-learn defaults' if cfg == 'default'
                               else 'defaults + delivery ratio' if cfg == 'default+ratio' else ''),
                         'n': len(idx), **r})
        if set_name != 'test partition':
            for name, d in agents.items():
                common = [i for i in idx if i in d]
                r = scores(y.loc[common].values, [d[i] for i in common])
                rows.append({'set': set_name, 'config': 'LLM agent (Scenario A)', 'model': name,
                             'settings': '', 'n': len(common), **r})

    T = pd.DataFrame(rows)
    os.makedirs(a.out, exist_ok=True)
    T.to_csv(os.path.join(a.out, 'ml_baselines.csv'), index=False)
    meta = {'version': VERSION, 'train_sessions': len(tr), 'test_sessions': len(te),
            'train_ratio': si.get('train_ratio'), 'random_state': rs,
            'features': FEATURE_NAMES, 'rows': rows}
    with open(os.path.join(a.out, 'ml_baselines.json'), 'w', encoding='utf-8') as f:
        json.dump(meta, f, indent=2, default=lambda o: bool(o) if isinstance(o, np.bool_) else float(o))

    lines = [VERSION, f"Train {len(tr)} sessions, test {len(te)} sessions, "
                      f"features {FEATURE_NAMES} (deployed and default), random_state {rs}", ""]
    for set_name in sets:
        lines.append(f"== {set_name}")
        lines.append(f"{'config':<24}{'model':<22}{'Acc':>7}{'BalAcc':>8}{'MacF1':>8}"
                     f"{'MCC':>8}{'DR':>7}{'FAR':>7}  one-class")
        for r in rows:
            if r['set'] != set_name:
                continue
            lines.append(f"{r['config']:<24}{r['model']:<22}{r['accuracy']:>7.3f}"
                         f"{r['balanced_accuracy']:>8.3f}{r['macro_f1']:>8.3f}{r['mcc']:>8.3f}"
                         f"{r['detection_rate']:>7.3f}{r['false_alarm_rate']:>7.3f}  "
                         f"{'yes' if r['single_class'] else ''}")
        lines.append("")
    text = "\n".join(lines)
    print(text)
    with open(os.path.join(a.out, 'ml_baselines.txt'), 'w', encoding='utf-8') as f:
        f.write(text)

    # LaTeX: one table, macro-F1 and MCC on each evaluation set.
    set_names = list(sets)
    order = [k for k in preds]
    L = [r"\begin{table*}[t]", r"\centering",
         r"\caption{Deployed classifiers against the same algorithms with scikit-learn "
         r"default settings, trained on the same training partition. ``+ratio'' adds the "
         r"delivery ratio as a fifth feature. Macro-F1 / MCC; $^{\dagger}$ the model "
         r"predicts a single class.}",
         r"\label{tab:ml-baselines}",
         r"\begin{tabular}{ll" + "c" * len(set_names) + "}", r"\toprule",
         "Configuration & Model & " + " & ".join(s.replace('n=', '$n=$') for s in set_names) + r" \\",
         r"\midrule"]
    labels = {'deployed': 'Deployed (V23)', 'default': 'Default', 'default+ratio': 'Default + ratio',
              'rule': 'Rule', 'LLM agent (Scenario A)': 'LLM agent'}
    keys = order + [('LLM agent (Scenario A)', n) for n in agents]
    last = None
    for cfg, model in keys:
        cells = []
        for s in set_names:
            r = next((x for x in rows if x['set'] == s and x['config'] == cfg and x['model'] == model), None)
            cells.append('--' if r is None else
                         f"{r['macro_f1']:.3f} / {r['mcc']:.3f}" + (r"$^{\dagger}$" if r['single_class'] else ''))
        if last is not None and cfg != last:
            L.append(r"\midrule")
        L.append(f"{labels.get(cfg, cfg) if cfg != last else ''} & {model.replace('>', '$>$')} & "
                 + " & ".join(cells) + r" \\")
        last = cfg
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""]
    with open(os.path.join(a.out, 'ml_baselines.tex'), 'w', encoding='utf-8') as f:
        f.write("\n".join(L))
    print(f"Written to {os.path.abspath(a.out)}: ml_baselines.csv/.json/.tex/.txt")
    return 0


if __name__ == '__main__':
    sys.exit(main())
