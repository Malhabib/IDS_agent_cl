#!/usr/bin/env python3
"""
EV-IDS-Agent V34 -- setup facts for the Experimental setup section.

Collects, from the files the run actually used, the facts a reviewer asks for
and the paper must state exactly:

  1. Data partitions: dataset size, train/test proportions, the number of
     sessions and of each class in each partition, and the difficulty zones of
     the test partition.
  2. Evaluation sample and its ORDER: the evaluated sessions in the order each
     agent processed them, whether the order was the same for all three
     agents, and a fingerprint of that order (long-term memory depends on it).
  3. Memory and retrieval settings and whether they were live in the run
     (sessions in which LTM returned cases, sessions in which RAG returned a
     document).
  4. Workstation: CPU, cores, RAM, GPU and VRAM, OS, Python and library
     versions, and the Ollama models' parameter size and quantisation.

It changes nothing. Run it on the machine that ran the study:

    python setup_facts_v34.py --results triple_llm_v6_v33_A_..._040134.json

Outputs (folder setup_facts/ by default):
    setup_facts.json   every value, machine readable
    setup_facts.tex    two LaTeX tables (partitions, hardware/software)
    setup_facts.txt    the same as printed on screen
"""
import argparse
import hashlib
import json
import os
import pickle
import platform
import subprocess
import sys
from datetime import datetime

import numpy as np
import pandas as pd

VERSION = "V34 setup facts 2026-12-15"

DEFAULT_DATA = (r"D:\OneDrive - Hamad bin Khalifa University\project 2"
                r"\ev_mil_framework_corrected\dataset"
                r"\Processed_ACNdata_CMA6_1_fu_4_test.csv")
DEFAULT_WS = "./ev_ids_workspace_v6"
MODELS = ["llama3:latest", "qwen3.5:latest", "glm-4.7-flash:latest"]

# Copied verbatim from ev_ids_agent_v6_triple_llm_v34.py so this script does
# not need the agent's heavy dependencies.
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


def classify_difficulty_zone(delivery_ratio):
    if delivery_ratio > 1.5 or delivery_ratio < 0.4:   return "EASY_ATTACK"
    elif 1.3 <= delivery_ratio <= 1.5:                  return "BORDERLINE_HIGH"
    elif 0.4 <= delivery_ratio <= 0.6:                  return "BORDERLINE_LOW"
    elif 0.8 <= delivery_ratio <= 1.2:                  return "EASY_NORMAL"
    elif 1.2 < delivery_ratio < 1.3:                    return "AMBIGUOUS_HIGH"
    elif 0.6 < delivery_ratio < 0.8:                    return "AMBIGUOUS_LOW"
    else:                                                return "UNCERTAIN"


def is_hard_case(ratio, label):
    """Same definition as paper_metrics_v34.is_hard_case."""
    if ratio is None or not np.isfinite(ratio):
        return False
    if int(label) == 0:
        return ratio > 1.3
    return 0.8 <= ratio <= 1.2


def index_hash(idx):
    return hashlib.sha256(",".join(str(int(i)) for i in idx).encode()).hexdigest()[:12]


def order_hash(idx):
    # Same as index_hash but documented separately: the ORDER is part of it.
    return index_hash(idx)


# ── 1. data partitions ───────────────────────────────────────────────────────
def partitions(data_path, models_dir):
    out = {'data_path': data_path}
    if not os.path.exists(data_path):
        out['error'] = f"dataset not found: {data_path}"
        return out, None, None
    df = pd.read_csv(data_path)
    cm = get_column_mapping(df)
    lab = df[cm['label']].astype(int)
    out['total_sessions'] = int(len(df))
    out['total_attack'] = int((lab == 1).sum())
    out['total_normal'] = int((lab == 0).sum())
    sp = os.path.join(models_dir, 'split_info_v6.pkl')
    if not os.path.exists(sp):
        out['error'] = f"split file not found: {sp} (run the study once first)"
        return out, df, None
    with open(sp, 'rb') as f:
        si = pickle.load(f)
    tr, te = list(si['train_indices']), list(si['test_indices'])
    out['train_ratio'] = si.get('train_ratio')
    out['random_state'] = si.get('random_state')
    out['stratified_split'] = True   # auto_train_models_v6 uses stratify=label
    for name, idx in (('train', tr), ('test', te)):
        l = lab.loc[idx]
        out[f'{name}_sessions'] = int(len(idx))
        out[f'{name}_share'] = round(len(idx) / len(df), 4)
        out[f'{name}_attack'] = int((l == 1).sum())
        out[f'{name}_normal'] = int((l == 0).sum())
    out['test_split_hash'] = index_hash(sorted(te))
    ratio = df[cm['kWhDelivered']] / df[cm['RequestedDemand']].replace(0, np.nan)
    zones = {}
    for i in te:
        r = ratio.loc[i]
        z = classify_difficulty_zone(r) if pd.notna(r) else 'UNKNOWN'
        zz = zones.setdefault(z, {'attack': 0, 'normal': 0})
        zz['attack' if lab.loc[i] == 1 else 'normal'] += 1
    out['test_zones'] = zones
    out['test_hard_cases'] = int(sum(is_hard_case(ratio.loc[i], lab.loc[i])
                                     for i in te if pd.notna(ratio.loc[i])))
    out['ltm_seed_from_train'] = "50 sessions (25 attack, 25 normal), random_state 42"
    return out, df, si


# ── 2. evaluation sample and order ───────────────────────────────────────────
SLOTS = (('results_llama', 'Llama3'), ('results_qwen', 'Qwen3.5'),
         ('results_glm', 'GLM-4.7-flash'))


def locate(path):
    if os.path.exists(path):
        return path
    for root, _, files in os.walk(os.path.join(DEFAULT_WS, 'results')):
        if os.path.basename(path) in files:
            return os.path.join(root, os.path.basename(path))
    return None


def sample_and_order(results_path, df, si):
    p = locate(results_path)
    if not p:
        return {'error': f"results file not found: {results_path}"}
    with open(p, encoding='utf-8') as f:
        R = json.load(f)
    out = {'results_file': os.path.basename(p)}
    orders = {}
    for key, name in SLOTS:
        rows = R.get(key) or []
        orders[name] = [int(r['index']) for r in rows]
    ref = next((o for o in orders.values() if o), [])
    out['n_evaluated'] = len(ref)
    out['same_order_for_all_agents'] = all(o == ref for o in orders.values() if o)
    out['order_hash'] = order_hash(ref)
    out['selected_hash_recorded'] = R.get('selected_hash')
    out['sampling_design'] = R.get('sampling_design', 'not recorded (V33 run)')
    out['sampling_seed'] = R.get('sample_seed', R.get('sampling_seed', 42))
    out['first_10_in_order'] = ref[:10]
    out['order_full'] = ref
    if si is not None:
        te = set(si['test_indices'])
        out['all_in_test_partition'] = all(i in te for i in ref)
        tr = set(si['train_indices'])
        out['overlap_with_train'] = int(sum(1 for i in ref if i in tr))
    if df is not None and ref:
        lab = df.loc[ref, get_column_mapping(df)['label']].astype(int)
        out['attack'] = int((lab == 1).sum())
        out['normal'] = int((lab == 0).sum())
    live = {}
    for key, name in SLOTS:
        rows = R.get(key) or []
        if not rows:
            continue
        ltm = [int(r['result'].get('ltm_cases_referenced', 0)) for r in rows]
        rag = [int(r['result'].get('rag_sources_used', 0)) for r in rows]
        live[name] = {
            'sessions': len(rows),
            'sessions_with_ltm_cases': sum(1 for x in ltm if x > 0),
            'mean_ltm_cases': round(float(np.mean(ltm)), 2),
            'sessions_with_rag_document': sum(1 for x in rag if x > 0),
            'correct_decisions_stored_in_ltm': sum(
                1 for r in rows if r.get('correct') and not r['result'].get('llm_error')),
        }
    out['retrieval_live'] = live
    out['ltm_lambda'] = R.get('ltm_lambda', [0.3, 0.7])
    return out


# ── 4. workstation ───────────────────────────────────────────────────────────
def _run(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=20,
                              shell=isinstance(cmd, str)).stdout.strip()
    except Exception:
        return ""


def cpu_name():
    if sys.platform.startswith('win'):
        try:
            import winreg
            k = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                               r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
            return winreg.QueryValueEx(k, "ProcessorNameString")[0].strip()
        except Exception:
            pass
    if os.path.exists('/proc/cpuinfo'):
        for line in open('/proc/cpuinfo'):
            if line.lower().startswith('model name'):
                return line.split(':', 1)[1].strip()
    if sys.platform == 'darwin':
        return _run(['sysctl', '-n', 'machdep.cpu.brand_string'])
    return platform.processor() or 'unknown'


def ram_gb():
    try:
        import psutil
        return round(psutil.virtual_memory().total / 2**30, 1)
    except Exception:
        pass
    if sys.platform.startswith('win'):
        try:
            import ctypes

            class MS(ctypes.Structure):
                _fields_ = [('dwLength', ctypes.c_ulong), ('dwMemoryLoad', ctypes.c_ulong),
                            ('ullTotalPhys', ctypes.c_ulonglong), ('ullAvailPhys', ctypes.c_ulonglong),
                            ('ullTotalPageFile', ctypes.c_ulonglong), ('ullAvailPageFile', ctypes.c_ulonglong),
                            ('ullTotalVirtual', ctypes.c_ulonglong), ('ullAvailVirtual', ctypes.c_ulonglong),
                            ('sullAvailExtendedVirtual', ctypes.c_ulonglong)]
            m = MS()
            m.dwLength = ctypes.sizeof(MS)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
            return round(m.ullTotalPhys / 2**30, 1)
        except Exception:
            pass
    if os.path.exists('/proc/meminfo'):
        for line in open('/proc/meminfo'):
            if line.startswith('MemTotal'):
                return round(int(line.split()[1]) / 2**20, 1)
    return None


def cores():
    phys = None
    try:
        import psutil
        phys = psutil.cpu_count(logical=False)
    except Exception:
        pass
    return phys, os.cpu_count()


def gpus():
    q = _run(['nvidia-smi', '--query-gpu=name,memory.total,driver_version',
              '--format=csv,noheader,nounits'])
    out = []
    for line in q.splitlines():
        parts = [p.strip() for p in line.split(',')]
        if len(parts) >= 3:
            out.append({'name': parts[0], 'vram_gb': round(float(parts[1]) / 1024, 1),
                        'driver': parts[2]})
    cuda = ""
    head = _run(['nvidia-smi'])
    for tok in head.split('|'):
        if 'CUDA Version' in tok:
            cuda = tok.split('CUDA Version:')[-1].strip()
    return out, cuda


def libs():
    import importlib
    v = {'python': platform.python_version()}
    for m in ('numpy', 'pandas', 'sklearn', 'shap', 'lime', 'chromadb',
              'sentence_transformers', 'torch', 'matplotlib', 'requests'):
        try:
            mod = importlib.import_module(m)
            v[m] = getattr(mod, '__version__', 'installed')
        except Exception:
            v[m] = 'not installed'
    return v


def ollama(base):
    try:
        import requests
    except ImportError:
        return {'error': 'requests not installed'}
    info = {'url': base}
    try:
        info['version'] = requests.get(f"{base}/api/version", timeout=5).json().get('version')
    except Exception as e:
        return {'error': f"Ollama not reachable at {base} ({e}); start it and re-run"}
    info['models'] = {}
    for m in MODELS:
        try:
            r = requests.post(f"{base}/api/show", json={'model': m}, timeout=20).json()
            d = r.get('details', {}) or {}
            mi = r.get('model_info', {}) or {}
            ctx = next((v for k, v in mi.items() if k.endswith('.context_length')), None)
            info['models'][m] = {
                'family': d.get('family'), 'parameter_size': d.get('parameter_size'),
                'quantization': d.get('quantization_level'), 'format': d.get('format'),
                'native_context_length': ctx}
        except Exception as e:
            info['models'][m] = {'error': str(e)}
    for k in ('OLLAMA_NUM_PARALLEL', 'OLLAMA_MAX_LOADED_MODELS', 'OLLAMA_FLASH_ATTENTION',
              'OLLAMA_KV_CACHE_TYPE', 'EV_IDS_NUM_CTX'):
        if os.environ.get(k):
            info.setdefault('env', {})[k] = os.environ[k]
    return info


def workstation(base):
    g, cuda = gpus()
    phys, logical = cores()
    return {'os': f"{platform.system()} {platform.release()} ({platform.version()})",
            'machine': platform.machine(), 'cpu': cpu_name(),
            'cpu_physical_cores': phys, 'cpu_logical_cores': logical,
            'ram_gb': ram_gb(), 'gpus': g, 'cuda': cuda,
            'libraries': libs(), 'ollama': ollama(base)}


# ── output ───────────────────────────────────────────────────────────────────
def tex_escape(s):
    return (str(s).replace('\\', r'\textbackslash{}').replace('_', r'\_')
            .replace('%', r'\%').replace('&', r'\&').replace('#', r'\#'))


def to_tex(F):
    P, S, W = F.get('partitions', {}), F.get('sample', {}), F.get('workstation', {})
    L = []
    if 'train_sessions' in P:
        L += [r"\begin{table}[t]", r"\centering",
              r"\caption{Data partitions. The split is stratified by class "
              f"(random state {P.get('random_state')}).}}",
              r"\label{tab:partitions}", r"\begin{tabular}{lrrr}", r"\toprule",
              r"Partition & Sessions & Attack & Normal \\", r"\midrule",
              f"Full dataset & {P['total_sessions']} & {P['total_attack']} & {P['total_normal']} \\\\",
              f"Training ({P['train_share']*100:.0f}\\%) & {P['train_sessions']} & {P['train_attack']} & {P['train_normal']} \\\\",
              f"Test ({P['test_share']*100:.0f}\\%) & {P['test_sessions']} & {P['test_attack']} & {P['test_normal']} \\\\"]
        if 'n_evaluated' in S:
            L.append(f"Evaluated sample (seed {S.get('sampling_seed')}) & {S['n_evaluated']} & "
                     f"{S.get('attack', '')} & {S.get('normal', '')} \\\\")
        L += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    if W:
        rows = [('Operating system', W.get('os', '')), ('CPU', W.get('cpu', '')),
                ('CPU cores (physical / logical)',
                 f"{W.get('cpu_physical_cores')} / {W.get('cpu_logical_cores')}"),
                ('RAM', f"{W.get('ram_gb')} GB")]
        for g in W.get('gpus', []):
            rows.append(('GPU', f"{g['name']}, {g['vram_gb']} GB VRAM (driver {g['driver']})"))
        if not W.get('gpus'):
            rows.append(('GPU', 'none detected by nvidia-smi'))
        o = W.get('ollama', {})
        if 'version' in o:
            rows.append(('Inference server', f"Ollama {o['version']}"))
            for m, d in o.get('models', {}).items():
                if 'error' not in d:
                    rows.append((m, f"{d.get('parameter_size')} parameters, "
                                    f"{d.get('quantization')} quantisation"))
        lv = W.get('libraries', {})
        rows.append(('Python / scikit-learn', f"{lv.get('python')} / {lv.get('sklearn')}"))
        rows.append(('SHAP / LIME', f"{lv.get('shap')} / {lv.get('lime')}"))
        rows.append(('ChromaDB / sentence-transformers',
                     f"{lv.get('chromadb')} / {lv.get('sentence_transformers')}"))
        L += [r"\begin{table}[t]", r"\centering",
              r"\caption{Workstation and software used for every run.}",
              r"\label{tab:hardware}", r"\begin{tabular}{lp{0.55\columnwidth}}", r"\toprule",
              r"Item & Value \\", r"\midrule"]
        L += [f"{tex_escape(a)} & {tex_escape(b)} \\\\" for a, b in rows]
        L += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    return "\n".join(L)


def summary(F):
    P, S, W = F.get('partitions', {}), F.get('sample', {}), F.get('workstation', {})
    L = [f"EV-IDS-Agent setup facts ({VERSION}), {F['generated']}", ""]
    L.append("1. DATA PARTITIONS")
    if 'error' in P:
        L.append(f"   {P['error']}")
    if 'total_sessions' in P:
        L.append(f"   Dataset: {P['total_sessions']} sessions "
                 f"({P['total_attack']} attack, {P['total_normal']} normal)")
    if 'train_sessions' in P:
        L.append(f"   Train: {P['train_sessions']} ({P['train_share']*100:.1f}%): "
                 f"{P['train_attack']} attack, {P['train_normal']} normal")
        L.append(f"   Test:  {P['test_sessions']} ({P['test_share']*100:.1f}%): "
                 f"{P['test_attack']} attack, {P['test_normal']} normal")
        L.append(f"   Split: train_ratio={P['train_ratio']}, random_state={P['random_state']}, "
                 f"stratified by label, split hash {P['test_split_hash']}")
        L.append(f"   Hard counterexamples available in test: {P['test_hard_cases']}")
        L.append("   Test difficulty zones: " + ", ".join(
            f"{z} {v['attack']}A/{v['normal']}N" for z, v in sorted(P['test_zones'].items())))
    L += ["", "2. EVALUATION SAMPLE AND ORDER"]
    if 'error' in S:
        L.append(f"   {S['error']}")
    elif S:
        L.append(f"   {S['n_evaluated']} sessions ({S.get('attack')} attack, {S.get('normal')} normal), "
                 f"seed {S['sampling_seed']}, design {S['sampling_design']}")
        L.append(f"   All from the test partition: {S.get('all_in_test_partition')}; "
                 f"overlap with training: {S.get('overlap_with_train')}")
        L.append(f"   Same order for all three agents: {S['same_order_for_all_agents']}; "
                 f"order fingerprint {S['order_hash']}")
        L.append(f"   First 10 sessions in order: {S['first_10_in_order']}")
        for name, v in S.get('retrieval_live', {}).items():
            L.append(f"   {name}: LTM cases in {v['sessions_with_ltm_cases']}/{v['sessions']} "
                     f"sessions (mean {v['mean_ltm_cases']}), RAG document in "
                     f"{v['sessions_with_rag_document']}/{v['sessions']}, "
                     f"{v['correct_decisions_stored_in_ltm']} decisions written to LTM")
    L += ["", "3. WORKSTATION"]
    if W:
        L.append(f"   OS: {W['os']}")
        L.append(f"   CPU: {W['cpu']} ({W['cpu_physical_cores']} physical / "
                 f"{W['cpu_logical_cores']} logical cores)")
        L.append(f"   RAM: {W['ram_gb']} GB")
        for g in W['gpus'] or [{'name': 'none detected', 'vram_gb': '-', 'driver': '-'}]:
            L.append(f"   GPU: {g['name']}, {g['vram_gb']} GB VRAM, driver {g['driver']}"
                     + (f", CUDA {W['cuda']}" if W.get('cuda') else ""))
        o = W['ollama']
        if 'error' in o:
            L.append(f"   Ollama: {o['error']}")
        else:
            L.append(f"   Ollama {o.get('version')}")
            for m, d in o['models'].items():
                L.append(f"     {m}: " + (d['error'] if 'error' in d else
                         f"{d['parameter_size']} params, {d['quantization']}, "
                         f"family {d['family']}, native context {d['native_context_length']}"))
        L.append("   Libraries: " + ", ".join(f"{k} {v}" for k, v in W['libraries'].items()))
    return "\n".join(L)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Collect the facts for the Experimental setup section.")
    ap.add_argument('--results', help='main results JSON of the run (bare name is searched '
                                      'under ev_ids_workspace_v6/results)')
    ap.add_argument('--data', default=DEFAULT_DATA)
    ap.add_argument('--workspace', default=DEFAULT_WS)
    ap.add_argument('--ollama', default='http://localhost:11434')
    ap.add_argument('--no-hardware', action='store_true')
    ap.add_argument('--out', default='setup_facts')
    a = ap.parse_args(argv)
    print(VERSION)
    F = {'generated': datetime.now().isoformat(timespec='seconds')}
    P, df, si = partitions(a.data, os.path.join(a.workspace, 'models'))
    F['partitions'] = P
    if a.results:
        F['sample'] = sample_and_order(a.results, df, si)
    if not a.no_hardware:
        F['workstation'] = workstation(a.ollama)
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, 'setup_facts.json'), 'w', encoding='utf-8') as f:
        json.dump(F, f, indent=2, default=str)
    with open(os.path.join(a.out, 'setup_facts.tex'), 'w', encoding='utf-8') as f:
        f.write(to_tex(F))
    text = summary(F)
    with open(os.path.join(a.out, 'setup_facts.txt'), 'w', encoding='utf-8') as f:
        f.write(text + "\n")
    print(text)
    print(f"\nWritten to {os.path.abspath(a.out)}: setup_facts.json, setup_facts.tex, setup_facts.txt")
    return 0


if __name__ == '__main__':
    sys.exit(main())
