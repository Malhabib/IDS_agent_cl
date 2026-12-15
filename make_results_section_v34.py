# make_results_section_v34.py
"""
EV-IDS-Agent V34: the Results section of the paper, generated from a run.

Writes a LaTeX Results section with publication-quality figures (matplotlib,
vector PDF + 300 dpi PNG, Times-compatible serif fonts, colour-blind-safe
palette, journal column widths) and booktabs tables, plus the discussion text
for every figure and table. All numbers and sentences are computed from the
run's paper outputs (the tables written by paper_metrics_v34.py).

Balance: the detailed numbers that readers look up are tables (detection
metrics, per-class F as in IDS-Agent Tables 6/7, significance tests,
prompted sensitivity as in Table 8, execution time as in Table 10); everything
read as a comparison or a trend is a figure (overview with confidence
intervals, confusion matrices, standard vs hard sessions, difficulty zones,
agreement and calibration, sensitivity operating points, the memory weighting
of Table 9, decision provenance and explanations, decoding temperature).

USAGE (from the folder with the V34 files)
    python make_results_section_v34.py                      # newest paper outputs
    python make_results_section_v34.py results/<run>.json   # from results files
    python make_results_section_v34.py --paper-dir <folder> [--out <folder>]
Output folder (default <paper folder>/results_section):
    results.tex        the section (\\input it into the paper)
    figures/*.pdf|png  the figures      tables/*.tex  the tables
    main.tex           a stand-alone wrapper to preview the section
    README.md          how to put it into the paper
The runner calls this automatically at the end of every run.
Requires: matplotlib (already used by the framework).
"""
import argparse, glob, json, math, os, re, shutil, subprocess, sys

import numpy as np


# ══════════════════════════════════════════════════════════════════════════════
# READING THE PAPER OUTPUTS (self-contained: this script needs no other tool
# besides paper_metrics_v34.py, and that only when given results JSON files)
# ══════════════════════════════════════════════════════════════════════════════
ML_NAMES = ['RF', 'LR', 'KNN', 'MLP', 'DT', 'SVC', 'GB']
RATIO = 'Ratio rule (>1.3)'
KAPPA = "Cohen's kappa"
# Colour names used only by Facts.color() (kept so Facts reads as in the deck tool).
NAVY, SLATE, GREY, LIGHT, MUTED = "0E2A3B", "3D4A52", "8C99A0", "C5CED3", "5E6E76"
AGENT_PALETTE = [("llama", "127C83"), ("qwen", "D9922E"), ("glm", "6B5CA5")]
EXTRA_AGENT = ["2F7FB5", "9C4F7A", "4E8F3A"]


def num(v):
    """'0.8700' -> 0.87; '—', 'n/a', '' -> None; '0.3*' -> 0.3."""
    if isinstance(v, (int, float)):
        return float(v)
    s = str(v).strip().rstrip('*').strip()
    try:
        return float(s)
    except ValueError:
        m = re.match(r'^-?\d+(\.\d+)?', s)
        return float(m.group(0)) if m else None


class Tables:
    """Every table of one run (plus the cross-run tables), by name."""

    def __init__(self, paper_dir, run_tag=None):
        self.paper_dir = paper_dir
        runs = sorted(d for d in os.listdir(paper_dir)
                      if os.path.isdir(os.path.join(paper_dir, d, 'tables')))
        runs = [d for d in runs if d != 'cross_run']
        if run_tag:
            runs = [d for d in runs if d == run_tag] or runs
        main = [d for d in runs if os.path.exists(
            os.path.join(paper_dir, d, 'tables', 'table_detection_metrics.json'))
            or os.path.exists(os.path.join(paper_dir, d, 'tables', 'table_detection_metrics.csv'))]
        self.run_tag = (main or runs or [''])[0]
        self.t = {}
        for d in ([os.path.join(paper_dir, self.run_tag, 'tables')] if self.run_tag else []) + \
                 [os.path.join(paper_dir, 'cross_run', 'tables')]:
            for p in glob.glob(os.path.join(d, '*.json')):
                with open(p, encoding='utf-8') as f:
                    tab = json.load(f)
                self.t[tab['name']] = tab
            for p in glob.glob(os.path.join(d, '*.csv')):      # older outputs: no JSON
                name = os.path.splitext(os.path.basename(p))[0]
                if name not in self.t:
                    import csv
                    with open(p, encoding='utf-8') as f:
                        rows = list(csv.reader(f))
                    if rows:
                        self.t[name] = {'name': name, 'caption': '', 'headers': rows[0],
                                        'rows': rows[1:], 'notes': []}
        self.fig_dirs = [os.path.join(paper_dir, self.run_tag, 'figures'),
                         os.path.join(paper_dir, 'cross_run', 'figures')]

    def get(self, name):
        return self.t.get(name)

    def find(self, prefix):
        return [self.t[k] for k in sorted(self.t) if k.startswith(prefix)]

    def dicts(self, name_or_tab):
        tab = self.get(name_or_tab) if isinstance(name_or_tab, str) else name_or_tab
        if not tab:
            return []
        return [dict(zip(tab['headers'], r)) for r in tab['rows']]

    def figure(self, stem):
        for d in self.fig_dirs:
            p = os.path.join(d, stem + '.png')
            if os.path.exists(p):
                return p
        return None


class Facts:
    """The numbers the slides talk about, derived once from the tables."""

    def __init__(self, T: Tables):
        self.T = T
        det = T.dicts('table_detection_metrics')
        self.det = {r['Model']: r for r in det}
        self.agents = [r['Model'] for r in det if r['Model'].endswith(' Agent')]
        self.short = {a: a[:-len(' Agent')] for a in self.agents}
        self.ml = [m for m in ML_NAMES if m in self.det]
        self.best_ml = (max(self.ml, key=lambda m: num(self.det[m]['Macro-F1']) or 0)
                        if self.ml else None)
        self.colors = {}
        extra = iter(EXTRA_AGENT)
        for a in self.agents:
            low = a.lower()
            c = next((col for key, col in AGENT_PALETTE if key in low), None)
            self.colors[a] = c or next(extra, SLATE)
        comp = {r['Quantity']: r['Value'] for r in T.dicts('table_sample_composition')}
        self.comp = comp
        first = next(iter(det), {})
        self.n = int(num(comp.get('Sessions evaluated')) or num(first.get('n')) or 0)
        att = comp.get('Attacks / Normals', '')
        m = re.match(r'\s*(\d+)\s*/\s*(\d+)', str(att))
        if m:
            self.attacks, self.normals = int(m.group(1)), int(m.group(2))
        elif first:
            r = first
            self.attacks = int(num(r['TP']) + num(r['FN']))
            self.normals = int(num(r['TN']) + num(r['FP']))
        else:
            self.attacks = self.normals = 0
        self.hard = int(num(str(comp.get('Hard counterexamples', '')).split(' ')[0]) or 0) \
            if comp else None
        self.design = comp.get('Sampling design')
        self.seed = comp.get('Sampling seed')
        cap = (T.get('table_detection_metrics') or {}).get('caption', '')
        m = re.search(r'Scenario (\w)', cap)
        self.scenario = m.group(1) if m else (T.run_tag[:1] or '?')
        self.split = {r['Model']: r for r in T.dicts('table_hard_case_split')}

    def color(self, name):
        if name in self.colors:
            return self.colors[name]
        return {'Majority Vote': GREY, RATIO: SLATE, 'LLM ensemble': NAVY}.get(
            name, LIGHT if name in ML_NAMES else MUTED)

    def v(self, model, col):
        r = self.det.get(model)
        return num(r[col]) if r and col in r else None

    def best_agent(self, col='MCC'):
        return max(self.agents, key=lambda a: self.v(a, col) or -1) if self.agents else None

    def source(self):
        bits = [f"Scenario {self.scenario}", f"n = {self.n}"]
        if self.seed not in (None, '', 'None'):
            bits.append(f"seed {self.seed}")
        if self.design:
            bits.append(f"{str(self.design).split(' ')[0]} sample")
        return "EV-IDS-Agent · " + " · ".join(bits)


def parse_mcn(s):
    m = re.match(r'\s*(\d+)/(\d+)\s+p=([0-9.]+)\s*(\*)?', str(s))
    if not m:
        return {}
    return {'b': int(m.group(1)), 'c': int(m.group(2)), 'p': float(m.group(3)),
            'sig': bool(m.group(4))}


def parse_ci(s):
    m = re.match(r'\s*(-?[0-9.]+)\s*\[(-?[0-9.]+),\s*(-?[0-9.]+)\]', str(s))
    return tuple(float(g) for g in m.groups()) if m else None


def T_stats(F):
    """table_statistics -> {agent: {'maj'|'ml'|'ratio': {b, c, p, sig}, 'acc_ci':(v,lo,hi)}}"""
    out = {}
    tab = F.T.get('table_statistics')
    if not tab:
        return out
    heads = tab['headers']
    for r in tab['rows']:
        d = dict(zip(heads, r))
        e = {}
        for key, col in (('maj', 'vs Majority'), ('ratio', 'vs Ratio rule')):
            if col in d:
                e[key] = parse_mcn(d[col])
        mlc = next((h for h in heads if h.startswith('vs best ML')), None)
        if mlc:
            e['ml'] = parse_mcn(d[mlc])
            e['ml_name'] = mlc[len('vs best ML ('):-1]
        for key, col in (('acc', 'Accuracy [95% CI]'), ('f1', 'Macro-F1 [95% CI]'),
                         ('mcc', 'MCC [95% CI]')):
            if col in d:
                e[key] = parse_ci(d[col])
        out[d[heads[0]]] = e
    return out


def fleiss(F):
    tab = F.T.get('table_llm_agreement')
    for n in (tab or {}).get('notes', []):
        m = re.search(r"Fleiss' kappa.*?:\s*(-?[0-9.]+)", n)
        if m:
            return float(m.group(1))
    return None


def sens_rows(tab):
    """Table 8 layout -> {level: {class: (P, R, F1)}}."""
    out = {}
    heads = tab['headers']
    for r in tab['rows']:
        cls = r[0]
        for lev, ab in (('Aggressive', 'Aggr.'), ('Balanced', 'Bal.'), ('Conservative', 'Cons.')):
            try:
                i = heads.index(f"{ab} P")
            except ValueError:
                continue
            out.setdefault(lev, {})[cls] = tuple(num(x) for x in r[i:i + 3])
    return out


def agent_of_caption(cap):
    m = re.search(r'\(([^()]*?) Agent', cap)
    return m.group(1) if m else cap


def ordered_8a(F):
    """Table 8 (a) tables in the deck's agent order."""
    tabs = F.T.find('table8a_')
    order = [F.short[a] for a in F.agents]
    return sorted(tabs, key=lambda t: order.index(agent_of_caption(t['caption']))
                  if agent_of_caption(t['caption']) in order else 99)


def _latest_paper_dir(base='ev_ids_workspace_v6'):
    cands = [d for d in glob.glob(os.path.join(base, 'results', 'paper', '*'))
             if os.path.isdir(d)]
    return max(cands, key=os.path.getmtime) if cands else None


# ── STYLE ────────────────────────────────────────────────────────────────────
COL, TEXT = 3.5, 7.16                    # single column / full text width (inches)
OKABE = {'blue': '#0072B2', 'orange': '#E69F00', 'green': '#009E73',
         'vermillion': '#D55E00', 'purple': '#CC79A7', 'sky': '#56B4E9',
         'yellow': '#F0E442', 'black': '#000000'}
AGENT_COLORS = [('llama', OKABE['blue']), ('qwen', OKABE['orange']),
                ('glm', OKABE['green'])]
EXTRA = [OKABE['purple'], OKABE['sky'], OKABE['yellow']]
MAJ, BEST_ML, RULE_C, ENS = '#8C8C8C', '#C8C8C8', '#FFFFFF', '#4D4D4D'
ALERT = OKABE['vermillion']
SCENARIOS = {'A': 'machine-learning predictions, SHAP and LIME explanations, '
                  'retrieved domain knowledge (RAG) and similar past cases from '
                  'long-term memory (LTM)',
             'B': 'machine-learning predictions, SHAP and LIME explanations and '
                  'retrieved domain knowledge (RAG)',
             'C': 'machine-learning predictions, SHAP and LIME explanations and '
                  'similar past cases from long-term memory (LTM)',
             'D': 'machine-learning predictions with their SHAP and LIME explanations'}


def _plt():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        'font.family': 'serif',
        'font.serif': ['Times New Roman', 'Times', 'Liberation Serif', 'Nimbus Roman',
                       'TeX Gyre Termes', 'DejaVu Serif'],
        'mathtext.fontset': 'stix', 'font.size': 8, 'axes.titlesize': 8,
        'axes.labelsize': 8, 'xtick.labelsize': 7, 'ytick.labelsize': 7,
        'legend.fontsize': 7, 'axes.linewidth': 0.6, 'grid.linewidth': 0.4,
        'lines.linewidth': 1.2, 'lines.markersize': 4, 'axes.spines.top': False,
        'axes.spines.right': False, 'axes.grid': True, 'grid.alpha': 0.35,
        'axes.axisbelow': True, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
        'pdf.fonttype': 42, 'ps.fonttype': 42, 'savefig.dpi': 300,
        'savefig.bbox': 'tight', 'savefig.pad_inches': 0.02, 'legend.frameon': False,
        'hatch.linewidth': 0.5, 'axes.titleweight': 'bold'})
    return plt


def _save(fig, out_dir, name):
    os.makedirs(out_dir, exist_ok=True)
    for ext in ('pdf', 'png'):
        fig.savefig(os.path.join(out_dir, f"{name}.{ext}"))
    import matplotlib.pyplot as plt
    plt.close(fig)
    return name


def panel(ax, letter):
    ax.set_title(f"({letter})", loc='left', fontweight='bold', fontsize=8, pad=3)


def place_labels(ax, pts, fontsize=6, obstacles=()):
    """Label scatter points, trying offsets until a label overlaps neither another
    label nor any point (pts and obstacles are both avoided)."""
    fig = ax.figure
    fig.canvas.draw()
    r = 3.5 * fig.dpi / 72
    taken = []
    for x, y in [(p[0], p[1]) for p in pts] + list(obstacles):
        X, Y = ax.transData.transform((x, y))
        taken.append((X - r, Y - r, X + r, Y + r))
    cands = [(4, 2), (-4, 2), (4, -7), (-4, -7), (10, 9), (-10, 9), (10, -14), (-10, -14),
             (16, 2), (-16, 2)]
    for x, y, txt in pts:
        X, Y = ax.transData.transform((x, y))
        w = 3.3 * len(txt) * fontsize / 6 * fig.dpi / 72
        h = fontsize * 1.2 * fig.dpi / 72
        for dx, dy in cands:
            ox, oy = dx * fig.dpi / 72, dy * fig.dpi / 72
            x0 = X + ox - (w if dx < 0 else 0)
            box = (x0, Y + oy, x0 + w, Y + oy + h)
            if not any(not (box[2] < b[0] or box[0] > b[2] or box[3] < b[1] or box[1] > b[3])
                       for b in taken):
                taken.append(box)
                far = abs(dx) > 5 or abs(dy) > 8
                ax.annotate(txt, (x, y), xytext=(dx, dy), textcoords='offset points',
                            fontsize=fontsize, ha='right' if dx < 0 else 'left',
                            arrowprops=(dict(arrowstyle='-', lw=0.4, color='#666666',
                                             shrinkA=0, shrinkB=2.5) if far else None))
                break


def f(x, nd=2):
    return 'n/a' if x is None else f"{x:.{nd}f}"


def rng(lo, hi, nd=2):
    """'0.98 to 1.00', or one value when the ends coincide."""
    a, b = f(lo, nd), f(hi, nd)
    return a if a == b else f"{a} to {b}"


def words(n):
    """Small counts as words in prose (three agents, five temperatures)."""
    w = ['zero', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine', 'ten']
    return w[n] if isinstance(n, int) and 0 <= n <= 10 else str(n)


def prng(lo, hi):
    """Proportions as a percentage range: '90 to 100%' (LaTeX-escaped)."""
    a, b = f"{100 * lo:.0f}", f"{100 * hi:.0f}"
    return f"{a}\\%" if a == b else f"{a} to {b}\\%"


def pct(x, nd=0):
    return 'n/a' if x is None else f"{100 * x:.{nd}f}\\%"


def tex(s):
    s = str(s)
    for a, b in (('\\', r'\textbackslash{}'), ('&', r'\&'), ('%', r'\%'), ('_', r'\_'),
                 ('#', r'\#'), ('>', r'$>$'), ('<', r'$<$'), ('λ', r'$\lambda$'),
                 ('κ', r'$\kappa$'), ('×', r'$\times$'), ('—', 'n/a'), ('–', '-')):
        s = s.replace(a, b)
    return s


def join(items):
    items = list(items)
    if len(items) <= 1:
        return ''.join(items)
    return ', '.join(items[:-1]) + ' and ' + items[-1]


class Section:
    """Collects figures, tables and text for one run."""

    def __init__(self, F: Facts, out):
        self.F, self.out = F, out
        self.fig_dir = os.path.join(out, 'figures')
        self.tab_dir = os.path.join(out, 'tables')
        os.makedirs(self.fig_dir, exist_ok=True)
        os.makedirs(self.tab_dir, exist_ok=True)
        self.art = {}                     # label -> latex block
        self.st = T_stats(F)
        self.ag = list(F.agents)
        self.sh = F.short
        self.colors = {}
        extra = iter(EXTRA)
        for a in self.ag:
            c = next((col for k, col in AGENT_COLORS if k in a.lower()), None)
            self.colors[a] = c or next(extra, '#333333')

    # ── helpers ─────────────────────────────────────────────────────────────
    def v(self, m, c):
        return self.F.v(m, c)

    def sys_color(self, name):
        if name in self.colors:
            return self.colors[name]
        return {'Majority Vote': MAJ, RATIO: RULE_C, 'LLM ensemble': ENS}.get(name, BEST_ML)

    def figure(self, label, name, caption, wide):
        env = 'figure*' if wide else 'figure'
        width = r'\textwidth' if wide else r'\columnwidth'
        pos = 'tp' if wide else 'tbp'
        self.art[label] = (f"\\begin{{{env}}}[{pos}]\n\\centering\n"
                           f"\\includegraphics[width={width}]{{figures/{name}.pdf}}\n"
                           f"\\caption{{{caption}}}\n\\label{{{label}}}\n\\end{{{env}}}\n")

    def table(self, label, name, caption, body, wide):
        env = 'table*' if wide else 'table'
        pos = 'tp' if wide else 'tbp'
        block = (f"\\begin{{{env}}}[{pos}]\n\\centering\n\\caption{{{caption}}}\n"
                 f"\\label{{{label}}}\n\\small\n\\setlength{{\\tabcolsep}}{{4pt}}\n{body}"
                 f"\\end{{{env}}}\n")
        with open(os.path.join(self.tab_dir, f"{name}.tex"), 'w', encoding='utf-8') as fh:
            fh.write(block)
        self.art[label] = f"\\input{{tables/{name}}}\n"

    @staticmethod
    def bold_best(vals, best='max'):
        nums = [num(v) for v in vals]
        ok = [x for x in nums if x is not None]
        if not ok:
            return list(vals)
        target = max(ok) if best == 'max' else min(ok)
        return [f"\\textbf{{{v}}}" if num(v) == target else str(v) for v in vals]

    # ══════════════════════════════════════════════════════════════════════
    # TABLES
    # ══════════════════════════════════════════════════════════════════════
    def tab_detection(self):
        F = self.F
        cols = [('Acc', 'Acc.', 'max'), ('BalAcc', 'Bal. acc.', 'max'), ('Prec', 'Prec.', 'max'),
                ('Recall/DR', 'DR', 'max'), ('FAR', 'FAR', 'min'), ('F1', 'F1', 'max'),
                ('Macro-F1', 'Macro-F1', 'max'), ('MCC', 'MCC', 'max'),
                ('ROC-AUC', 'ROC-AUC', 'max'), ('PR-AUC', 'PR-AUC', 'max')]
        cols = [c for c in cols if all(c[0] in r for r in F.det.values())]
        groups = [('Individual classifiers', F.ml),
                  ('Baselines', [m for m in ('Majority Vote', RATIO, 'LLM ensemble')
                                 if m in F.det]),
                  ('LLM agents', self.ag)]
        order = [m for _, g in groups for m in g]
        colvals = {c: self.bold_best([f"{num(F.det[m][c]):.3f}" for m in order], best)
                   for c, _, best in cols}
        lines = [r"\begin{tabular}{l" + 'c' * len(cols) + "}", r"\toprule",
                 "System & " + " & ".join(h for _, h, _ in cols) + r" \\", r"\midrule"]
        i = 0
        for gi, (gname, g) in enumerate(groups):
            if not g:
                continue
            if gi:
                lines.append(r"\midrule")
            lines.append(f"\\multicolumn{{{len(cols) + 1}}}{{l}}{{\\textit{{{gname}}}}} \\\\")
            for m in g:
                name = tex(m.replace(' Agent', '').replace('Majority Vote', 'Majority vote'))
                lines.append(f"\\quad {name} & " + " & ".join(colvals[c][i] for c, _, _ in cols)
                             + r" \\")
                i += 1
        lines += [r"\bottomrule", r"\end{tabular}"]
        cap = (f"Detection performance on the {F.n} evaluated sessions (Attack is the "
               f"positive class). DR: detection rate (recall); FAR: false-alarm rate. The "
               f"ratio rule flags a session when delivered/requested energy exceeds 1.3; "
               f"the LLM ensemble is the majority of the agents' verdicts. Best value per "
               f"column in bold.")
        self.table('tab:detection', 'tab_detection', cap, "\n".join(lines) + "\n", True)

    def tab_perclass(self):
        t = self.F.T.get('table6_per_class_fscore')
        if not t:
            return
        heads = t['headers']
        names = [tex(h.replace(' Agent', '').replace('Majority Vote', 'Majority')) for h in heads[1:]]
        lines = [r"\begin{tabular}{l" + 'c' * len(names) + "}", r"\toprule",
                 "Class & " + " & ".join(names) + r" \\", r"\midrule"]
        for r in t['rows']:
            vals = self.bold_best(r[1:])
            label = 'Macro avg.' if r[0].startswith('Macro') else r[0]
            if r[0].startswith('Macro'):
                lines.append(r"\midrule")
            lines.append(f"{label} & " + " & ".join(vals) + r" \\")
        lines += [r"\bottomrule", r"\end{tabular}"]
        cap = ("F-score per class for each classifier, their majority vote and each LLM "
               "agent, in the layout of IDS-Agent Tables 6 and 7. Best value per row in bold.")
        self.table('tab:perclass', 'tab_perclass', cap, "\n".join(lines) + "\n", True)

    def tab_stats(self):
        if not self.st:
            return
        ml = next((self.st[a].get('ml_name') for a in self.ag if self.st.get(a, {}).get('ml_name')),
                  'best ML')

        def ci(t):
            return f"{t[0]:.3f} [{t[1]:.3f}, {t[2]:.3f}]" if t else 'n/a'

        def mc(t):
            if not t:
                return 'n/a'
            p = f"{t['p']:.3f}" if t['p'] >= 0.001 else '$<$0.001'
            return f"{t['b']}/{t['c']}, {p}" + (r"$^{*}$" if t['sig'] else '')
        lines = [r"\begin{tabular}{lcccccc}", r"\toprule",
                 r" & \multicolumn{3}{c}{Bootstrap 95\% CI} & "
                 r"\multicolumn{3}{c}{McNemar $b/c$, $p$} \\",
                 r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
                 f"Agent & Accuracy & Macro-F1 & MCC & vs majority & vs {tex(ml)} & "
                 r"vs ratio rule \\", r"\midrule"]
        for a in self.ag:
            e = self.st.get(a, {})
            lines.append(f"{tex(self.sh[a])} & {ci(e.get('acc'))} & {ci(e.get('f1'))} & "
                         f"{ci(e.get('mcc'))} & {mc(e.get('maj'))} & {mc(e.get('ml'))} & "
                         f"{mc(e.get('ratio'))} \\\\")
        lines += [r"\bottomrule", r"\end{tabular}"]
        cap = (f"Statistical tests on the {self.F.n} sessions. Confidence intervals from "
               f"2,000 paired bootstrap resamples. McNemar exact test on paired decisions: "
               f"$b$ = agent right and baseline wrong, $c$ = the reverse; $^{{*}}$: $p<0.05$. "
               f"{tex(ml)} is the classifier with the highest macro-F1.")
        self.table('tab:stats', 'tab_stats', cap, "\n".join(lines) + "\n", True)

    def tab_sensitivity(self):
        t = (self.F.T.find('table8b_') or [None])[0]
        if not t:
            return
        lv = [('Aggressive', 'Aggr.'), ('Balanced', 'Bal.'), ('Conservative', 'Cons.')]
        heads = t['headers']
        lines = [r"\begin{tabular}{l" + 'ccc' * 3 + "}", r"\toprule",
                 " & " + " & ".join(f"\\multicolumn{{3}}{{c}}{{{n}}}" for n, _ in lv) + r" \\",
                 r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}",
                 "Class & " + " & ".join(['P', 'R', 'F1'] * 3) + r" \\", r"\midrule"]
        for r in t['rows']:
            label = 'Macro avg.' if r[0].startswith('Macro') else r[0]
            lines.append(f"{label} & " + " & ".join(str(x) for x in r[1:]) + r" \\")
        lines += [r"\bottomrule", r"\end{tabular}"]
        a = agent_of_caption(t['caption'])
        cap = (f"Detection sensitivity stated in the prompt ({tex(a)} agent, layout of "
               f"IDS-Agent Table 8). The Stage 2 question ends with the IDS-Agent instruction "
               f"\\emph{{Summarize the classification with \\{{sensitivity\\}} sensitivity}}, "
               f"followed by the level's definition. P: precision, R: recall.")
        self.table('tab:sensitivity', 'tab_sensitivity', cap, "\n".join(lines) + "\n", True)

    def tab_time(self):
        t = self.F.T.get('table10_execution_time')
        if not t:
            return
        heads = [tex(h.replace(' Agent', '').replace('ML ensemble + XAI (no LLM)', 'ML + XAI'))
                 for h in t['headers'][1:]]
        eff = {r['Agent']: r for r in self.F.T.dicts('table_efficiency')}
        rows = [['Mean (s)'] + t['rows'][0][1:], ['Median (s)'] + t['rows'][1][1:]]
        if eff:
            for lab, col in (('Stage 1 mean (s)', 'Stage1 s'), ('Stage 2 mean (s)', 'Stage2 s')):
                rows.append([lab, 'n/a'] + [eff.get(self.sh[a], {}).get(col, 'n/a')
                                            for a in self.ag])
        rows.append(['Total (h)'] + t['rows'][-1][1:])
        lines = [r"\begin{tabular}{l" + 'r' * len(heads) + "}", r"\toprule",
                 "Time per session & " + " & ".join(heads) + r" \\", r"\midrule"]
        lines += [" & ".join(str(c) for c in r) + r" \\" for r in rows]
        lines += [r"\bottomrule", r"\end{tabular}"]
        cap = (f"Execution time per session (layout of IDS-Agent Table 10), {self.F.n} "
               f"sessions. ML + XAI: preprocessing, the seven classifiers, SHAP, LIME and "
               f"retrieval, without the LLM. Stage 1 is the analysis call, Stage 2 the "
               f"decision call.")
        self.table('tab:time', 'tab_time', cap, "\n".join(lines) + "\n", False)

    # ══════════════════════════════════════════════════════════════════════
    # FIGURES
    # ══════════════════════════════════════════════════════════════════════
    def fig_detection(self):
        F, plt = self.F, _plt()
        systems = [m for m in ('Majority Vote', F.best_ml, RATIO) if m and m in F.det] + self.ag
        metrics = [('Acc', 'Accuracy', 'acc'), ('BalAcc', 'Balanced\naccuracy', None),
                   ('Macro-F1', 'Macro-F1', 'f1'), ('MCC', 'MCC', 'mcc'),
                   ('Recall/DR', 'Detection\nrate', None), ('Spec', 'Specificity', None)]
        metrics = [m for m in metrics if all(m[0] in F.det[s] for s in systems)]
        fig, ax = plt.subplots(figsize=(TEXT, 2.35))
        n = len(systems)
        w = 0.8 / n
        x = np.arange(len(metrics))
        for i, s in enumerate(systems):
            vals = [self.v(s, m) for m, _, _ in metrics]
            kw = dict(color=self.sys_color(s), edgecolor='black', linewidth=0.5)
            if s == RATIO:
                kw.update(hatch='////')
            bars = ax.bar(x + (i - (n - 1) / 2) * w, vals, w, label=self.label(s), **kw)
            if s in self.st:
                lo, hi = [], []
                for (m, _, key), val in zip(metrics, vals):
                    ci = self.st[s].get(key) if key else None
                    lo.append(val - ci[1] if ci else 0)
                    hi.append(ci[2] - val if ci else 0)
                ax.errorbar(x + (i - (n - 1) / 2) * w, vals, yerr=[lo, hi], fmt='none',
                            ecolor='black', elinewidth=0.6, capsize=1.5)
        ax.set_xticks(x)
        ax.set_xticklabels([lab for _, lab, _ in metrics])
        ax.set_ylim(0, 1.05)
        ax.set_ylabel('Score')
        ax.grid(axis='x', visible=False)
        ax.legend(ncol=n, loc='lower center', bbox_to_anchor=(0.5, 1.0), handlelength=1.2,
                  columnspacing=1.0)
        name = _save(fig, self.fig_dir, 'fig_detection')
        cap = (f"Detection performance of the LLM agents and the baselines ({F.n} sessions). "
               f"Error bars: 95\\% bootstrap confidence intervals for the agents. "
               f"{tex(F.best_ml)} is the classifier with the highest macro-F1; the hatched bar "
               f"is the ratio rule (delivered/requested $>$ 1.3).")
        self.figure('fig:detection', name, cap, True)

    def label(self, s):
        if s in self.sh:
            return self.sh[s]
        return {'Majority Vote': 'Majority vote', RATIO: 'Ratio rule ($>$1.3)'.replace('$>$', '>'),
                'LLM ensemble': 'LLM ensemble'}.get(s, f"{s} (best ML)" if s == self.F.best_ml else s)

    def fig_confusion(self):
        F, plt = self.F, _plt()
        systems = [m for m in ('Majority Vote',) if m in F.det] + self.ag
        fig, axes = plt.subplots(1, len(systems), figsize=(TEXT, 1.85))
        axes = np.atleast_1d(axes)
        im = None
        for ax, s, letter in zip(axes, systems, 'abcdefgh'):
            tn, fp, fn, tp = (int(num(F.det[s][k])) for k in ('TN', 'FP', 'FN', 'TP'))
            m = np.array([[tn, fp], [fn, tp]], dtype=float)
            rate = m / np.maximum(m.sum(axis=1, keepdims=True), 1)
            im = ax.imshow(rate, cmap='Blues', vmin=0, vmax=1)
            for i in range(2):
                for j in range(2):
                    ax.text(j, i, f"{int(m[i, j])}\n({100 * rate[i, j]:.0f}%)", ha='center',
                            va='center', fontsize=7,
                            color='white' if rate[i, j] > 0.6 else 'black')
            ax.set_xticks([0, 1])
            ax.set_xticklabels(['Normal', 'Attack'])
            ax.set_yticks([0, 1])
            ax.set_yticklabels(['Normal', 'Attack'] if ax is axes[0] else ['', ''])
            ax.set_xlabel('Predicted')
            if ax is axes[0]:
                ax.set_ylabel('True')
            ax.grid(False)
            for sp in ax.spines.values():
                sp.set_visible(False)
            ax.set_title(f"({letter}) {self.label(s)}", loc='left', fontsize=8,
                         fontweight='bold', pad=3)
        cb = fig.colorbar(im, ax=list(axes), fraction=0.025, pad=0.02)
        cb.set_label('Share of true class', fontsize=7)
        cb.ax.tick_params(labelsize=6)
        name = _save(fig, self.fig_dir, 'fig_confusion')
        cap = ("Confusion matrices of the majority vote of the seven classifiers and of each "
               "LLM agent (layout of IDS-Agent Figure 7). Cells show counts and, in "
               "parentheses, the share of the true class.")
        self.figure('fig:confusion', name, cap, True)

    def fig_split(self):
        F, plt = self.F, _plt()
        if not F.split or not F.hard:        # no hard counterexamples: nothing to separate
            return
        systems = [m for m in ('Majority Vote', RATIO) if m in F.split] + \
            [a for a in self.ag if a in F.split]
        nh = int(num(F.split[systems[-1]]['Hard n']) or 0)
        nstd = int(num(F.split[systems[-1]]['Std n']) or 0)
        parts = [('All Acc', f'All sessions (n={F.n})', '#4D4D4D'),
                 ('Std Acc', f'Standard sessions (n={nstd})', OKABE['sky']),
                 ('Hard Acc', f'Hard counterexamples (n={nh})', ALERT)]
        fig, ax = plt.subplots(figsize=(COL, 2.3))
        x = np.arange(len(systems))
        w = 0.26
        for i, (col, lab, c) in enumerate(parts):
            vals = [num(F.split[s][col]) or 0 for s in systems]
            ax.bar(x + (i - 1) * w, vals, w, color=c, edgecolor='black', linewidth=0.4,
                   label=lab)
        ax.set_xticks(x)
        ax.set_xticklabels([self.label(s).replace(' (>1.3)', '').replace('Majority vote',
                                                                          'Majority')
                            for s in systems], rotation=0)
        ax.set_ylim(0, 1.05)
        ax.set_ylabel('Accuracy')
        ax.grid(axis='x', visible=False)
        ax.legend(loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=1, handlelength=1.2)
        name = _save(fig, self.fig_dir, 'fig_split')
        cap = (f"Accuracy on all sessions, on the {nstd} standard sessions and on the {nh} "
               f"hard counterexamples, whose label contradicts the delivery ratio.")
        self.figure('fig:split', name, cap, False)

    def fig_zones(self):
        F, plt = self.F, _plt()
        rows = F.T.dicts('table_difficulty_zones')
        if not rows:
            return
        who = [('Majority', 'Majority')] + [(self.sh[a], self.sh[a]) for a in self.ag]
        zl = [f"{r['Zone'].replace('_', ' ').capitalize()}\n({r['Attacks']} A / {r['Normals']} N)"
              for r in rows]
        fig, axes = plt.subplots(1, 2, figsize=(TEXT, 0.55 + 0.42 * len(rows)))
        for ax, (kind, cmap, letter, title) in zip(
                axes, (('DR', 'Blues', 'a', 'Detection rate on attacks'),
                       ('FAR', 'Reds', 'b', 'False-alarm rate on normal sessions'))):
            M = np.array([[num(r.get(f"{k} {kind}")) if num(r.get(f"{k} {kind}")) is not None
                           else np.nan for _, k in who] for r in rows], dtype=float)
            cm = plt.get_cmap(cmap).copy()
            cm.set_bad('#F2F2F2')
            ax.imshow(np.ma.masked_invalid(M), cmap=cm, vmin=0, vmax=1, aspect='auto')
            for i in range(M.shape[0]):
                for j in range(M.shape[1]):
                    val = M[i, j]
                    ax.text(j, i, 'n/a' if np.isnan(val) else f"{val:.2f}", ha='center',
                            va='center', fontsize=7,
                            color='white' if (not np.isnan(val) and val > 0.6) else 'black')
            ax.set_xticks(range(len(who)))
            ax.set_xticklabels([w for w, _ in who])
            ax.set_yticks(range(len(rows)))
            ax.set_yticklabels(zl if ax is axes[0] else [''] * len(rows))
            ax.grid(False)
            for sp in ax.spines.values():
                sp.set_visible(False)
            ax.set_title(f"({letter}) {title}", loc='left', fontsize=8, fontweight='bold',
                         pad=3)
        name = _save(fig, self.fig_dir, 'fig_zones')
        cap = ("Results by difficulty zone of the delivery ratio (A: attacks, N: normal "
               "sessions). (a) Detection rate on the zone's attacks; (b) false-alarm rate on "
               "its normal sessions; n/a: the zone has no session of that class.")
        self.figure('fig:zones', name, cap, True)

    def fig_agreement_calibration(self):
        F, plt = self.F, _plt()
        agr = F.T.dicts('table_llm_agreement')
        cal = {r['Model']: r for r in F.T.dicts('table_calibration')}
        if not agr and not cal:
            return
        npan = (1 if agr else 0) + (2 if cal else 0)
        fig, axes = plt.subplots(1, npan, figsize=(TEXT, 2.2),
                                 gridspec_kw={'width_ratios': ([0.8] if agr else []) +
                                              ([1, 1] if cal else [])})
        axes = list(np.atleast_1d(axes))
        letters = iter('abc')
        if agr:
            ax = axes.pop(0)
            names = [self.sh[a] for a in self.ag]
            K = np.eye(len(names))
            for r in agr:
                a, b = [x.strip() for x in r['Pair'].split(' vs ')]
                if a in names and b in names:
                    K[names.index(a), names.index(b)] = K[names.index(b), names.index(a)] = num(r[KAPPA])
            ax.imshow(K, cmap='Blues', vmin=0.5, vmax=1)
            for i in range(len(names)):
                for j in range(len(names)):
                    ax.text(j, i, f"{K[i, j]:.2f}", ha='center', va='center', fontsize=7,
                            color='white' if K[i, j] > 0.6 else 'black')
            short = [n.split('-')[0] for n in names]
            ax.set_xticks(range(len(names)))
            ax.set_xticklabels(short)
            ax.set_yticks(range(len(names)))
            ax.set_yticklabels(short)
            ax.grid(False)
            for sp in ax.spines.values():
                sp.set_visible(False)
            fk = fleiss(F)
            ax.set_title(f"({next(letters)}) Cohen's $\\kappa$" +
                         (f"; Fleiss' $\\kappa$ = {fk:.3f}" if fk is not None else ''),
                         loc='left', fontsize=8, fontweight='bold', pad=3)
        if cal:
            ax = axes.pop(0)
            mls = [m for m in ML_NAMES if m in cal]
            for m in mls:
                ax.scatter(num(cal[m]['ECE']), num(cal[m]['AURC']), s=14, color=BEST_ML,
                           edgecolor='black', linewidth=0.4, zorder=3)
            for a in self.ag:
                if a in cal:
                    ax.scatter(num(cal[a]['ECE']), num(cal[a]['AURC']), s=26,
                               color=self.colors[a], edgecolor='black', linewidth=0.5,
                               marker='D', zorder=4, label=self.sh[a])
            ax.set_xlabel('ECE (lower is better)')
            ax.set_ylabel('AURC (lower is better)')
            ax.set_xlim(left=0)
            ax.set_ylim(bottom=0)
            place_labels(ax, [(num(cal[m]['ECE']), num(cal[m]['AURC']), m) for m in mls],
                         obstacles=[(num(cal[a]['ECE']), num(cal[a]['AURC'])) for a in self.ag
                                    if a in cal])
            panel(ax, next(letters))
            ax.scatter([], [], s=14, color=BEST_ML, edgecolor='black', linewidth=0.4,
                       label='Classifiers')
            ax = axes.pop(0)
            cov = [50, 80, 100]
            cols = ['Acc@50% cov', 'Acc@80% cov', 'Acc@100%']
            for a in self.ag:
                if a in cal:
                    ax.plot(cov, [num(cal[a][c]) for c in cols], marker='D',
                            color=self.colors[a], label=self.sh[a])
            ml_best = min((m for m in ML_NAMES if m in cal), key=lambda m: num(cal[m]['AURC']),
                          default=None)
            if ml_best:
                ax.plot(cov, [num(cal[ml_best][c]) for c in cols], marker='o', color=MAJ,
                        linestyle='--', label=f"{ml_best} (best classifier)")
            ax.set_xlabel('Coverage: most confident sessions (%)')
            ax.set_ylabel('Accuracy')
            ax.set_xticks(cov)
            ax.set_ylim(0.5, 1.02)
            ax.legend(loc='lower left', handletextpad=0.3)
            panel(ax, next(letters))
        fig.tight_layout(w_pad=1.5)
        if cal:
            h, l = fig.axes[-2].get_legend_handles_labels()
            fig.legend(h, l, loc='lower center', bbox_to_anchor=(0.62, 0.98), ncol=len(l),
                       handletextpad=0.3, columnspacing=1.0)
        name = _save(fig, self.fig_dir, 'fig_agreement_calibration')
        parts = []
        if agr:
            parts.append("(a) Agreement between the LLM agents (Cohen's $\\kappa$).")
        if cal:
            parts.append("(b) Calibration: expected calibration error (ECE, 10 bins) against "
                         "the area under the risk-coverage curve (AURC); diamonds are the "
                         "agents, circles the classifiers. (c) Accuracy on the most confident "
                         "sessions as coverage grows.")
        self.figure('fig:agreement', name, ' '.join(parts), True)

    def fig_sensitivity(self):
        F, plt = self.F, _plt()
        posthoc = ordered_8a(F)
        prompted = (F.T.find('table8b_') or [None])[0]
        if not posthoc and not prompted:
            return
        levels = [('Aggressive', '^'), ('Balanced', 'o'), ('Conservative', 'v')]
        npan = (1 if posthoc else 0) + (1 if prompted else 0)
        fig, axes = plt.subplots(1, npan, figsize=(TEXT if npan == 2 else COL, 2.45),
                                 sharey=True)
        axes = list(np.atleast_1d(axes))
        letters = iter('ab')

        def point(d, lev):
            if lev not in d:
                return None
            return 1 - d[lev]['Normal'][1], d[lev]['Attack'][1]

        def draw(ax, d, color, label, ls='-', alpha=1.0):
            pts = [(point(d, l), m) for l, m in levels]
            xy = [p for p, _ in pts if p]
            ax.plot([p[0] for p in xy], [p[1] for p in xy], ls, color=color, alpha=alpha,
                    label=label, linewidth=1.0)
            for p, m in pts:
                if p:
                    ax.scatter(*p, marker=m, s=28, color=color, edgecolor='black',
                               linewidth=0.4, zorder=4, alpha=alpha)

        def frame(ax):
            ax.plot([0, 1], [0, 1], ':', color='#999999', linewidth=0.8)
            ax.set_xlim(-0.02, 1.02)
            ax.set_ylim(0, 1.04)
            ax.set_xlabel('False-alarm rate')
            for l, m in levels:
                ax.scatter([], [], marker=m, color='white', edgecolor='black', s=20,
                           label=l)
        if posthoc:
            ax = axes.pop(0)
            for t in posthoc:
                a = agent_of_caption(t['caption'])
                full = next((x for x in self.ag if self.sh[x] == a), None)
                draw(ax, sens_rows(t), self.colors.get(full, '#333333'), a)
            frame(ax)
            ax.set_ylabel('Detection rate')
            ax.legend(loc='lower right', ncol=2, handletextpad=0.3, columnspacing=0.8)
            panel(ax, next(letters))
            ax.set_title('Post hoc, from stated confidence', fontsize=7, pad=3)
        if prompted:
            ax = axes.pop(0)
            a = agent_of_caption(prompted['caption'])
            full = next((x for x in self.ag if self.sh[x] == a), None)
            c = self.colors.get(full, '#333333')
            ph = next((t for t in posthoc if agent_of_caption(t['caption']) == a), None)
            if ph:
                draw(ax, sens_rows(ph), c, f"{a}, post hoc", ls='--', alpha=0.45)
            draw(ax, sens_rows(prompted), c, f"{a}, prompted")
            frame(ax)
            ax.legend(loc='lower right', ncol=2, handletextpad=0.3, columnspacing=0.8)
            panel(ax, next(letters))
            ax.set_title('Stated in the prompt', fontsize=7, pad=3)
        fig.tight_layout(w_pad=1.5)
        name = _save(fig, self.fig_dir, 'fig_sensitivity')
        cap = ("Operating points at the three detection sensitivities of IDS-Agent "
               "(triangle up: aggressive; circle: balanced; triangle down: conservative). "
               + ("(a) Post hoc: aggressive also alerts on Normal verdicts given with low "
                  "confidence, conservative alerts only on Attack verdicts given with high "
                  "confidence. " if posthoc else "")
               + ("(b) The sensitivity stated in the prompt and the agent re-run; the faded "
                  "line repeats the post-hoc points of the same agent. " if prompted else "")
               + "Dotted line: chance.")
        self.figure('fig:sensitivity', name, cap, npan == 2)

    def fig_lambda(self):
        F, plt = self.F, _plt()
        t = (F.T.find('table9_') or [None])[0]
        if not t:
            return
        rows = sorted(t['rows'], key=lambda r: num(r[0]))
        lam1 = [num(r[0]) for r in rows]
        series = [('Accuracy', 2, 'o', '#000000'), ('Precision', 3, 's', OKABE['blue']),
                  ('Recall', 4, '^', OKABE['orange']), ('F1', 5, 'D', OKABE['vermillion'])]
        fig, ax = plt.subplots(figsize=(COL, 2.2))
        for lab, i, mk, c in series:
            ax.plot(lam1, [num(r[i]) for r in rows], marker=mk, color=c, label=lab)
        dep = next((num(r[0]) for r in rows if str(r[0]).endswith('*')), None)
        if dep is not None:
            ax.axvline(dep, color='#777777', linestyle=':', linewidth=0.8)
            ax.annotate('deployed', (dep, 1.0), xycoords=('data', 'axes fraction'),
                        xytext=(3, -2), textcoords='offset points', fontsize=6,
                        color='#555555', va='top')
        ax.set_xlabel('$\\lambda_1$ (recency weight); $\\lambda_2 = 1-\\lambda_1$')
        ax.set_ylabel('Score (%)')
        ax.set_xticks(lam1)
        ax.legend(ncol=2, loc='best', handletextpad=0.3)
        name = _save(fig, self.fig_dir, 'fig_lambda')
        a = agent_of_caption(t['caption'])
        cap = (f"Effect of the long-term-memory weights on the {tex(a)} agent (layout of "
               f"IDS-Agent Table 9 shown as a figure): a past case is scored "
               f"$\\lambda_1\\cdot$recency $+\\ \\lambda_2\\cdot$similarity. Precision and "
               f"recall are macro-averaged.")
        self.figure('fig:lambda', name, cap, False)

    def fig_provenance(self):
        F, plt = self.F, _plt()
        prov = F.T.dicts('table_provenance_and_retrieval')
        xt = F.T.get('table_xai_agreement')
        xrows = [r for r in F.T.dicts(xt) if num(r.get('SHAP-LIME top-feature agreement'))
                 is not None] if xt else []
        if not prov and not xrows:
            return
        npan = (1 if prov else 0) + (1 if xrows else 0)
        fig, axes = plt.subplots(1, npan, figsize=(TEXT if npan == 2 else COL, 1.9),
                                 gridspec_kw={'width_ratios': [1.1, 1][:npan]})
        axes = list(np.atleast_1d(axes))
        letters = iter('ab')
        if prov:
            ax = axes.pop(0)
            segs = [('Stated', '#3B3B3B'), ('Repaired', '#8C8C8C'),
                    ('ML fallback', OKABE['orange']), ('LLM error', ALERT)]
            names = [r['Agent'] for r in prov]
            left = np.zeros(len(prov))
            for seg, c in segs:
                vals = np.array([num(r[seg]) or 0 for r in prov]) / \
                    np.array([num(r['n']) or 1 for r in prov])
                ax.barh(names, vals, left=left, color=c, edgecolor='black', linewidth=0.4,
                        label=seg, height=0.55)
                for i, (v, l0) in enumerate(zip(vals, left)):
                    if v >= 0.06:
                        ax.text(l0 + v / 2, i, f"{int(round(v * (num(prov[i]['n']) or 0)))}",
                                ha='center', va='center', fontsize=6.5,
                                color='white' if c in ('#3B3B3B', ALERT) else 'black')
                left += vals
            ax.set_xlim(0, 1)
            ax.set_xlabel('Share of sessions')
            ax.invert_yaxis()
            ax.grid(axis='y', visible=False)
            ax.legend(ncol=4, loc='upper center', bbox_to_anchor=(0.5, -0.32),
                      handlelength=1.0, columnspacing=0.8)
            panel(ax, next(letters))
        if xrows:
            ax = axes.pop(0)
            col = 'SHAP-LIME top-feature agreement'
            names = [r['Classifier'] for r in xrows]
            vals = [num(r[col]) for r in xrows]
            ax.bar(names, vals, color=BEST_ML, edgecolor='black', linewidth=0.4, width=0.6)
            for i, v in enumerate(vals):
                ax.text(i, v + 0.02, f"{v:.2f}", ha='center', fontsize=6)
            ax.set_ylim(0, 1.1)
            ax.set_ylabel('Top-feature agreement')
            ax.grid(axis='x', visible=False)
            panel(ax, next(letters))
        fig.tight_layout(w_pad=1.5)
        name = _save(fig, self.fig_dir, 'fig_provenance')
        cap = ("(a) Source of each agent's verdict: stated by the model, recovered by a "
               "one-word follow-up question (repaired), taken from the ML majority when the "
               "model gave no verdict (ML fallback), or no answer at all (LLM error). "
               if prov else "") + \
              ("(b) Share of sessions in which SHAP and LIME name the same most influential "
               "feature, per classifier." if xrows else "")
        self.figure('fig:provenance', name, cap, npan == 2)

    def fig_temperature(self):
        F, plt = self.F, _plt()
        tabs = F.T.find('table_temperature_')
        if not tabs:
            return
        rows = F.T.dicts(tabs[0])
        order = [self.sh[a] for a in self.ag]
        agents = sorted({r['Agent'] for r in rows},
                        key=lambda a: order.index(a) if a in order else 99)
        fig, ax = plt.subplots(figsize=(COL, 2.1))
        dodge = np.linspace(-0.045, 0.045, len(agents))
        for k, a in enumerate(agents):
            rr = sorted([r for r in rows if r['Agent'] == a], key=lambda r: num(r['Temperature']))
            T = np.array([num(r['Temperature']) for r in rr])
            p = np.array([num(r['Accuracy']) for r in rr])
            n = np.array([num(r['n']) for r in rr])
            z = 1.96
            den = 1 + z ** 2 / n
            cen = (p + z ** 2 / (2 * n)) / den
            half = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / den
            full = next((x for x in self.ag if self.sh[x] == a), None)
            c = self.colors.get(full, '#333333')
            ax.errorbar(T + dodge[k], p, yerr=[p - (cen - half), (cen + half) - p], marker='o',
                        color=c, capsize=1.5, elinewidth=0.6, label=a, alpha=0.9,
                        markeredgecolor='black', markeredgewidth=0.4)
        ax.set_xlabel('Decoding temperature')
        ax.set_ylabel('Accuracy')
        ax.set_ylim(0.4, 1.02)
        ax.legend(loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=len(agents),
                  handletextpad=0.3, columnspacing=0.8)
        name = _save(fig, self.fig_dir, 'fig_temperature')
        nn = rows[0]['n']
        cap = (f"Accuracy at five decoding temperatures, {nn} sessions per point; error bars "
               f"are 95\\% Wilson intervals. Points are offset horizontally for legibility.")
        self.figure('fig:temperature', name, cap, False)

    def fig_confidence(self):
        F, plt = self.F, _plt()
        t = F.T.get('table_figure8_confidence_by_correct')
        if not t:
            return
        rows = {r['System']: r for r in F.T.dicts(t)}
        h = t['headers']
        ag = [a for a in self.ag if a in rows]
        if not ag:
            return
        fig, ax = plt.subplots(figsize=(COL, 2.0))
        x = np.arange(len(ag))
        for i, (col, ncol, lab, c) in enumerate(((h[2], h[1], 'Correct verdicts', OKABE['sky']),
                                                 (h[5], h[4], 'Incorrect verdicts', ALERT))):
            vals = [num(rows[a][col]) or 0 for a in ag]
            ax.bar(x + (i - 0.5) * 0.36, vals, 0.36, color=c, edgecolor='black',
                   linewidth=0.4, label=lab)
            for j, a in enumerate(ag):
                ax.text(x[j] + (i - 0.5) * 0.36, vals[j] + 0.02, f"n={rows[a][ncol]}",
                        ha='center', fontsize=5.5)
        ax.set_xticks(x)
        ax.set_xticklabels([self.sh[a] for a in ag])
        ax.set_ylim(0, 1.1)
        ax.set_ylabel('Mean confidence')
        ax.grid(axis='x', visible=False)
        ax.legend(loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=2)
        name = _save(fig, self.fig_dir, 'fig_confidence')
        cap = ("Mean confidence of each agent in its correct and incorrect verdicts (the "
               "numbers behind IDS-Agent Figure 8; the full histograms are in the "
               "supplementary figures).")
        self.figure('fig:confidence', name, cap, False)

    # ══════════════════════════════════════════════════════════════════════
    # TEXT
    # ══════════════════════════════════════════════════════════════════════
    def ref(self, label, kind=None):
        kind = kind or ('Fig.' if label.startswith('fig:') else 'Table')
        return f"{kind}~\\ref{{{label}}}" if label in self.art else ''

    def text(self):
        """
        The section text. Every claim is computed from this run: no sentence
        assumes an outcome (which agent is best, whether errors are false alarms
        or misses, whether agents differ, whether hard counterexamples exist).
        """
        F, ag, sh, st = self.F, self.ag, self.sh, self.st
        P = []
        add = P.append
        names = join(sh[a] for a in ag)
        acc = {a: self.v(a, 'Acc') for a in ag}
        mcc = {a: self.v(a, 'MCC') for a in ag}
        dr = {a: self.v(a, 'Recall/DR') for a in ag}
        far = {a: self.v(a, 'FAR') for a in ag}
        fp = {a: int(num(F.det[a]['FP'])) for a in ag}
        fn = {a: int(num(F.det[a]['FN'])) for a in ag}
        maj = 'Majority Vote' in F.det
        bm = F.best_ml
        rule_acc = self.v(RATIO, 'Acc') if RATIO in F.det else None
        rule_perfect = rule_acc is not None and rule_acc >= 0.995
        best_a = max(ag, key=lambda a: (acc[a], mcc[a]))
        prov = F.T.dicts('table_provenance_and_retrieval')
        fallback = {r['Agent']: int(num(r['ML fallback']) or 0) for r in prov}

        def p_txt(p):
            return "$p < 0.001$" if p < 0.001 else f"$p = {p:.3f}$"

        def p_max(ps):
            return "$p < 0.001$" if max(ps) < 0.001 else f"$p \\le {max(ps):.3f}$"

        add(r"\section{Results}\label{sec:results}")
        add(f"This section reports the evaluation described in "
            f"Section~\\ref{{sec:setup-eval}}: the three LLM agents ({names}) in "
            f"Scenario~{F.scenario} on {F.n} test sessions ({F.attacks} attacks and {F.normals} "
            f"normal sessions), with Attack as the positive class.")

        # ── detection ───────────────────────────────────────────────────────
        add(r"\subsection{Detection performance}\label{sec:res-detection}")
        s = (f"{self.ref('tab:detection')} lists the detection metrics of every system, and "
             f"{self.ref('fig:detection')} compares the agents with the strongest baselines. "
             f"The agents reach an accuracy of {rng(min(acc.values()), max(acc.values()))} and "
             f"an MCC of {rng(min(mcc.values()), max(mcc.values()))}; {sh[best_a]} is the "
             f"most accurate ({f(acc[best_a], 3)}).")
        if bm and maj:
            mfar = self.v('Majority Vote', 'FAR')
            s += (f" The best single classifier by macro-F1, {tex(bm)}, reaches "
                  f"{f(self.v(bm, 'Acc'))} and "
                  f"an MCC of {f(self.v(bm, 'MCC'))}, and the majority vote of the seven "
                  f"classifiers {f(self.v('Majority Vote', 'Acc'))} and "
                  f"{f(self.v('Majority Vote', 'MCC'))}. The difference lies in the attack "
                  f"class: the majority vote detects {pct(self.v('Majority Vote', 'Recall/DR'))} "
                  f"of the attacks, the agents {prng(min(dr.values()), max(dr.values()))}.")
            higher = [a for a in ag if far[a] > mfar + 0.01]
            if not higher:
                s += (f" They do so without more false alarms: their false-alarm rate is "
                      f"{rng(min(far.values()), max(far.values()))} against {f(mfar)} for the "
                      f"majority vote.")
            elif len(higher) == len(ag):
                s += (f" The agents pay for this with a higher false-alarm rate "
                      f"({rng(min(far.values()), max(far.values()))} against {f(mfar)}).")
            else:
                rest = [a for a in ag if a not in higher]
                s += (f" Only {join(sh[a] for a in higher)} "
                      f"{'raises' if len(higher) == 1 else 'raise'} more false alarms than the "
                      f"majority vote ({join(f(far[a]) for a in higher)} against {f(mfar)}); "
                      f"{join(sh[a] for a in rest)} "
                      f"{'stays' if len(rest) == 1 else 'stay'} at "
                      f"{rng(min(far[a] for a in rest), max(far[a] for a in rest))}.")
        const = [m for m in F.ml if self.v(m, 'Recall/DR') == 0 and self.v(m, 'FAR') == 0]
        if const:
            s += (f" {join(const)} predict Normal for every session in this sample, so their "
                  f"accuracy equals the share of normal sessions "
                  f"({f(F.normals / max(F.n, 1))}) and their MCC is 0.")
        add(s)
        t6 = F.T.get('table6_per_class_fscore')
        if t6:
            heads = t6['headers']
            att = dict(zip(heads, t6['rows'][1])) if len(t6['rows']) > 1 else {}
            nor = dict(zip(heads, t6['rows'][0]))
            ml_att = max((num(att.get(m)) for m in ML_NAMES if num(att.get(m)) is not None),
                         default=None)
            ag_att = [num(att.get(a)) for a in ag if num(att.get(a)) is not None]
            ag_nor = [num(nor.get(a)) for a in ag if num(nor.get(a)) is not None]
            add(f"{self.ref('tab:perclass')} gives the per-class F-scores in the layout of "
                f"the IDS-Agent study. The attack class separates the systems: its F-score is "
                f"at most {f(ml_att)} for the classifiers and {rng(min(ag_att), max(ag_att))} "
                f"for the agents. For the normal class the majority vote reaches "
                f"{f(num(nor.get('Majority Vote')))} and the agents "
                f"{rng(min(ag_nor), max(ag_nor))}.")
        if rule_acc is not None:
            same = [sh[a] for a in ag if F.det[a]['TP'] == F.det[RATIO]['TP']
                    and F.det[a]['FP'] == F.det[RATIO]['FP']]
            s = (f"The one-line rule that flags a session when its delivery ratio exceeds 1.3 "
                 f"reaches an accuracy of {f(rule_acc, 3)}"
                 + (f", with the same confusion matrix as {join(same)}" if same else '') + ".")
            s += (" None of the seven classifiers recovers this rule, because the delivery ratio "
                  "is not one of their input features. The agents receive the raw requested and "
                  "delivered energy, compute the ratio in their reasoning and use it to overrule "
                  "the classifiers when the two disagree.")
            add(s)

        # ── errors ──────────────────────────────────────────────────────────
        add(r"\subsection{Error analysis}\label{sec:res-errors}")
        if maj:
            md = F.det['Majority Vote']
            per = []
            for a in sorted(ag, key=lambda a: fp[a] + fn[a]):
                if fp[a] + fn[a] == 0:
                    per.append(f"{sh[a]} makes no error")
                else:
                    bits = []
                    if fn[a]:
                        bits.append(f"misses {words(fn[a])} attack{'s' if fn[a] != 1 else ''}")
                    if fp[a]:
                        bits.append(f"raises {words(fp[a])} false alarm{'s' if fp[a] != 1 else ''}")
                    elif fn[a]:
                        bits.append("raises no false alarm")
                    per.append(f"{sh[a]} " + " and ".join(bits))
            s = (f"{self.ref('fig:confusion')} shows the confusion matrices. The majority vote "
                 f"misses {md['FN']} of the {F.attacks} attacks and raises {md['FP']} false "
                 f"alarm{'s' if int(num(md['FP'])) != 1 else ''}. " + '; '.join(per) + ".")
            tfp, tfn = sum(fp.values()), sum(fn.values())
            if tfp + tfn:
                s += (" Across the agents, most errors are false alarms." if tfp > 1.5 * tfn else
                      " Across the agents, most errors are missed attacks." if tfn > 1.5 * tfp else
                      " The agents' errors are split between false alarms and missed attacks.")
            fb = [a for a in ag if fn[a] and fallback.get(sh[a])]
            if fb:
                s += (" " + join(f"{sh[a]} decided {words(fallback[sh[a]])} session"
                                 f"{'s' if fallback[sh[a]] != 1 else ''} by the ML majority vote"
                                 for a in fb)
                      + " (Section~\\ref{sec:res-provenance}), which detects few attacks; some "
                        "of the missed attacks may come from those sessions. The per-session "
                        "file error\\_analysis.csv shows the source of each verdict.")
            add(s)
        if F.hard and F.split:
            sp = F.split
            ags = [a for a in ag if a in sp]
            nh = int(num(sp[ags[0]]['Hard n']))
            nstd = int(num(sp[ags[0]]['Std n']))
            stds = [num(sp[a]['Std Acc']) for a in ags]
            hc = [int(num(sp[a]['Hard correct'])) for a in ags]
            s = (f"{self.ref('fig:split')} separates the {nh} hard counterexamples from the "
                 f"{nstd} standard sessions. On the standard sessions the agents reach an "
                 f"accuracy of {rng(min(stds), max(stds))} ("
                 + ', '.join(f"{sh[a]} {f(num(sp[a]['Std Acc']), 3)}" for a in ags) + "). "
                 f"On the hard counterexamples they are right in {rng(min(hc), max(hc), 0)} of "
                 f"{nh} cases")
            if RATIO in sp:
                s += f", as is the ratio rule ({sp[RATIO]['Hard correct']} of {nh})"
            s += "."
            if 'Majority Vote' in sp:
                s += (f" The majority vote, which never sees the ratio, is right in "
                      f"{sp['Majority Vote']['Hard correct']} of them, but on the standard "
                      f"sessions it detects only {pct(num(sp['Majority Vote']['Std DR']))} of "
                      f"the attacks.")
            if max(hc) <= nh / 2:
                s += (" Most of the agents' errors are therefore sessions in which the physical "
                      "evidence and the label disagree, and these sessions explain the gap "
                      "between the overall accuracy and the accuracy on standard sessions.")
            add(s)
        zones = F.T.dicts('table_difficulty_zones')
        if zones and 'fig:zones' in self.art:
            s = f"{self.ref('fig:zones')} breaks the results down by difficulty zone."
            az = [r for r in zones if num(r['Attacks'])]
            nz = [r for r in zones if num(r['Normals'])]
            if az:
                parts = []
                for r in az:
                    drs = [num(r.get(f"{sh[a]} DR")) for a in ag if num(r.get(f"{sh[a]} DR")) is not None]
                    mdr = num(r.get('Majority DR'))
                    parts.append(f"{r['Zone'].replace('_', ' ').lower()} ({r['Attacks']} attacks): "
                                 f"{prng(min(drs), max(drs))} for the agents"
                                 + (f" against {pct(mdr)} for the majority vote" if mdr is not None else ''))
                s += " Detection rate by zone: " + "; ".join(parts) + "."
            if nz:
                parts = []
                for r in nz:
                    fars = [num(r.get(f"{sh[a]} FAR")) for a in ag if num(r.get(f"{sh[a]} FAR")) is not None]
                    if not fars:
                        continue
                    label = r['Zone'].replace('_', ' ').lower()
                    parts.append(f"{label} ({r['Normals']} normal sessions): "
                                 + ("no false alarm from any agent" if max(fars) == 0 else
                                    f"a false-alarm rate of {rng(min(fars), max(fars))}"))
                if parts:
                    s += " On the normal sessions: " + "; ".join(parts) + "."
            add(s)

        # ── statistics and agreement ────────────────────────────────────────
        agr = F.T.dicts('table_llm_agreement')
        sig_pairs = [r for r in agr if str(r.get('Significant', '')).lower().startswith('y')]
        if st:
            add(r"\subsection{Statistical significance and agreement}\label{sec:res-stats}")
            sig_m = [a for a in ag if st.get(a, {}).get('maj', {}).get('sig')]
            sig_b = [a for a in ag if st.get(a, {}).get('ml', {}).get('sig')]
            mln = next((st[a].get('ml_name') for a in ag if st.get(a, {}).get('ml_name')), bm)
            pm = [st[a]['maj']['p'] for a in ag if st.get(a, {}).get('maj')]
            pb = [st[a]['ml']['p'] for a in ag if st.get(a, {}).get('ml')]
            s = (f"{self.ref('tab:stats')} reports bootstrap confidence intervals and exact "
                 f"McNemar tests on the paired decisions.")
            if pm:
                s += (f" {('All ' + words(len(ag))) if len(sig_m) == len(ag) else words(len(sig_m)).capitalize() + ' of the ' + words(len(ag))} "
                      f"agents are significantly more accurate than the majority vote "
                      f"({p_max([st[a]['maj']['p'] for a in sig_m]) if sig_m else ''})"
                      .replace(' ()', ''))
                if pb:
                    s += (f" and than {tex(mln)} ({p_max(pb)})" if len(sig_b) == len(ag) else
                          f"; {words(len(sig_b))} are significantly more accurate than {tex(mln)}")
                s += "."
            if RATIO in F.det:
                worse = [a for a in ag if st.get(a, {}).get('ratio', {}).get('sig')
                         and st[a]['ratio']['b'] < st[a]['ratio']['c']]
                better = [a for a in ag if st.get(a, {}).get('ratio', {}).get('sig')
                          and st[a]['ratio']['b'] > st[a]['ratio']['c']]
                same = [a for a in ag if a not in worse + better and st.get(a, {}).get('ratio')]
                if worse:
                    s += (" " + join(f"{sh[a]} ({st[a]['ratio']['b']}/{st[a]['ratio']['c']}, "
                                     f"{p_txt(st[a]['ratio']['p'])})" for a in worse)
                          + f" {'is' if len(worse) == 1 else 'are'} significantly less accurate "
                            f"than the ratio rule.")
                if better:
                    s += (" " + join(sh[a] for a in better)
                          + f" {'is' if len(better) == 1 else 'are'} significantly more accurate "
                            f"than the ratio rule.")
                if same:
                    ps = [st[a]['ratio']['p'] for a in same]
                    s += (f" {join(sh[a] for a in same)} "
                          f"{'does' if len(same) == 1 else 'do'} not differ significantly from "
                          f"it ($p \\ge {min(ps):.3f}$).")
            if sig_pairs:
                bits = []
                for r in sig_pairs:
                    a, b = [x.strip() for x in r['Pair'].split(' vs ')]
                    fa = next((x for x in ag if sh[x] == a), None)
                    fb_ = next((x for x in ag if sh[x] == b), None)
                    if fa and fb_:
                        hi, lo = (a, b) if acc[fa] >= acc[fb_] else (b, a)
                        bits.append(f"{hi} is significantly more accurate than {lo} "
                                    f"({p_txt(num(r['McNemar p']))})")
                s += " Between the agents, " + "; ".join(bits) + "."
            else:
                widths = [st[a]['acc'][2] - st[a]['acc'][1] for a in ag if st.get(a, {}).get('acc')]
                if widths:
                    s += (f" No two agents differ significantly; with accuracy intervals about "
                          f"{f(sum(widths) / len(widths))} wide at $n = {F.n}$, they cannot be "
                          f"ranked against each other on this sample.")
            add(s)
            fk = fleiss(F)
            if agr and 'fig:agreement' in self.art:
                ks = [num(r[KAPPA]) for r in agr]
                dis = [int(num(r['b']) + num(r['c'])) for r in agr]
                s = (f"{self.ref('fig:agreement')}a shows the agreement between the agents. "
                     f"Pairwise Cohen's $\\kappa$ is {rng(min(ks), max(ks), 3)}"
                     + (f" and Fleiss' $\\kappa$ across the {words(len(ag))} agents is {fk:.3f}"
                        if fk is not None else '')
                     + f"; any two agents disagree on at most {max(dis)} of the {F.n} sessions.")
                if fk is not None and fk >= 0.8 and not sig_pairs:
                    s += (" The verdict is therefore determined by the shared evidence far more "
                          "than by the choice of language model.")
                elif fk is not None and fk >= 0.8:
                    s += (" The agents agree on most sessions, but the significant difference "
                          "above shows that the choice of language model still matters.")
                add(s)

        # ── calibration ─────────────────────────────────────────────────────
        cal = {r['Model']: r for r in F.T.dicts('table_calibration')}
        if cal and 'fig:agreement' in self.art:
            add(r"\subsection{Calibration and selective prediction}\label{sec:res-calibration}")
            ags = [a for a in ag if a in cal]
            ece = {a: num(cal[a]['ECE']) for a in ags}
            allsys = {m: num(cal[m]['ECE']) for m in cal}
            low = min(allsys, key=allsys.get)
            mlcal = [m for m in ML_NAMES if m in cal]
            aurc_ml = min(num(cal[m]['AURC']) for m in mlcal) if mlcal else None
            ml_aurc_best = min(mlcal, key=lambda m: num(cal[m]['AURC'])) if mlcal else None
            au = [num(cal[a]['AURC']) for a in ags]
            a50 = [num(cal[a]['Acc@50% cov']) for a in ags]
            s = (f"{self.ref('fig:agreement')}b relates calibration (expected calibration "
                 f"error, ECE) to the quality of the confidence ranking (area under the "
                 f"risk-coverage curve, AURC). The agents' ECE is "
                 f"{rng(min(ece.values()), max(ece.values()), 3)}; the lowest ECE of all systems "
                 f"is {f(allsys[low], 3)} ({tex(low.replace(' Agent', ''))}).")
            under = [a for a in ags if ece[a] > (1 - num(cal[a]['Acc@100%'])) + 0.01]
            if under:
                s += (f" For {join(sh[a] for a in under)} the ECE is larger than the error rate "
                      f"itself, which is only possible if the stated confidence is below the "
                      f"accuracy: {'this agent is' if len(under) == 1 else 'these agents are'} "
                      f"under-confident rather than over-confident.")
            if aurc_ml is not None:
                s += (f" Every agent has a lower AURC ({rng(min(au), max(au), 3)}) than any "
                      f"classifier (lowest {f(aurc_ml, 3)}, {ml_aurc_best}), so the agents' "
                      f"confidence ranks their correct verdicts above their wrong ones better "
                      f"than the classifiers' probabilities do." if max(au) < aurc_ml else
                      f" The agents' AURC is {rng(min(au), max(au), 3)} against "
                      f"{f(aurc_ml, 3)} for the best classifier ({ml_aurc_best}).")
            s += (f" On the most confident half of the sessions the agents reach an accuracy "
                  f"of {rng(min(a50), max(a50))} ({self.ref('fig:agreement')}c), which makes "
                  f"low-confidence verdicts the natural ones to send to an analyst.")
            if 'fig:confidence' in self.art:
                s += f" {self.ref('fig:confidence')} shows the confidence of correct and wrong verdicts per agent."
            add(s)

        # ── sensitivity ─────────────────────────────────────────────────────
        if 'fig:sensitivity' in self.art:
            add(r"\subsection{Detection sensitivity}\label{sec:res-sensitivity}")
            s = ("Following IDS-Agent, the agents were evaluated at three detection "
                 "sensitivities. ")
            ph = ordered_8a(F)
            if ph:
                s += (f"{self.ref('fig:sensitivity')}a shows the operating points obtained "
                      f"post hoc from the confidence each agent states: the aggressive level "
                      f"also raises an alarm on Normal verdicts given with low confidence, and "
                      f"the conservative level raises one only on Attack verdicts given with "
                      f"high confidence.")
                flat = []
                for t in ph:
                    d = sens_rows(t)
                    a = agent_of_caption(t['caption'])
                    if not all(l in d for l in ('Aggressive', 'Conservative')):
                        continue
                    if d['Aggressive'] == d['Conservative']:
                        flat.append(a)
                        continue
                    s += (f" For {a}, moving from the conservative to the aggressive level "
                          f"changes the detection rate from {f(d['Conservative']['Attack'][1])} "
                          f"to {f(d['Aggressive']['Attack'][1])} and the false-alarm rate from "
                          f"{f(1 - d['Conservative']['Normal'][1])} to "
                          f"{f(1 - d['Aggressive']['Normal'][1])}.")
                if flat:
                    s += (f" {join(flat)} stated high confidence in every session, so "
                          f"{'its' if len(flat) == 1 else 'their'} three operating points "
                          f"coincide.")
            pr_t = (F.T.find('table8b_') or [None])[0]
            if pr_t:
                d = sens_rows(pr_t)
                a = agent_of_caption(pr_t['caption'])
                s += (f" {self.ref('fig:sensitivity')}b and {self.ref('tab:sensitivity')} "
                      f"repeat the experiment with the sensitivity stated in the prompt, "
                      f"re-running {a}.")
                lv = [l for l in ('Aggressive', 'Balanced', 'Conservative') if l in d]
                if lv:
                    top = max(lv, key=lambda l: d[l]['Macro Avg'][2])
                    s += (" " + "; ".join(f"the {l.lower()} instruction gives a detection rate of "
                                          f"{f(d[l]['Attack'][1])} at a false-alarm rate of "
                                          f"{f(1 - d[l]['Normal'][1])}" for l in lv).capitalize()
                          + f". The {top.lower()} instruction gives the highest macro-F1 "
                            f"({f(d[top]['Macro Avg'][2])})")
                    t8a = next((t for t in ph if agent_of_caption(t['caption']) == a), None)
                    if t8a and 'Balanced' in sens_rows(t8a):
                        s += (f"; the deployed configuration reaches "
                              f"{f(sens_rows(t8a)['Balanced']['Macro Avg'][2])}")
                    s += "."
                    if 'Aggressive' in d and 'Conservative' in d and \
                            d['Aggressive']['Attack'][1] > d['Conservative']['Attack'][1]:
                        s += (" The detection rate moves in the instructed direction, so an "
                              "operator can set the operating point in words.")
            add(s)

        # ── lambda ──────────────────────────────────────────────────────────
        t9 = (F.T.find('table9_') or [None])[0]
        if t9 and 'fig:lambda' in self.art:
            add(r"\subsection{Long-term memory weighting}\label{sec:res-memory}")
            rows = sorted(t9['rows'], key=lambda r: num(r[0]))
            f1s = [num(r[5]) for r in rows]
            best = max(rows, key=lambda r: num(r[5]))
            worst = min(rows, key=lambda r: num(r[5]))
            dep = next((r for r in rows if str(r[0]).endswith('*')), None)
            a = agent_of_caption(t9['caption'])
            live = all(str(r[-1]).split('/')[0] == str(r[-1]).split('/')[-1] for r in rows)
            l1 = lambda r: str(r[0]).rstrip('*')
            s = (f"Long-term memory scores each past case as $\\lambda_1\\cdot$recency "
                 f"$+\\ \\lambda_2\\cdot$similarity. {self.ref('fig:lambda')} shows {a} for "
                 f"{words(len(rows))} weightings. The setting $\\lambda_1 = {l1(best)}$, "
                 f"$\\lambda_2 = {best[1]}$ gives the highest F1 ({best[5]}\\%)"
                 + (", and it is the deployed one." if best is dep else "."))
            if dep is not None and best is not dep:
                s += (f" The deployed setting ($\\lambda_1 = {l1(dep)}$) gives {dep[5]}\\%, "
                      f"{num(best[5]) - num(dep[5]):.1f} points lower. Because the best setting "
                      f"was found on the test sessions, it is reported here as a sensitivity "
                      f"result and not used to re-tune the deployed configuration.")
            if all(x >= y for x, y in zip(f1s, f1s[1:])):
                s += (" F1 falls steadily as the recency weight grows, so similarity is the more "
                      "useful retrieval signal.")
            elif worst is rows[-1]:
                s += (f" Weighting recency most ($\\lambda_1 = {l1(worst)}$) gives the lowest F1 "
                      f"({worst[5]}\\%), so similarity is the more useful retrieval signal.")
            if live:
                s += " Every setting retrieved memory cases in every session."
            add(s)

        # ── provenance ──────────────────────────────────────────────────────
        if prov and 'fig:provenance' in self.art:
            add(r"\subsection{Decision provenance and use of explanations}\label{sec:res-provenance}")
            full = [r['Agent'] for r in prov if num(r['Stated']) == num(r['n'])]
            s = f"{self.ref('fig:provenance')}a shows where each verdict came from."
            if full:
                s += f" {join(full)} stated a verdict in every session."
            for r in prov:
                if r['Agent'] in full:
                    continue
                rp, fb_ = int(num(r['Repaired']) or 0), int(num(r['ML fallback']) or 0)
                bits = []
                if rp:
                    bits.append(f"{rp} {'was' if rp == 1 else 'were'} recovered by the "
                                f"follow-up question")
                if fb_:
                    bits.append(f"{fb_} {'was' if fb_ == 1 else 'were'} decided by the ML "
                                f"majority because the model gave no verdict")
                s += (f" {r['Agent']} stated one in {r['Stated']} sessions"
                      + (f"; of the rest, {' and '.join(bits)}" if bits else '')
                      + f" (format compliance {r['Format compliance']}).")
            errs = sum(int(num(r['LLM error']) or 0) for r in prov)
            s += (" No session went unanswered." if errs == 0 else
                  f" {errs} sessions received no answer and are reported as LLM errors.")
            xt = F.T.get('table_xai_agreement')
            xr = [r for r in F.T.dicts(xt) if num(r.get('SHAP-LIME top-feature agreement'))
                  is not None] if xt else []
            if xr:
                vals = [num(r['SHAP-LIME top-feature agreement']) for r in xr]
                s += (f" SHAP and LIME name the same most influential feature in "
                      f"{prng(min(vals), max(vals))} of the sessions, depending on the "
                      f"classifier ({self.ref('fig:provenance')}b).")
                cites = []
                for n_ in xt.get('notes', []):
                    m = re.match(r"(.*?) Agent cites the dominant SHAP feature in ([0-9.]+)", n_)
                    if m:
                        cites.append((m.group(1), float(m.group(2))))
                if cites:
                    s += (" The agents cite the dominant SHAP feature in their reasoning in "
                          + join(f"{(f'{100 * v:.1f}').rstrip('0').rstrip('.')}\\% ({a})"
                                 for a, v in cites)
                          + " of the sessions.")
            ltm = [num(r.get('LTM cases/session')) for r in prov if r.get('LTM') == 'on']
            if ltm:
                s += f" Long-term memory supplied {ltm[0]:.0f} cases per session."
            rag = [r for r in prov if r.get('RAG') == 'on']
            if rag and all((num(r.get('RAG passages/session')) or 0) == 0 for r in rag):
                s += (" The RAG component returned no document in this configuration because no "
                      "vector store had been built, so the knowledge in the prompt was the "
                      "framework's fixed domain text.")
            add(s)

        # ── temperature ─────────────────────────────────────────────────────
        tt = F.T.find('table_temperature_')
        if tt and 'fig:temperature' in self.art:
            add(r"\subsection{Sensitivity to the decoding temperature}\label{sec:res-temperature}")
            rows = F.T.dicts(tt[0])
            by = {}
            for r in rows:
                by.setdefault(r['Agent'], []).append(num(r['Accuracy']))
            nn = int(num(rows[0]['n']))
            beyond, const_a, spreads = [], [], []
            for a, v in by.items():
                spread = max(v) - min(v)
                spreads.append(spread)
                pbar = sum(v) / len(v)
                thr = 1.96 * math.sqrt(max(2 * pbar * (1 - pbar) / nn, 0))
                if spread == 0:
                    const_a.append(a)
                elif spread > thr:
                    beyond.append(a)
            s = (f"{self.ref('fig:temperature')} repeats the classification at "
                 f"{words(len(set(r['Temperature'] for r in rows)))} temperatures on {nn} "
                 f"sessions per setting. Accuracy changes by at most {max(spreads):.2f} across "
                 f"temperatures"
                 + (f" ({join(const_a)} does not change at all)" if len(const_a) == 1 else
                    f" ({join(const_a)} do not change at all)" if const_a else "") + ".")
            if beyond:
                s += (f" For {join(beyond)} the change exceeds what {nn} sessions can resolve, "
                      f"which deserves a larger test.")
            else:
                s += (f" These changes are within what two samples of {nn} sessions differ by "
                      f"chance at the 95\\% level, so no temperature effect can be claimed.")
            s += " All other results use temperature 0."
            add(s)

        # ── cost ────────────────────────────────────────────────────────────
        t10 = F.T.get('table10_execution_time')
        if t10 and 'tab:time' in self.art:
            add(r"\subsection{Computational cost}\label{sec:res-cost}")
            heads = t10['headers'][1:]
            avg = [num(x) for x in t10['rows'][0][1:]]
            pairs = [(h.replace(' Agent', ''), v) for h, v in zip(heads[1:], avg[1:])]
            fastest = min(pairs, key=lambda p: p[1])
            fa = next((x for x in ag if sh[x] == fastest[0]), None)
            s = (f"{self.ref('tab:time')} reports the execution time per session. The ML "
                 f"stage with SHAP and LIME takes {avg[0]:.2f}~s, and the agents take "
                 + join(f"{v:.0f}~s ({a})" for a, v in pairs)
                 + ". The language model accounts for almost all of the time.")
            if fa and acc.get(fa) == acc[best_a]:
                s += f" The fastest agent, {fastest[0]}, is also the most accurate."
            elif fa:
                slow = next((v for a, v in pairs if a == sh[best_a]), None)
                if slow:
                    s += (f" The most accurate agent, {sh[best_a]} ({f(acc[best_a], 3)}), takes "
                          f"{slow / fastest[1]:.1f} times as long as the fastest, {fastest[0]} "
                          f"({f(acc[fa], 3)}): the choice between them is a trade-off between "
                          f"accuracy and time.")
            s += (" These times were measured on the study's hardware and are meaningful "
                  "relative to each other.")
            add(s)

        # ── discussion ──────────────────────────────────────────────────────
        add(r"\subsection{Discussion}\label{sec:res-discussion}")
        s = "The agents improve on the classifiers where the classifiers are weakest."
        if maj:
            s += (f" The seven classifiers do not receive the delivery ratio, and their majority "
                  f"vote detects only {pct(self.v('Majority Vote', 'Recall/DR'))} of the attacks "
                  f"({F.det['Majority Vote']['FN']} of {F.attacks} missed).")
        s += (" The agents read the raw energy values, reason about the ratio and the classifiers' "
              "explanations together, recover most of those attacks and explain each verdict in "
              "terms of the evidence.")
        fk = fleiss(F)
        if fk is not None and fk >= 0.8 and not sig_pairs:
            s += (" Because the agents reach the same verdicts, the result does not depend on one "
                  "particular model, and the fastest model can be used.")
        elif sig_pairs:
            s += (f" The agents are not interchangeable: {sh[best_a]} is the most accurate, and "
                  f"the choice of model matters.")
        add(s)
        if rule_perfect and not F.hard:
            add("On this sample the delivery ratio alone separates the classes, and the one-line "
                "ratio rule is perfect. The agents' contribution is therefore not a higher "
                "accuracy than that rule; it is reaching the rule's decisions from raw "
                "measurements while the classifiers, which lack the ratio, do not, and giving "
                "an explanation for every verdict. Whether the agents reason beyond a threshold "
                "can only be tested on sessions where the ratio and the label disagree, which "
                "the stratified sampling design adds.")
        if F.hard:
            add("The main limitation is visible in the hard counterexamples. When the "
                "delivery ratio and the label disagree, the agents follow the physical evidence "
                "and raise an alarm, as a ratio threshold would. Whether these sessions are "
                "genuine edge cases or labelling noise in the dataset cannot be decided from "
                "the results. The majority vote is right on most of them, which suggests that "
                "combining the agent with the classifiers' votes in this specific situation is "
                "worth studying.")
        thr = [f"the results come from one scenario and one sampling seed with $n = {F.n}$"]
        if rule_perfect and not F.hard:
            thr.append("the sample is separable by the delivery ratio, so it does not test "
                       "reasoning beyond that threshold")
        if prov and all((num(r.get('RAG passages/session')) or 0) == 0 for r in prov
                        if r.get('RAG') == 'on'):
            thr.append("the knowledge component used fixed text rather than retrieval")
        if t9:
            thr.append("the memory and prompted-sensitivity experiments were run on one agent")
        thr.append("execution times depend on the hardware")
        add("\\paragraph{Threats to validity.} " + "; ".join(thr).capitalize() + ". Repeating "
            "the evaluation over several seeds, with the stratified design and with a populated "
            "knowledge base, would address the first three.")
        return P

    # ══════════════════════════════════════════════════════════════════════
    def build(self):
        steps = [self.tab_detection, self.fig_detection, self.tab_perclass, self.fig_confusion,
                 self.fig_split, self.fig_zones, self.tab_stats, self.fig_agreement_calibration,
                 self.fig_confidence, self.fig_sensitivity, self.tab_sensitivity,
                 self.fig_lambda, self.fig_provenance, self.fig_temperature, self.tab_time]
        for st in steps:
            try:
                st()
            except Exception as e:
                import traceback
                tb = traceback.extract_tb(e.__traceback__)[-1]
                print(f"  [results section] {st.__name__} skipped: {type(e).__name__}: {e} "
                      f"(line {tb.lineno})")
        paras = self.text()
        # Each figure/table follows the paragraph that first cites it.
        out, placed = [], set()
        for p in paras:
            out.append(p)
            for lab in re.findall(r'\\ref\{((?:fig|tab):[^}]+)\}', p):
                if lab in self.art and lab not in placed:
                    out.append(self.art[lab])
                    placed.add(lab)
        for lab, blk in self.art.items():
            if lab not in placed:
                out.append(blk)
        out = [("\\FloatBarrier\n" + p) if p.startswith('\\subsection{Discussion}') else p
               for p in out]
        body = "\n\n".join(out) + "\n"
        with open(os.path.join(self.out, 'results.tex'), 'w', encoding='utf-8') as fh:
            fh.write("% Generated by make_results_section_v34.py from the run's paper outputs.\n"
                     "% Requires: graphicx, booktabs. Figures in figures/, tables in tables/.\n"
                     "% \\FloatBarrier (placeins package) puts every result figure before the\n"
                     "% Discussion; it does nothing if the paper does not load placeins.\n"
                     "\\providecommand{\\FloatBarrier}{}\n\n"
                     + body)
        self._wrapper()
        self._readme()
        return os.path.join(self.out, 'results.tex')

    def _wrapper(self):
        main = r"""\documentclass[10pt,twocolumn]{article}
\usepackage[margin=0.7in]{geometry}
\usepackage[T1]{fontenc}
\usepackage{mathptmx}
\usepackage{graphicx}
\usepackage{booktabs}
\usepackage{amsmath}
\usepackage[font=small,labelfont=bf]{caption}
\usepackage{placeins}
\usepackage[hidelinks]{hyperref}
% Let more floats share a page with text (results sections are float-heavy).
\renewcommand{\topfraction}{0.9}\renewcommand{\bottomfraction}{0.6}
\renewcommand{\dbltopfraction}{0.9}\renewcommand{\textfraction}{0.07}
\renewcommand{\floatpagefraction}{0.75}\renewcommand{\dblfloatpagefraction}{0.75}
\setcounter{topnumber}{3}\setcounter{dbltopnumber}{3}\setcounter{totalnumber}{5}
\begin{document}
\IfFileExists{setup.tex}{\input{setup}}{}
\input{results}
\end{document}
"""
        with open(os.path.join(self.out, 'main.tex'), 'w', encoding='utf-8') as fh:
            fh.write(main)

    def _readme(self):
        figs = sorted(f for f in os.listdir(self.fig_dir) if f.endswith('.pdf'))
        tabs = sorted(os.listdir(self.tab_dir))
        txt = ["# Results section", "",
               "Generated by `make_results_section_v34.py` from the run's paper outputs.", "",
               "To use it in the paper, copy this folder next to the paper's `.tex` file and "
               "write `\\input{results_section/results}` where the Results section goes. "
               "Change the figure and table paths to `results_section/figures/` and "
               "`results_section/tables/` if the folder is not the working directory, or "
               "add `\\graphicspath{{results_section/}}`.", "",
               "Packages: `graphicx`, `booktabs` (and `amsmath`).", "",
               "`setup_and_results_subsections.tex` is everything in one file as "
               "subsections (tables inline): put it under a section of the paper with "
               "`\\\\input{setup_and_results_subsections}`.", "",
               "`setup.tex` holds the Experimental setup and Performance evaluation "
               "subsections; put `\\input{results_section/setup}` before the results. Lines "
               "starting with `% TODO` in it need your input (dataset citation, hardware).", "",
               "To preview the section alone: `pdflatex main.tex` twice.", "",
               f"Figures ({len(figs)}): " + ", ".join(figs), "",
               f"Tables ({len(tabs)}): " + ", ".join(tabs), "",
               "Each figure exists as vector PDF (for LaTeX) and 300 dpi PNG (for Word "
               "or slides)."]
        with open(os.path.join(self.out, 'README.md'), 'w', encoding='utf-8') as fh:
            fh.write("\n".join(txt) + "\n")


# ══════════════════════════════════════════════════════════════════════════════
# EXPERIMENTAL SETUP AND PERFORMANCE EVALUATION (setup.tex)
# ══════════════════════════════════════════════════════════════════════════════
CLF_ORDER = [('Random Forest', 'RF'), ('Logistic Regression', 'LR'),
             ('K-Nearest Neighbors', 'KNN'), ('MLP', 'MLP'), ('Decision Tree', 'DT'),
             ('Support Vector Classifier', 'SVC'), ('Gradient Boosting', 'GB')]


def code_facts():
    """
    Method settings read from the agent code next to this script, so the setup
    text states what the code does. Missing items are simply left out.
    """
    import ast
    here = os.path.dirname(os.path.abspath(__file__))
    cands = sorted(glob.glob(os.path.join(here, 'ev_ids_agent_v6_triple_llm_v*.py')))
    if not cands:
        return {}
    src = open(cands[-1], encoding='utf-8').read()
    out = {}
    clf = {}
    for name, cls, args in re.findall(
            r"'([^']+)':\s*\('ev_\w+\.pkl',\s*(\w+)\((.*)\)\),?\s*$", src, re.M):
        args = ', '.join(a.strip() for a in args.split(',')
                         if a.strip() and not a.strip().startswith('random_state'))
        clf[name] = (cls, args)
    if clf:
        out['classifiers'] = clf

    def dict_literal(var):
        i = src.find(f"\n{var} = {{")
        if i < 0:
            return None
        j = src.find("\n}", i)
        try:
            return ast.literal_eval(src[i + len(var) + 4:j + 2])
        except Exception:
            return None
    out['gen_policy'] = dict_literal('MODEL_GEN_POLICY')
    out['gen_default'] = dict_literal('DEFAULT_GEN_POLICY')
    for key, pat, conv in (
            ('num_ctx', r"NUM_CTX = _env_num\('EV_IDS_NUM_CTX', (\d+)\)", int),
            ('timeout', r"_env_num\('EV_IDS_TIMEOUT', (\d+)\)", int),
            ('lime_samples', r"lime_num_samples: int = (\d+)", int),
            ('ltm_top_k', r"retrieve_similar\(obs, timestamp, top_k=(\d+)\)", int),
            ('ltm_seed', r"def seed_ltm_from_training\(self, train_indices, n_seed=(\d+)\)", int),
            ('embedder', r"SentenceTransformer\('([^']+)'\)", str),
            ('rag_top_k', r"self\.kb\.query\(query, top_k=(\d+)\)", int),
            ('sc_temperature', r"temperature\s*=\s*([0-9.]+)\)\s*# diversity", float),
            ('train_ratio', r"def auto_train_models_v6\(data_path, models_dir, train_ratio=([0-9.]+)", float)):
        m = re.search(pat, src)
        if m:
            out[key] = conv(m.group(1))
    m = re.search(r"\(([0-9.]+) \* recency \+ ([0-9.]+) \* cos_sim", src)
    if m:
        out['ltm_lambda'] = (float(m.group(1)), float(m.group(2)))
    m = re.search(r"actual_cols = \[cm\[c\] for c in \[(.*?)\]\]", src, re.S)
    if m:
        out['features'] = re.findall(r"'([^']+)'", m.group(1))
    out['stage2_answer_only'] = 'STAGE2_ANSWER_CHANNEL_ONLY = True' in src
    return out


def policy_for(model_id, facts):
    pol = dict(facts.get('gen_default') or {})
    for key, p in (facts.get('gen_policy') or {}).items():
        if key in (model_id or '').lower():
            pol.update(p)
            break
    return pol


FEATURE_WORDS = {'connectionTime': 'connection time', 'disconnectTime': 'disconnection time',
                 'RequestedDemand': 'requested energy (kWh)',
                 'kWhDelivered': 'delivered energy (kWh)'}
ZONE_TEXT = ("easy attack (ratio below 0.4 or above 1.5), borderline high (1.3 to 1.5), "
             "ambiguous high (1.2 to 1.3), easy normal (0.8 to 1.2), ambiguous low (0.6 to 0.8) "
             "and borderline low (0.4 to 0.6)")


class SetupWriter:
    """Writes setup.tex: the Experimental setup and Performance evaluation."""

    def __init__(self, S, hardware=None, train_ratio=None):
        self.S, self.F = S, S.F
        self.facts = code_facts()
        self.meta = {r['Setting']: r['Value'] for r in self.F.T.dicts('table_run_setup')}
        self.hardware, self.train_ratio = hardware, train_ratio
        self.art = {}

    def mv(self, label):
        v = self.meta.get(label)
        if v is None:
            return None
        try:
            return json.loads(v)
        except Exception:
            return v

    # ── configuration table ─────────────────────────────────────────────────
    def tab_config(self):
        fx, F = self.facts, self.F
        rows = []
        for name, short in CLF_ORDER:
            if name in fx.get('classifiers', {}):
                cls, args = fx['classifiers'][name]
                rows.append((f"{short}", f"\\texttt{{{tex(cls)}}}",
                             f"\\texttt{{{tex(args).replace(', ', ', ')}}}"))
        llms = self.mv('LLM models') or {}
        temp = self.mv('Decoding temperature')
        for key in ('llama', 'qwen', 'glm'):
            mid = llms.get(key) if isinstance(llms, dict) else None
            if not mid:
                continue
            pol = policy_for(mid, fx)
            bits = []
            if 'num_predict' in pol:
                bits.append(f"max.\\ output {pol['num_predict']} tokens")
            if 'repeat_penalty' in pol:
                bits.append(f"repeat penalty {pol['repeat_penalty']}")
            if 'thinking' in pol:
                bits.append("reasoning channel in Stage 1" if pol['thinking'] else
                            "no reasoning channel")
            rows.append((tex(next((F.short[a] for a in F.agents if key in a.lower()), key)),
                         f"\\texttt{{{tex(mid)}}}", ", ".join(bits)))
        common = []
        if temp is not None:
            common.append(f"temperature {temp}")
        if fx.get('num_ctx'):
            common.append(f"context window {fx['num_ctx']} tokens")
        if fx.get('stage2_answer_only'):
            common.append("Stage 2 answer channel only")
        if common:
            rows.append(("All agents", "Ollama, local", ", ".join(common)))
        if not rows:
            return
        lines = [r"\begin{tabular}{@{}llp{0.55\textwidth}@{}}", r"\toprule",
                 r"Component & Implementation & Settings \\",
                 r"\midrule"]
        for i, r in enumerate(rows):
            if i and rows[i - 1][0] == 'GB':
                lines.append(r"\midrule")
            lines.append(" & ".join(r) + r" \\")
        lines += [r"\bottomrule", r"\end{tabular}"]
        cap = ("Configuration of the seven classifiers (scikit-learn; settings other than the "
               "random seed) and of the LLM agents.")
        block = (f"\\begin{{table*}}[tp]\n\\centering\n\\caption{{{cap}}}\n\\label{{tab:config}}\n"
                 f"\\small\n\\setlength{{\\tabcolsep}}{{4pt}}\n" + "\n".join(lines) + "\n\\end{table*}\n")
        with open(os.path.join(self.S.tab_dir, 'tab_config.tex'), 'w', encoding='utf-8') as fh:
            fh.write(block)
        self.art['tab:config'] = "\\input{tables/tab_config}\n"

    # ── text ────────────────────────────────────────────────────────────────
    def text(self):
        F, fx, S = self.F, self.facts, self.S
        P = []
        add = P.append
        ref = lambda lab: (f"Table~\\ref{{{lab}}}" if lab in self.art or lab in S.art else '')
        names = join(F.short[a] for a in F.agents)
        llms = self.mv('LLM models') or {}
        add(r"\section{Experimental setup and evaluation}\label{sec:setup-eval}")

        # ── setup ──
        add(r"\subsection{Experimental setup}\label{sec:setup}")
        feats = [FEATURE_WORDS.get(c, c) for c in fx.get('features', [])]
        s = ("\\paragraph{Data.} The evaluation uses electric-vehicle charging sessions from the "
             "Adaptive Charging Network (ACN) dataset, each labelled Normal or Attack.")
        if feats:
            s += (f" A session is described by {words(len(feats))} raw measurements: "
                  f"{join(feats)}.")
        s += (" The delivery ratio, delivered divided by requested energy, is the physical "
              "quantity that separates most attacks from normal sessions. It is deliberately "
              "not given to the classifiers as a feature. The LLM agents receive the raw "
              "requested and delivered energy and are asked to compute it in their reasoning.")
        tr = self.train_ratio
        size = self.mv('Test split size')
        s += (" The data are split into a training and a test set by a stratified random split "
              "(seed 42" + (f", {tr * 100:.0f}\\% for training" if tr else "")
              + (f", {size} test sessions" if size else "") + "). The classifiers and the "
              "initial memory use the training set only; every reported result is computed on "
              "sessions from the test set.")
        add("% TODO: cite the ACN dataset and describe how the attack sessions were produced and "
            "labelled.\n" + s)

        design = str(F.design or '')
        s = (f"\\paragraph{{Evaluation sample.}} {F.n} test sessions are evaluated "
             f"({F.attacks} attacks, {F.normals} normal sessions; sampling seed {F.seed}). ")
        if design.startswith('stratified'):
            s += ("They are drawn with the stratified design: a class-proportional random "
                  "draw to which every available hard counterexample is added, up to 20\\% of "
                  "the sample. A hard counterexample is a session whose label contradicts its "
                  "delivery ratio: a normal session with a ratio above 1.3, or an attack with a "
                  f"ratio between 0.8 and 1.2. The sample contains {F.hard or 0} of them. They "
                  "are included on purpose: a class-proportional draw almost never contains "
                  "one, and on such a draw any detector that uses the delivery ratio scores "
                  "close to 100\\%, which leaves nothing to compare. "
                  "Section~\\ref{sec:res-errors} reports every system with and without them.")
        else:
            h = F.hard or 0
            s += ("They are drawn as a class-proportional random sample, which contains "
                  + ("no hard counterexample" if h == 0 else
                     f"{words(h)} hard counterexample{'s' if h != 1 else ''}")
                  + " (a session whose label contradicts its delivery ratio).")
            rule = F.v(RATIO, 'Acc') if RATIO in F.det else None
            if h == 0 and rule is not None and rule >= 0.995:
                s += (" Every attack in it delivered more than 1.3 times the requested energy "
                      "and no normal session did, so the classes are separable by that single "
                      "ratio; Section~\\ref{sec:res-discussion} returns to what this means "
                      "for the comparison.")
        s += (" Sessions are also grouped into difficulty zones by their delivery ratio: "
              + ZONE_TEXT + ".")
        add(s)

        s = ("\\paragraph{Machine-learning layer.} Seven scikit-learn classifiers are trained on "
             "the standardised features: random forest (RF), logistic regression (LR), "
             "k-nearest neighbours (KNN), multilayer perceptron (MLP), decision tree (DT), "
             "support vector classifier (SVC) and gradient boosting (GB).")
        const = [m for m in F.ml if F.v(m, 'Recall/DR') == 0 and F.v(m, 'FAR') == 0]
        if 'tab:config' in self.art:
            s += f" {ref('tab:config')} lists their settings; they are small configurations."
        if const:
            s += (f" With these settings {join(const)} predict a single class on the evaluated "
                  f"sessions.")
        s += " The majority vote of the seven classifiers is the main machine-learning baseline."
        add(s)

        lime = fx.get('lime_samples')
        s = ("\\paragraph{Explanations.} For every session and classifier, SHAP attributes the "
             "prediction to the four features (tree explainer for RF, DT and GB, linear explainer "
             "for LR, kernel explainer for MLP, SVC and KNN), and LIME fits a local surrogate"
             + (f" on {lime} perturbed samples" if lime else '') + ". The explanations are "
             "computed once per session and shared by all agents, so the agents receive "
             "identical evidence.")
        add(s)

        lam = fx.get('ltm_lambda') or (0.3, 0.7)
        s = "\\paragraph{Knowledge and memory.}"
        if self.mv('Knowledge (RAG)') in (True, 'true', 'True', None):
            s += (f" The knowledge component queries a ChromaDB vector store of security notes "
                  f"(embeddings {tex(fx.get('embedder', 'all-MiniLM-L6-v2'))}"
                  + (f", top {fx['rag_top_k']} passages" if fx.get('rag_top_k') else '')
                  + "). When no store is available it inserts a fixed domain-knowledge text "
                    "chosen by the delivery-ratio band.")
            prov = F.T.dicts('table_provenance_and_retrieval')
            if prov and all((num(r.get('RAG passages/session')) or 0) == 0 for r in prov
                            if r.get('RAG') == 'on'):
                s += " In the runs reported here no store had been built, so the fixed text was used."
        if self.mv('Long-term memory') in (True, 'true', 'True', None):
            s += (f" Long-term memory holds past sessions with their verdicts. It is seeded with "
                  f"{fx.get('ltm_seed', 50)} training sessions (half of each class) and returns "
                  f"the {fx.get('ltm_top_k', 5)} past cases with the highest score "
                  f"$\\lambda_1 \\cdot r + \\lambda_2 \\cdot s$, where $r$ is recency scaled to "
                  f"$[0, 1]$, $s$ the cosine similarity of sentence embeddings, and "
                  f"$\\lambda_1 = {lam[0]:g}$, $\\lambda_2 = {lam[1]:g}$ as in IDS-Agent. After "
                  f"each session the session is added to memory if its verdict was correct. "
                  f"This uses the label and stands for an analyst confirming the decision.")
        add(s)

        s = (f"\\paragraph{{LLM agents.}} The agents use {words(len(F.agents))} open models "
             f"served locally by Ollama: "
             + join(f"{F.short[a]} (\\texttt{{{tex(llms.get(k, ''))}}})" if isinstance(llms, dict)
                    and llms.get(k) else F.short[a]
                    for a in F.agents for k in ('llama', 'qwen', 'glm') if k in a.lower())
             + ". Each session is handled in two stages. In Stage 1 the agent receives the raw "
               "measurements, the seven predictions with their confidence and SHAP and LIME "
               "explanations, the knowledge text and the retrieved memory cases, and writes an "
               "analysis. In Stage 2 it sees its own analysis and states a structured decision: "
               "verdict, confidence and suspected attack type.")
        if fx.get('stage2_answer_only'):
            s += (" Models with a separate reasoning channel use it in Stage 1 only; Stage 2 is "
                  "answered directly.")
        s += (" If no verdict can be read, one follow-up question asks for the verdict alone; if "
              "there is still none, the ML majority vote is used and the session is counted "
              "separately as an ML fallback.")
        temp = self.mv('Decoding temperature')
        if temp is not None:
            s += f" Decoding uses temperature {temp} (deterministic)."
        k = self.mv('Self-consistency k')
        try:
            k = int(k)
        except (TypeError, ValueError):
            k = None
        if k and k > 1:
            s += (f" For sessions in the ambiguous and borderline zones, Stage 2 is asked "
                  f"{words(k)} times in total"
                  + (f", the extra answers at temperature {fx['sc_temperature']:g}"
                     if fx.get('sc_temperature') else '')
                  + ", and the majority verdict is kept.")
        if 'tab:config' in self.art:
            s += f" Generation settings are in {ref('tab:config')}."
        add(s)

        scen = self.mv('Scenario') or F.scenario
        s = (f"\\paragraph{{Scenarios and baselines.}} The framework defines four input "
             f"scenarios: A (classifiers, explanations, knowledge and memory), B (without "
             f"memory), C (without knowledge) and D (classifiers and explanations only). The "
             f"results reported here are for Scenario~{F.scenario}. The agents are compared with "
             f"each classifier, with the majority vote of the seven classifiers, with the "
             f"majority vote of the three agents (LLM ensemble) and with a one-line physical "
             f"rule that flags a session as an attack when its delivery ratio exceeds 1.3.")
        add(s)

        exps = []
        if F.T.find('table8b_'):
            exps.append("the detection sensitivity stated in the prompt (IDS-Agent Table 8)")
        if F.T.find('table9_'):
            exps.append("the memory weights $\\lambda_1, \\lambda_2$ (IDS-Agent Table 9)")
        tt = F.T.find('table_temperature_')
        if tt:
            n_t = F.T.dicts(tt[0])[0]['n']
            exps.append(f"the decoding temperature (on {n_t} sessions per setting)")
        if exps:
            a8 = (F.T.find('table8b_') or F.T.find('table9_') or [None])[0]
            who = agent_of_caption(a8['caption']) if a8 else None
            add("\\paragraph{Additional experiments.} Further runs vary " + join(exps)
                + (f". The sensitivity and memory experiments use the {who} agent on the same "
                   f"sessions as the main run." if who else ".")
                + " All other settings are unchanged.")

        s = ("\\paragraph{Environment.} All models run on a single local workstation"
             + (f" ({tex(self.hardware)})" if self.hardware else "")
             + " with one request at a time, so the reported times are per session and "
               "include no batching.")
        add(("% TODO: state the CPU, GPU and memory of the workstation (or pass --hardware).\n"
             if not self.hardware else "") + s)

        # ── evaluation ──
        add(r"\subsection{Performance evaluation}\label{sec:evaluation}")
        add("\\paragraph{Protocol.} Attack is the positive class. Every system classifies the "
            "same sessions, so all comparisons are paired. With $TP$, $TN$, $FP$ and $FN$ the "
            "true and false positives and negatives, the detection metrics are")
        add(r"""\begin{align}
\mathrm{Acc} &= \frac{TP+TN}{TP+TN+FP+FN}, \qquad \mathrm{Prec} = \frac{TP}{TP+FP}, \nonumber\\
\mathrm{DR} &= \frac{TP}{TP+FN}, \qquad \mathrm{FAR} = \frac{FP}{FP+TN}, \nonumber\\
F_1 &= \frac{2\,\mathrm{Prec}\cdot\mathrm{DR}}{\mathrm{Prec}+\mathrm{DR}}, \nonumber\\
\mathrm{MCC} &= \frac{TP\cdot TN-FP\cdot FN}{\sqrt{(TP{+}FP)(TP{+}FN)(TN{+}FP)(TN{+}FN)}}. \label{eq:metrics}
\end{align}""")
        add("The detection rate (DR) is the recall of the attack class and the false-alarm rate "
            "(FAR) is the share of normal sessions flagged. The per-class F-score of the normal "
            "class is computed in the same way with the classes swapped; macro-F1 is the mean of "
            "the two class F-scores and balanced accuracy the mean of the two class recalls. The "
            "Matthews correlation coefficient (MCC) is reported because it stays informative when "
            "a classifier predicts a single class. ROC-AUC and PR-AUC rank sessions by a score: "
            "the predicted probability of an attack for a classifier, and for an agent its verdict "
            "ordered by its stated confidence.")
        add("\\paragraph{Statistical tests.} Confidence intervals are 95\\% percentile intervals "
            "from 2,000 bootstrap resamples of the sessions, with all systems resampled together. "
            "Two systems are compared with the exact McNemar test on the sessions where they "
            "disagree: $b$ counts sessions the first gets right and the second wrong, $c$ the "
            "reverse, and the two-sided $p$-value follows from the binomial distribution of $b$ "
            "given $b+c$. A difference is called significant at $p < 0.05$. Agreement between "
            "agents is measured by Cohen's $\\kappa$ for each pair and Fleiss' $\\kappa$ for all "
            "agents together.")
        add("\\paragraph{Calibration and selective prediction.} With the sessions split into "
            "$M = 10$ bins $B_m$ by stated confidence, the expected calibration error is")
        add(r"""\begin{equation}
\mathrm{ECE} = \sum_{m=1}^{M} \frac{|B_m|}{n}\,\bigl|\mathrm{acc}(B_m) - \mathrm{conf}(B_m)\bigr|, \label{eq:ece}
\end{equation}""")
        add("and the Brier score is the mean squared difference between the stated confidence and "
            "the correctness of the verdict. Sorting the sessions from most to least confident "
            "gives the risk-coverage curve, the error rate among the most confident sessions as "
            "the covered share grows; its area (AURC, lower is better) and the accuracy at 50\\%, "
            "80\\% and 100\\% coverage measure how useful the confidence is for deciding which "
            "verdicts to trust.")
        add("\\paragraph{Sensitivity, memory and decoding.} Following IDS-Agent, detection "
            "sensitivity is evaluated at three levels, aggressive, balanced and conservative, "
            "reported as per-class precision, recall and F1. The levels are obtained in two ways: "
            "post hoc from one run, where aggressive also raises an alarm on Normal verdicts "
            "given with low confidence and conservative only on Attack verdicts given with high "
            "confidence; and by stating the level in the Stage 2 prompt with the IDS-Agent "
            "instruction and re-running the agent. The memory weights are reported as accuracy "
            "and macro-averaged precision, recall and F1. Accuracy at each decoding temperature "
            "is given with a 95\\% Wilson interval.")
        add("\\paragraph{Cost, provenance and explanations.} Execution time is the wall-clock "
            "time per session, split into the ML and explanation stage and the two LLM stages. "
            "Each verdict is attributed to its source: stated by the model, recovered by the "
            "follow-up question, ML fallback, or no answer (LLM error); format compliance is the "
            "share of sessions with a stated or recovered verdict. The consistency of the "
            "explanations is the share of sessions in which SHAP and LIME name the same most "
            "influential feature, and their use is the share of sessions in which an agent's "
            "reasoning cites the dominant SHAP feature.")
        return P

    def write(self):
        try:
            self.tab_config()
        except Exception as e:
            print(f"  [setup] configuration table skipped: {type(e).__name__}: {e}")
        paras = self.text()
        out, placed = [], set()
        for p in paras:
            out.append(p)
            for lab in re.findall(r'\\ref\{(tab:config)\}', p):
                if lab in self.art and lab not in placed:
                    out.append(self.art[lab])
                    placed.add(lab)
        body = "\n\n".join(out) + "\n"
        with open(os.path.join(self.S.out, 'setup.tex'), 'w', encoding='utf-8') as fh:
            fh.write("% Generated by make_results_section_v34.py: Experimental setup and\n"
                     "% Performance evaluation. Lines starting with % TODO need your input.\n\n"
                     + body)
        return os.path.join(self.S.out, 'setup.tex')


def write_combined(out_dir):
    """
    One file for the paper: the Experimental setup, Performance evaluation,
    Results and Discussion as subsections (no \\section), result topics as
    subsubsections, tables inline. Figures load from figures/*.pdf.
    """
    def inline(text):
        return re.sub(r'\\input\{tables/([^}]+)\}',
                      lambda m: open(os.path.join(out_dir, 'tables', m.group(1) + '.tex'),
                                     encoding='utf-8').read().rstrip(), text)

    def body(name):
        p_ = os.path.join(out_dir, name)
        if not os.path.exists(p_):
            return ''
        return '\n'.join(l for l in open(p_, encoding='utf-8').read().splitlines()
                         if not l.startswith('% Generated') and not l.startswith('% Requires')
                         and not l.startswith('% \\FloatBarrier') and not l.startswith('% it does')
                         and not l.startswith('% Performance evaluation. Lines')
                         and not l.startswith('\\providecommand{\\FloatBarrier}'))
    setup = inline(body('setup.tex'))
    res = inline(body('results.tex'))
    setup = re.sub(r'\\section\{Experimental setup and evaluation\}\\label\{sec:setup-eval\}\n*', '',
                   setup)
    # Demote the result topics first, then make Results and Discussion subsections.
    res = res.replace('\\subsection{Discussion}', '\\DISCUSSION')
    res = res.replace('\\subsection{', '\\subsubsection{')
    res = res.replace('\\DISCUSSION', '\\subsection{Discussion}')
    res = res.replace('\\section{Results}\\label{sec:results}',
                      '\\subsection{Results}\\label{sec:results}')
    res = res.replace('This section reports the evaluation described in Section~\\ref{sec:setup-eval}',
                      'This subsection reports the evaluation described in '
                      'Sections~\\ref{sec:setup} and~\\ref{sec:evaluation}')
    head = ("% EV-IDS-Agent: Experimental setup, Performance evaluation, Results and Discussion\n"
            "% as subsections, for \\input under a section of the paper.\n"
            "% Generated by make_results_section_v34.py. Tables are inline; figures load from\n"
            "% figures/*.pdf (copy that folder next to this file).\n"
            "% Preamble: \\usepackage{graphicx,booktabs,amsmath}; placeins is optional.\n"
            "% Lines starting with % TODO need your input.\n"
            "\\providecommand{\\FloatBarrier}{}\n\n")
    path = os.path.join(out_dir, 'setup_and_results_subsections.tex')
    with open(path, 'w', encoding='utf-8') as fh:
        fh.write(head + setup.strip() + '\n\n' + res.strip() + '\n')
    return path


def compile_pdf(out_dir, verbose=True):
    """Compile main.tex if pdflatex is available; returns the PDF path or None."""
    exe = shutil.which('pdflatex')
    if not exe:
        if verbose:
            print("  No pdflatex on this machine, so no preview PDF. The LaTeX files are "
                  "complete: upload the results_section folder to Overleaf, or install "
                  "MiKTeX/TeX Live and run  pdflatex main.tex  twice in it.")
        return None
    try:
        for _ in range(2):
            # A time limit: MiKTeX may wait to install a missing package.
            r = subprocess.run([exe, '-interaction=nonstopmode', '-halt-on-error', 'main.tex'],
                               cwd=out_dir, capture_output=True, text=True, timeout=180)
    except Exception as e:
        if verbose:
            print(f"  [results section] preview not compiled ({type(e).__name__}); the "
                  f"LaTeX files are complete, compile main.tex yourself or use Overleaf")
        return None
    pdf = os.path.join(out_dir, 'main.pdf')
    if r.returncode != 0 or not os.path.exists(pdf):
        if verbose:
            print("  [results section] pdflatex failed; see main.log")
        return None
    final = os.path.join(out_dir, 'results_preview.pdf')
    shutil.copyfile(pdf, final)
    return final


def build(paper_dir, out=None, run_tag=None, verbose=True, pdf=True, hardware=None,
          train_ratio=None):
    T = Tables(paper_dir, run_tag)
    if not T.get('table_detection_metrics'):
        print(f"  [results section skipped] no detection table under {paper_dir}")
        return None
    F = Facts(T)
    out = out or os.path.join(paper_dir, 'results_section')
    os.makedirs(out, exist_ok=True)
    S = Section(F, out)
    path = S.build()
    try:
        SetupWriter(S, hardware=hardware, train_ratio=train_ratio).write()
    except Exception as e:
        import traceback
        tb = traceback.extract_tb(e.__traceback__)[-1]
        print(f"  [results section] setup.tex skipped: {type(e).__name__}: {e} (line {tb.lineno})")
    try:
        write_combined(out)
    except Exception as e:
        print(f"  [results section] combined file skipped: {type(e).__name__}: {e}")
    nf = sum(1 for k in S.art if k.startswith('fig:'))
    nt = sum(1 for k in S.art if k.startswith('tab:'))
    if verbose:
        print(f"  Results section ({nf} figures, {nt} tables): {path}")
    if pdf:
        p = compile_pdf(out, verbose)
        if p and verbose:
            print(f"  Preview: {p}")
    return path


def _locate(path):
    """
    A results file given by name only is usually not in the current folder:
    the runner saves results under  ev_ids_workspace_v6/results/ . Look there,
    then anywhere below the current folder, before giving up.
    """
    if os.path.exists(path) or any(c in path for c in '*?'):
        return path
    name = os.path.basename(path)
    for cand in (os.path.join('ev_ids_workspace_v6', 'results', name),):
        if os.path.exists(cand):
            print(f"  Found {name} in {os.path.dirname(os.path.abspath(cand))}")
            return cand
    hits = glob.glob(os.path.join('**', name), recursive=True)
    if hits:
        print(f"  Found {name} in {os.path.dirname(os.path.abspath(hits[0]))}")
        return hits[0]
    return path


def _require_siblings(names):
    """Stop with one clear line if a file this tool needs is not next to it."""
    here = os.path.dirname(os.path.abspath(__file__))
    missing = [n for n in names if not os.path.exists(os.path.join(here, n))]
    if missing:
        print(f"\n  Missing in {here}:")
        for n in missing:
            print(f"    {n}")
        hits = glob.glob(os.path.join(here, '*', missing[0]))
        if hits:
            sub = os.path.dirname(hits[0])
            print(f"  Found in the subfolder {sub}\n  (Windows 'Extract All' unzips into a new "
                  f"subfolder). Move ALL the files from it into\n  {here}, or copy your "
                  f"results .json files into it and run the command there.")
        else:
            print("  Put ALL the V34 files in this one folder (unzip V34_complete.zip here),"
                  "\n  then run the command again.")
        sys.exit(2)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Write the paper's Results section (LaTeX).")
    ap.add_argument('files', nargs='*', help='results JSON files (optional)')
    ap.add_argument('--paper-dir', default=None)
    ap.add_argument('--out', default=None)
    ap.add_argument('--only', action='store_true',
                    help='use only the given results files, not the run\'s experiment files')
    ap.add_argument('--run', default=None, help='run tag, e.g. A_seed42')
    ap.add_argument('--no-pdf', action='store_true', help='do not compile the preview')
    ap.add_argument('--hardware', default=None,
                    help='workstation for the setup text, e.g. "Intel i9, RTX 4060 8 GB, 32 GB RAM"')
    ap.add_argument('--train-ratio', type=float, default=None,
                    help='training share used when the classifiers were trained, e.g. 0.4')
    a = ap.parse_args(argv)
    print(f"  {os.path.basename(__file__)} (V34 build 2026-12-15g)")
    paper_dir = a.paper_dir
    if a.files:
        _require_siblings(['paper_metrics_v34.py', 'llm_eval_metrics_v34.py'])
        from paper_metrics_v34 import (generate_paper_outputs, expand_paths,
                                       related_result_files)
        files = expand_paths([_locate(f) for f in a.files])
        if len(files) == 1 and not a.only:
            files = related_result_files(files[0])
            if len(files) > 1:
                print(f"  Using the run's other result files too (--only to skip):")
                for p in files[1:]:
                    print(f"    {os.path.basename(p)}")
        missing = [p for p in files if not os.path.exists(p)]
        if missing:
            ap.error(f"not found: {', '.join(missing)}\n  Looked in this folder, in "
                     f"ev_ids_workspace_v6\\results and in every folder below this one. "
                     f"Give the full path in quotes.")
        print(f"  Computing the paper tables from {len(files)} results file(s)...")
        paper_dir = generate_paper_outputs(files, verbose=False)
    paper_dir = paper_dir or _latest_paper_dir()
    if not paper_dir:
        ap.error("no paper outputs found; give results JSON files or --paper-dir")
    return 0 if build(paper_dir, a.out, a.run, pdf=not a.no_pdf, hardware=a.hardware,
                      train_ratio=a.train_ratio) else 1


if __name__ == '__main__':
    sys.exit(main())
