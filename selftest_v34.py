# selftest_v34.py
"""
Offline correctness gate for V34. No GPU, no Ollama, no dataset, no models.

Why this exists
---------------
Every wasted multi-day run in this project failed for a reason that was visible
in the code and would have been caught in seconds:

  V25   a global 900-token cap truncated Qwen's reasoning
  V26   a section parser required a colon, so XAI references reported 0/50
  V29   a patch renamed a helper at the call sites but not at the definition,
        producing a NameError that py_compile cannot see
  V29.1 GLM's Stage 2 ran on a 128-token floor with its thinking channel on,
        so its answer channel was empty on every session
  V29.2 a timed-out call became the string "Error: ...", no verdict could be
        parsed from it, and the session was silently scored as an ML fallback

None of those needed a GPU to detect. This script asserts the behaviour of the
decision path directly, with a scripted fake model, and runs in under a second.

    python selftest_v34.py

Exit code 0 means the decision path behaves as specified. It does NOT mean the
models are healthy -- that is what healthcheck_v34.py measures. Run this first
(seconds), the healthcheck second (minutes), the study last (hours).
"""

import sys, io, inspect, threading, contextlib, re
import numpy as np

import ev_ids_agent_v6_triple_llm_v34 as A

PASS, FAIL = [], []


def check(name, got, want):
    if got == want:
        PASS.append(name)
    else:
        FAIL.append(f"{name}\n      expected: {want!r}\n      got     : {got!r}")


# ── 1. VERDICT EXTRACTION ────────────────────────────────────────────────────
# V23 matched only the bare substring "prediction: attack", so every one of
# these formats was thrown away as an abstention. GLM lost 24 of 50 sessions
# to this alone.
VERDICT_CASES = [
    ("Prediction: Attack",                         'Malicious'),
    ("**Prediction:** Attack",                     'Malicious'),
    ("**Prediction**: Normal",                     'Normal'),
    ("Final Prediction: Malicious",                'Malicious'),
    ("### Classification: Normal",                 'Normal'),
    ("Verdict - Attack",                           'Malicious'),
    ("Answer: benign",                             'Normal'),
    ("<think>maybe normal</think>\nAttack",        'Malicious'),
    ("blah\n\nNormal.",                            'Normal'),
    ("Prediction: Normal\nPrediction: Attack",     'Malicious'),   # last wins
    ("no verdict anywhere in this text",           None),
    ("",                                           None),
]

# ── 2. SECTION EXTRACTION ────────────────────────────────────────────────────
# The colon-required parser reported "XAI referenced 0/50" while XAI
# faithfulness on the same responses was 1.00 -- a contradiction that was a
# parsing artefact, not model behaviour.
SECTION_CASES = [
    ("SHAP_LIME_ASSESSMENT: the delivered energy dominates\nDOMAIN_MATCH: yes",
     "the delivered energy dominates"),
    ("### SHAP_LIME_ASSESSMENT\nthe delivered energy dominates\n### DOMAIN_MATCH\nyes",
     "the delivered energy dominates"),
    ("**SHAP_LIME_ASSESSMENT**\nthe delivered energy dominates\n**DOMAIN_MATCH**\nyes",
     "the delivered energy dominates"),
    ("2. SHAP_LIME_ASSESSMENT: the delivered energy dominates\n3. DOMAIN_MATCH: yes",
     "the delivered energy dominates"),
    ("nothing relevant here", ""),
]


# ── 3. A SCRIPTED MODEL ──────────────────────────────────────────────────────
class ScriptedClient:
    """Returns queued strings. Stands in for a real model at zero cost."""

    def __init__(self, script):
        self.model_name = "scripted:test"
        self.script = list(script)
        self.seen = []

    def _next(self):
        return self.script.pop(0) if self.script else "Prediction: Normal"

    def generate_with_system(self, system_prompt, user_prompt, **kw):
        self.seen.append(('single', kw))
        return self._next()

    def generate_two_turn(self, system_prompt, first_user, first_assistant,
                          second_user, **kw):
        self.seen.append(('two_turn', kw))
        return self._next()

    def health(self):
        return {'calls': len(self.seen), 'timeouts': 0, 'errors': 0,
                'budget_clamps': 0, 'granted_ctx': A.NUM_CTX}


class StubAgent:
    """Minimal object exposing what _parse_llm_response reads off self."""

    use_knowledge = use_memory = use_xai = False

    def __init__(self):
        self.xai_store = type('S', (), {'explainer': None})()
        self.logged = []

    def _log(self, msg):
        self.logged.append(msg)


def parse(stage2, votes, *, repair_used=False, llm_error=False, ratio=1.0):
    from collections import Counter
    stub = StubAgent()
    preds = {m: {'prediction': p, 'confidence': 0.6}
             for m, p in votes.items()}
    return A.EVIDSAgentV6TripleLLMV34._parse_llm_response(
        stub, stage2, "stage 1 text", preds, ratio, 2.0, 1,
        Counter(votes.values()), [], [], {}, "EASY_NORMAL",
        repair_used=repair_used, llm_error=llm_error)


def _paper_metrics_checks():
    import inspect, json, math, os, tempfile
    import paper_metrics_v34 as P
    import simple_run_v6_triple_llm_v34 as R

    # ── core metrics, hand-computed: TP=3 TN=4 FP=1 FN=2 ────────────────────
    m = P.binary_metrics([1, 1, 1, 1, 1, 0, 0, 0, 0, 0],
                         [1, 1, 1, 0, 0, 0, 0, 0, 0, 1])
    want = {'accuracy': 0.7, 'precision': 0.75, 'recall': 0.6,
            'specificity': 0.8, 'far': 0.2, 'fnr': 0.4,
            'balanced_accuracy': 0.7, 'f1': 2 * 0.75 * 0.6 / 1.35,
            'mcc': (3 * 4 - 1 * 2) / math.sqrt(4 * 5 * 5 * 6)}
    for k, v in want.items():
        check(f"paper metric {k} matches hand calculation", round(m[k], 12), round(v, 12))
    check("macro-F1 is the mean of the two class F1s",
          round(m['macro_f1'], 12), round((m['f1'] + m['f1_normal']) / 2, 12))
    check("a constant-Normal classifier has MCC 0, not an error",
          P.binary_metrics([1, 0, 1, 0], [0, 0, 0, 0])['mcc'], 0.0)
    check("ROC-AUC of a perfect ranking is 1", P.roc_auc([0, 0, 1, 1], [.1, .2, .8, .9]), 1.0)
    check("ROC-AUC counts ties as one half", P.roc_auc([0, 1], [.5, .5]), 0.5)
    check("ROC-AUC is undefined with one class", math.isnan(P.roc_auc([1, 1], [.2, .8])), True)
    check("average precision of a perfect ranking is 1",
          P.average_precision([0, 1, 1], [.1, .8, .9]), 1.0)
    check("Fleiss' kappa is 1 under perfect agreement",
          P.fleiss_kappa([[1, 0, 1, 0]] * 3), 1.0)
    rc = P.risk_coverage([0.9, 0.8, 0.1], [True, True, False])
    check("risk-coverage keeps the confident correct sessions first",
          rc['risk'], [0.0, 0.0, 1 / 3])
    check("Brier of perfectly confident correct verdicts is 0",
          P.brier_confidence([1.0, 1.0], [True, True]), 0.0)

    # ── sensitivity option (a): the paper's three instructions ──────────────
    def srow(pred, conf):
        return {'predicted': pred, 'ground_truth': pred,
                'result': {'llm_confidence': conf, 'confidence': 0.8 if conf == 'high' else 0.5}}
    rows = [srow('Malicious', 'high'), srow('Malicious', 'low'),
            srow('Normal', 'high'), srow('Normal', 'low')]
    check("aggressive alerts on every Attack and on unsure Normals",
          P.apply_sensitivity(rows, 'aggressive'), [1, 1, 0, 1])
    check("balanced is the deployed verdict", P.apply_sensitivity(rows, 'balanced'), [1, 1, 0, 0])
    check("conservative alerts only on sure Attacks",
          P.apply_sensitivity(rows, 'conservative'), [1, 0, 0, 0])
    check("the composite source uses the paper's 0.7 threshold",
          P.apply_sensitivity(rows, 'conservative', 'composite'), [1, 0, 0, 0])

    # ── sensitivity option (b): the paper's A.4 sentence, nothing else ──────
    base = A.EVIDSAgentV6TripleLLMV34.STAGE2_USER
    for level, detail in R.SENSITIVITY_DETAILS.items():
        q = R.sensitivity_stage2(level)
        check(f"{level}: the paper's sentence is added",
              f"Summarize the classification with {level} sensitivity, {detail}." in q, True)
        check(f"{level}: the original Stage 2 question is otherwise intact",
              q.replace(f" Summarize the classification with {level} sensitivity, "
                        f"{detail}.", ""), base)
    check("building a sensitivity prompt does not alter the class attribute",
          A.EVIDSAgentV6TripleLLMV34.STAGE2_USER, base)

    # ── Table 9: the lambda sweep must reproduce the deployed retrieval ─────
    src = inspect.getsource(A.LongTermMemory.retrieve_similar)
    check("the agent still weights memory as 0.3*recency + 0.7*similarity",
          '0.3 * recency + 0.7 * cos_sim' in src, True)
    check("the runner records the agent's real lambdas", R.AGENT_LTM_LAMBDA, (0.3, 0.7))

    class FakeEncoder:
        """Deterministic stand-in for sentence-transformers."""
        def encode(self, texts):
            import numpy as np
            out = []
            for t in texts:
                v = np.zeros(16)
                for i, ch in enumerate(t):
                    v[(ord(ch) * (i + 1)) % 16] += 1.0
                out.append(v)
            return np.array(out)

    with tempfile.TemporaryDirectory() as td:
        ltm = A.LongTermMemory(td)
        ltm.embedding_model = FakeEncoder()
        texts = [f"requested={10 + i % 7:.3f}kWh, delivered={9 + (i * 3) % 11:.3f}kWh"
                 for i in range(25)]
        ltm.memories = [{'timestamp': 1000.0 + 37 * i, 'observations': t, 'id': i}
                        for i, t in enumerate(texts)]
        query, now = "requested=12.000kWh, delivered=14.500kWh", 2500.0
        deployed = [m['id'] for m in ltm.retrieve_similar(query, now, top_k=5)]
        swept = [m['id'] for m in R.weighted_retriever(ltm, 0.3, 0.7)(query, now, top_k=5)]
        check("lambda sweep at (0.3, 0.7) returns exactly the deployed retrieval",
              swept, deployed)
        recency_only = [m['id'] for m in R.weighted_retriever(ltm, 1.0, 0.0)(query, now, top_k=5)]
        check("lambda1=1 retrieves the most recent memories",
              recency_only, [24, 23, 22, 21, 20])
        check("the lambdas actually change what is retrieved",
              recency_only != deployed, True)

        class Agentish:
            pass
        ag = Agentish()
        ag.ltm = A.LongTermMemory(os.path.join(td, 'dead'))
        ag.ltm.embedding_model = None
        ag.ltm.memories = list(ltm.memories)
        live, why = R.ltm_is_live(ag)
        check("a memory with no embedding model is reported as not live", live, False)
        ag.ltm = ltm
        check("a working memory is reported as live", R.ltm_is_live(ag)[0], True)

    # ── the runner saves before it reports ─────────────────────────────────
    main_src = inspect.getsource(R.main)
    check("results are saved before the comparison is printed",
          main_src.index('json.dump(make_json_serializable(dict(')
          < main_src.index('print_triple_comparison('), True)
    check("a failing comparison cannot discard the run",
          'except Exception' in main_src[main_src.index('print_triple_comparison('):
                                         main_src.index('print_triple_comparison(') + 400],
          True)
    check("sweeps run unattended (no Enter prompt between settings)",
          'confirm=False' in inspect.getsource(R.run_paper_sweep), True)

    # ── grouping and end-to-end output on a tiny synthetic run ─────────────
    ML = list(P.ML_ORDER)

    def row(i, truth, pred):
        return {'index': i, 'ground_truth': truth, 'predicted': pred,
                'correct': truth == pred, 'majority_vote': 'Normal',
                'model_predictions': {mm: {'prediction': 'Normal', 'confidence': 0.6}
                                      for mm in ML},
                'xai_results': {mm: {'shap_ok': True, 'lime_ok': True,
                                     'shap_top': 'Energy delivered',
                                     'lime_top': 'Energy delivered'} for mm in ML},
                'result': {'confidence': 0.8, 'llm_confidence': 'high',
                           'verdict_source': 'stated', 'llm_error': False,
                           'difficulty_zone': 'EASY_ATTACK' if truth == 'Malicious'
                                              else 'EASY_NORMAL',
                           'delivery_ratio': 1.8 if truth == 'Malicious' else 1.0,
                           'xai_top_feature': 'Energy delivered',
                           'llm_xai_assessment': 'Energy delivered dominates',
                           'ltm_cases_referenced': 2, 'rag_sources_used': 0,
                           'complexity': {'llm_latency_sec': 10.0}}}

    truths = ['Malicious' if i % 2 else 'Normal' for i in range(12)]
    with tempfile.TemporaryDirectory() as td:
        def dump(name, **meta):
            d = {'use_knowledge': False, 'use_memory': True, 'use_xai': True,
                 'sample_seed': meta.pop('seed', 42),
                 'llms': {'llama': 'llama3:latest', 'qwen': 'qwen3.5:latest'},
                 'results_llama': [row(i, t, t) for i, t in enumerate(truths)],
                 'results_qwen': [row(i, t, t if i % 5 else 'Normal')
                                  for i, t in enumerate(truths)],
                 'results_glm': []}
            d.update(meta)
            p = os.path.join(td, name)
            with open(p, 'w') as f:
                json.dump(d, f)
            return p

        files = [dump('std42.json'), dump('std7.json', seed=7),
                 dump('lam.json', ltm_lambda=[0.3, 0.7], ltm_lambda_sweep=True)]
        runs, _ = P.load_runs(files)
        check("a lambda-sweep cell at default weights is not a standard run",
              [r.is_standard for r in runs], [True, True, False])
        seed_t = P.table_seed_robustness(runs)
        check("the seed table counts only the standard runs",
              {row_[2] for row_ in seed_t.rows}, {2})

        out = P.generate_paper_outputs(files, os.path.join(td, 'out'), n_boot=50,
                                       verbose=False)
        produced = set()
        for root, _, fs in os.walk(out):
            produced |= set(fs)
        for name in ('README.md', 'table6_per_class_fscore.csv',
                     'table6_per_class_fscore.tex', 'table_detection_metrics.csv',
                     'table_statistics.csv', 'table_calibration.csv',
                     'table_provenance_and_retrieval.csv', 'table_xai_agreement.csv',
                     'figure8_confidence_by_zone.png', 'figure8_confidence_by_correct.pdf',
                     'figure_roc_pr.png', 'figure_calibration.png', 'error_analysis.csv',
                     'table_seed_robustness.csv'):
            check(f"paper output {name} is written", name in produced, True)
        with open(os.path.join(out, 'README.md'), encoding='utf-8') as f:
            readme = f.read()
        check("the README states that Figure 8 is not out-of-distribution",
              'not an out-of-distribution evaluation' in readme, True)
        for name in ('table10_execution_time.csv', 'figure7_confusion_matrices.png',
                     'figure7_confusion_matrices.pdf'):
            check(f"paper output {name} is written", name in produced, True)
        check("the README carries the paper-artifact checklist",
              '## Paper artifacts' in readme and 'Table 10' in readme
              and 'Figure 7' in readme, True)

        # ── An agent that stopped early must not shrink the others' tables.
        #    Reported case: Llama 100, Qwen 100, GLM 5 -> every paper table was
        #    computed on n=5, discarding 95 of the complete models' sessions.
        many = ['Malicious' if i % 2 else 'Normal' for i in range(100)]
        d = {'use_knowledge': True, 'use_memory': True, 'use_xai': True,
             'sample_seed': 42,
             'llms': {'llama': 'llama3:latest', 'qwen': 'qwen3.5:latest',
                      'glm': 'glm-4.7-flash:latest'},
             'results_llama': [row(i, t, t) for i, t in enumerate(many)],
             'results_qwen': [row(i, t, t) for i, t in enumerate(many)],
             'results_glm': [row(i, t, t) for i, t in enumerate(many[:5])]}
        run = P.Run('x.json', d)
        check("an agent with 5 of 100 sessions is set aside as incomplete",
              list(run.incomplete), ['GLM-4.7-flash'])
        check("the comparative tables keep the complete agents' 100 sessions",
              len(run.common_indices()), 100)
        check("the incomplete agent is reported, not dropped silently",
              P.table_incomplete(run) is not None, True)

        # ── Merging a later single-model run into an earlier one.
        later = dict(d, results_llama=[], results_qwen=[],
                     results_glm=[row(i, t, t) for i, t in enumerate(many)])
        wrong = dict(later, results_glm=[row(i + 5000, t, t) for i, t in enumerate(many)])
        pa, pb, pc = (os.path.join(td, n) for n in ('early.json', 'glm.json', 'wrong.json'))
        for path, obj in ((pa, d), (pb, later), (pc, wrong)):
            with open(path, 'w') as f:
                json.dump(obj, f)
        merged, msgs = P.merge_runs(P.load_runs([pa, pb])[0], os.path.join(td, 'm'))
        check("merging fills the stopped agent from the later run",
              ([len(r) for r in merged[0].agents.values()], list(merged[0].incomplete)),
              ([100, 100, 100], []))
        refused, msgs = P.merge_runs(P.load_runs([pa, pc])[0], os.path.join(td, 'm2'))
        check("merging runs on different sessions is refused",
              len(refused) == 2 and any('NOT merged' in m for m in msgs), True)

    # ── The runner offers three modes; Table 8 (b) and Table 9 live inside them.
    main_src = inspect.getsource(R.main)
    check("the run menu offers exactly modes 1-3", "Mode (1/2/3)" in main_src
          and 'run_mode in ("4"' not in main_src and '"5"' not in main_src, True)
    check("every mode runs the paper experiments",
          'run_paper_experiments(' in main_src, True)
    pe_src = inspect.getsource(R.run_paper_experiments)
    check("the default-lambda row is reused from the main run, not run twice",
          '_reference_lambda_file' in pe_src
          and '[] if main_rows else [AGENT_LTM_LAMBDA]' in pe_src, True)
    check("the console comparison sets incomplete models aside",
          'COMPLETE_FRACTION' in inspect.getsource(R.print_triple_comparison), True)


def _retry_checks():
    """V33 transport: adaptive deadline and one retry, without Ollama."""
    import ev_ids_agent_v6_triple_llm_v34 as A
    A.RETRY_PAUSE_SEC = 0

    def client(script):
        c = object.__new__(A.OllamaClient)
        c.model_name, c.timeout = 'glm-4.7-flash:latest', 300
        c.n_calls = c.n_timeouts = c.n_errors = c.n_clamped = 0
        c.n_retries = c.n_recovered = 0
        c.slowest_ok, c.actual_ctx = 0.0, 8192
        c._lock = threading.Lock()
        seen = []

        def fn(*a, deadline=None, **kw):
            seen.append(deadline)
            step = script.pop(0)
            if isinstance(step, Exception):
                raise step
            return step
        return c, fn, seen

    with contextlib.redirect_stdout(io.StringIO()):
        # A slow call that misses the first deadline is retried and ANSWERS:
        # that is a model decision, not an LLM error.
        c, fn, seen = client([Exception("timed out"), "Prediction: Attack"])
        out = c._guarded(fn)
    check("retry: a timed-out call is retried and its answer kept",
          out, "Prediction: Attack")
    check("retry: the recovered call is NOT an LLM error",
          (c.n_timeouts, c.n_errors, c.n_retries, c.n_recovered), (0, 0, 1, 1))
    check("retry: first attempt 300 s, retry RETRY_MIN_DEADLINE",
          seen, [300, A.RETRY_MIN_DEADLINE])

    with contextlib.redirect_stdout(io.StringIO()):
        c, fn, seen = client([Exception("timed out"), Exception("timed out")])
        out = c._guarded(fn)
    check("retry: two timeouts make ONE LLM error",
          (out.startswith(A.LLM_ERROR_PREFIX), c.n_timeouts, c.n_retries),
          (True, 1, 1))

    with contextlib.redirect_stdout(io.StringIO()):
        c, fn, seen = client([ConnectionError("connection reset"), "ok"])
        out = c._guarded(fn)
    check("retry: a transport fault is retried too", (out, c.n_errors), ("ok", 0))

    # The deadline follows the model's measured speed: after a 724 s answer
    # (GLM Stage 1 on the 6 GB machine) the next call gets 3 x 724 s.
    c, fn, seen = client([])
    c.slowest_ok = 724.0
    check("adaptive deadline = max(EV_IDS_TIMEOUT, 3 x slowest answer)",
          c.current_deadline(), 2172)
    check("retry deadline = 4 x the adaptive one",
          int(max(A.RETRY_MIN_DEADLINE, A.RETRY_FACTOR * c.current_deadline())),
          8688)
    c.slowest_ok = 20.0
    check("a fast model keeps the configured deadline", c.current_deadline(), 300)
    c.timeout = None
    check("EV_IDS_TIMEOUT=0 still means no deadline", c.current_deadline(), None)

    # Every Ollama request goes through _guarded with a deadline keyword.
    src = inspect.getsource(A.OllamaClient._call)
    check("_call uses the per-attempt deadline", 'self._chat_for(' in src
          and 'self.chat(' not in src, True)
    check("the transport is in the fingerprint",
          'RETRY_FACTOR' in inspect.getsource(A.config_banner), True)


def _breaker_behaviour_checks(R):
    """Run run_classification on scripted sessions: GLM's real pattern (2 LLM
    errors in its first 5) must run to the END; a dead backend must stop."""
    import pandas as pd

    def run(errors_at, n=20):
        df = pd.DataFrame({'label': [1] * n})
        orig = (R._classify_one, R.test_llm_connectivity)

        def fake(agent, idx, truth):
            err = idx in errors_at
            return {'index': idx, 'ground_truth': truth, 'predicted': truth,
                    'correct': not err, 'majority_vote': truth,
                    'result': {'llm_error': err, 'used_fallback': False}}
        R._classify_one, R.test_llm_connectivity = fake, (lambda c: True)
        agent = type('Ag', (), {'llm_client': object(),
                                'store_correct_decision_in_ltm':
                                    lambda self, *a, **k: None})()
        try:
            with contextlib.redirect_stdout(io.StringIO()) as buf:
                rows = R.run_classification(agent, '[T]', 'T', list(range(n)), df,
                                            workers=1, confirm=False)
        finally:
            R._classify_one, R.test_llm_connectivity = orig
        return rows, buf.getvalue()

    rows, out = run({0, 2})
    check("2 LLM errors in the first 5 sessions no longer stop the model",
          len(rows), 20)
    check("...and the error rate is reported, not acted on",
          'NOT STOPPING' in out and 'CIRCUIT BREAKER' not in out, True)
    rows, out = run(set(range(3, 20)))
    check("a dead backend (5 in a row) still stops the model",
          (len(rows), 'CIRCUIT BREAKER' in out), (8, True))
    rows, out = run({1, 2, 3, 4, 6, 7, 8, 9, 11})
    check("errors broken by answers never trip the breaker", len(rows), 20)


def _hard_case_checks():
    """V34: sample composition and the standard / hard split, on a replica of
    the user's V33 Scenario A run (36 attacks, 51 standard normals, 13 normals
    with an attack-like ratio)."""
    import json, os, tempfile
    import paper_metrics_v34 as P
    import simple_run_v6_triple_llm_v34 as R
    import pandas as pd

    check("hard: a normal above 1.3 is hard", P.is_hard_case(1.6, 'Normal'), True)
    check("hard: an attack in 0.8-1.2 is hard", P.is_hard_case(1.0, 'Malicious'), True)
    check("hard: an attack above 1.3 is standard", P.is_hard_case(1.6, 'Malicious'), False)
    check("hard: a normal in 0.8-1.2 is standard", P.is_hard_case(1.0, 1 == 0), False)
    check("hard: band edges match the sampler (1.3 is not above 1.3)",
          (P.is_hard_case(1.3, 'Normal'), P.is_hard_case(0.8, 1), P.is_hard_case(1.2, 1)),
          (False, True, True))
    check("hard: a missing ratio is never hard", P.is_hard_case(None, 'Normal'), False)

    def row(i, truth, ratio, pred):
        return {'index': i, 'ground_truth': truth, 'predicted': pred,
                'correct': truth == pred, 'majority_vote': 'Normal',
                'model_predictions': {m: {'prediction': 'Normal', 'confidence': 0.6}
                                      for m in P.ML_ORDER},
                'result': {'delivery_ratio': ratio, 'confidence': 0.8,
                           'llm_confidence': 'high', 'difficulty_zone': 'X',
                           'complexity': {}}}

    def v33_like(hard=13, llama_hard_right=1, llama_missed=1):
        rows_l, rows_q = [], []
        i = 0
        for k in range(36):                      # attacks, ratio 1.8
            rows_l.append(row(i, 'Malicious', 1.8,
                              'Normal' if k < llama_missed else 'Malicious'))
            rows_q.append(row(i, 'Malicious', 1.8, 'Malicious')); i += 1
        for k in range(64 - hard):               # standard normals, ratio 1.0
            rows_l.append(row(i, 'Normal', 1.0, 'Normal'))
            rows_q.append(row(i, 'Normal', 1.0, 'Normal')); i += 1
        for k in range(hard):                    # hard normals, ratio 1.6
            rows_l.append(row(i, 'Normal', 1.6,
                              'Normal' if k < llama_hard_right else 'Malicious'))
            rows_q.append(row(i, 'Normal', 1.6, 'Malicious')); i += 1
        return {'version': 't', 'scenario': 'A', 'use_xai': True, 'sample_seed': 42,
                'sensitivity': 'none', 'llms': {'llama': 'llama3:latest',
                                                'qwen': 'qwen3.5:latest'},
                'results_llama': rows_l, 'results_qwen': rows_q, 'results_glm': []}

    run = P.Run('x.json', v33_like())
    idx = run.common_indices()
    comp = P.sample_composition(run, idx)
    check("composition: the V33 replica has 13 hard counterexamples",
          (comp['n'], comp['attacks'], comp['hard'], comp['standard']), (100, 36, 13, 87))
    check("composition: the design is inferred for files without it",
          comp['design'].startswith('stratified'), True)
    systems, _ = P._models_on(run, idx)
    t = P.table_hard_case_split(run, idx, systems)
    by = {r[0]: r for r in t.rows}
    check("split: Llama all-session accuracy is the reported 0.87",
          by['Llama3 Agent'][1], '0.8700')
    check("split: Llama on the 87 standard sessions is 86/87",
          (by['Llama3 Agent'][3], by['Llama3 Agent'][4]), (87, P._fmt(86 / 87)))
    check("split: Qwen is perfect on the standard sessions",
          by['Qwen3.5 Agent'][4], '1.0000')
    check("split: hard counterexamples are counted per system",
          (by['Llama3 Agent'][10], by['Qwen3.5 Agent'][10],
           by['Ratio rule (>1.3)'][10]), (1, 0, 0))

    # A recorded hard set (V34 files) wins over the rounded ratio in the rows.
    d = v33_like(); d['hard_indices'] = [99]; d['sampling_design'] = 'stratified'
    r2 = P.Run('y.json', d)
    check("composition: a recorded hard set is used as recorded",
          P.sample_composition(r2, r2.common_indices())['hard'], 1)

    # compare_runs: V32-like (no hard cases) vs V33-like (13) -- the drop is
    # composition, and the standard rows say so.
    ws = tempfile.mkdtemp(prefix='cmp_')
    old, new = os.path.join(ws, 'old.json'), os.path.join(ws, 'new.json')
    v32 = v33_like(hard=0, llama_hard_right=0, llama_missed=2)
    json.dump(v32, open(old, 'w')); json.dump(v33_like(), open(new, 'w'))
    with contextlib.redirect_stdout(io.StringIO()):
        t = P.compare_runs(old, new)
    rows = {r[0]: r for r in t.rows}
    check("compare: hard counts of both runs are shown",
          (rows['Hard counterexamples'][1], rows['Hard counterexamples'][2]), (0, 13))
    check("compare: the composition difference is flagged",
          any('NOT comparable' in n for n in t.notes), True)
    check("compare: standard-session accuracy is reported for each run",
          rows['Llama3: standard sessions'][2].startswith('0.989'), True)

    # The results presentation, built from the paper outputs of the replica.
    import glob
    out = os.path.join(ws, 'paper')
    with contextlib.redirect_stdout(io.StringIO()):
        P.generate_paper_outputs([new], out, n_boot=50, verbose=False)
    check("every table is also written as JSON (notes included, for the deck)",
          bool(glob.glob(os.path.join(out, '*', 'tables', 'table_llm_agreement.json'))),
          True)

    # The paper's Results section: LaTeX text, matplotlib figures, booktabs tables.
    import make_results_section_v34 as RS
    rs_out = os.path.join(ws, 'results_section')
    rbuf = io.StringIO()
    with contextlib.redirect_stdout(rbuf):
        RS.build(out, rs_out, pdf=False)
    body = open(os.path.join(rs_out, 'results.tex'), encoding='utf-8').read()
    figs = glob.glob(os.path.join(rs_out, 'figures', '*.pdf'))
    tabs = glob.glob(os.path.join(rs_out, 'tables', '*.tex'))
    check("results section: built with no skipped figure or table",
          'skipped' in rbuf.getvalue(), False)
    check("results section: figures outnumber tables (balance)",
          (len(figs) >= 6, len(tabs) >= 3, len(figs) > len(tabs)), (True, True, True))
    refs = set(re.findall(r'\\ref\{([^}]+)\}', body))
    labels = set(re.findall(r'\\label\{([^}]+)\}', body))
    setup_tex = os.path.join(rs_out, 'setup.tex')
    for t in tabs + ([setup_tex] if os.path.exists(setup_tex) else []):
        labels |= set(re.findall(r'\\label\{([^}]+)\}', open(t, encoding='utf-8').read()))
    if os.path.exists(setup_tex):
        refs |= set(re.findall(r'\\ref\{([^}]+)\}', open(setup_tex, encoding='utf-8').read()))
    comb = os.path.join(rs_out, 'setup_and_results_subsections.tex')
    ctext = open(comb, encoding='utf-8').read() if os.path.exists(comb) else ''
    check("combined file: subsections only, tables inline",
          (bool(ctext), '\\section{' in ctext.replace('\\subsection{', '').replace('\\subsubsection{', ''),
           'input{tables' in ctext, '\\subsection{Results}' in ctext,
           '\\subsubsection{Detection performance}' in ctext),
          (True, False, False, True, True))
    check("results section: setup.tex (setup and evaluation) is written",
          os.path.exists(setup_tex) and 'sec:evaluation' in open(setup_tex, encoding='utf-8').read(),
          True)
    check("results section: every reference has a label", sorted(refs - labels), [])
    check("results section: every figure and table is cited in the text",
          sorted(l for l in labels if l.startswith(('fig:', 'tab:')) and l not in refs), [])
    check("results section: no em or en dashes in the prose",
          ('\u2014' in body or '\u2013' in body), False)
    check("results section: states the replica's standard-session accuracy",
          '0.989' in body, True)
    # A separable sample (no hard case, ratio rule perfect, an agent that misses
    # attacks): the text must not reuse claims that fit only the stratified run.
    sep_out = os.path.join(ws, 'paper_sep')
    with contextlib.redirect_stdout(io.StringIO()):
        P.generate_paper_outputs([old], sep_out, n_boot=50, verbose=False)
        RS.build(sep_out, os.path.join(ws, 'rs_sep'), pdf=False)
    sep = open(os.path.join(ws, 'rs_sep', 'results.tex'), encoding='utf-8').read()
    check("results section, separable sample: no hard-counterexample analysis",
          ('hard counterexamples they are right' in sep, 'fig:split' in sep), (False, False))
    check("results section, separable sample: the separability is discussed",
          'separable' in sep and 'ratio rule is perfect' in sep, True)
    check("results section, separable sample: errors described as missed attacks",
          'most errors are missed attacks' in sep and 'most errors are false alarms' not in sep,
          True)
    src_rs = open(RS.__file__, encoding='utf-8').read()
    check("results section: stands alone (no import of the presentation tool)",
          'import make_presentation' in src_rs or 'from make_presentation' in src_rs, False)

    # One main results file -> the run's experiment files are found, and only those.
    d = tempfile.mkdtemp(prefix='rel_')
    names = ['triple_llm_v6_v33_A_X_seed42_20261201_100000.json',              # run 1
             'triple_llm_v6_v33_A_X_seed42_20261201_110000.json',              # run 2
             'triple_llm_v6_v33_A_X_seed42_sensitivity_llama_aggressive_20261201_110500.json',
             'triple_llm_v6_v33_A_X_seed42_lambda_llama_lam0.1-0.9_20261201_111000.json',
             'temperature_sweep_A_X_seed42_20261201_110200.json',
             'triple_llm_v6_v33_A_X_seed42_20261201_120000.json',              # run 3
             'triple_llm_v6_v33_A_X_seed42_sensitivity_llama_balanced_20261201_120500.json',
             'triple_llm_v6_v33_B_X_seed42_lambda_llama_lam0.1-0.9_20261201_110600.json']
    for n_ in names:
        open(os.path.join(d, n_), 'w').write('{}')
    rel = lambda n_: sorted(os.path.basename(x) for x in
                            P.related_result_files(os.path.join(d, n_))[1:])
    check("related files: an earlier run picks up none of a later run's files",
          rel(names[0]), [])
    check("related files: a run picks up its own experiments and sweep, nothing else",
          rel(names[1]), sorted(names[2:5]))
    check("related files: the last run stops at no later run",
          rel(names[5]), [names[6]])
    try:
        import pptx  # noqa: F401
        have_pptx = True
    except ImportError:
        have_pptx = False
        print("  [note] python-pptx not installed: presentation checks skipped "
              "(python -m pip install python-pptx)")
    if have_pptx:
        import make_presentation_v34 as M
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            deck = M.build(out, os.path.join(ws, 'deck.pptx'))
        from pptx import Presentation
        prs = Presentation(deck)
        titles = [sh.text_frame.text for sl in prs.slides for sh in sl.shapes
                  if sh.name == 'Title']
        check("presentation: built with no skipped slide",
              ('[slide skipped]' in buf.getvalue(), len(prs.slides) >= 15), (False, True))
        check("presentation: every content slide has speaker notes",
              all(sl.has_notes_slide and sl.notes_slide.notes_text_frame.text.strip()
                  for sl in prs.slides), True)
        check("presentation: the split slide states the replica's numbers",
              any('0.99' in t and 'standard sessions' in t for t in titles), True)
        check("presentation: equal range ends are written once",
              (M.tidy('1.00–1.00'), M.tidy('0.98–1.00'), M.tidy('1–1.3')),
              ('1.00', '0.98–1.00', '1–1.3'))

    # The runner uses THE SAME definition, and V34 sampling selects exactly the
    # sessions V33 selected for the same inputs (only bookkeeping was added).
    check("runner imports the single hard-case definition",
          R.is_hard_case is P.is_hard_case, True)
    import numpy as np
    rng = np.random.RandomState(0)
    n = 600
    ratio = np.concatenate([rng.uniform(0.85, 1.15, 380), rng.uniform(1.4, 2.5, 200),
                            rng.uniform(1.4, 2.0, 12), rng.uniform(0.85, 1.15, 8)])
    label = np.concatenate([np.zeros(380), np.ones(200), np.zeros(12), np.ones(8)]).astype(int)
    df = pd.DataFrame({'kWhDelivered': ratio * 10, 'kWhRequested': 10.0, 'label': label})
    cmap = {'kWhDelivered': 'kWhDelivered', 'RequestedDemand': 'kWhRequested',
            'label': 'label'}
    test_idx = list(range(0, n, 2)) + list(range(581, n))
    test_idx = sorted(set(test_idx))
    answers = iter(['60', '2', '42'])
    import builtins
    real_input = builtins.input
    builtins.input = lambda *a: next(answers)
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            sel34, seed34, info = R.select_samples(df, test_idx, cmap)
    finally:
        builtins.input = real_input
    check("sampling records its design and hard sessions",
          (info['sampling_design'], len(info['hard_indices']) > 0,
           set(info['hard_indices']) <= set(sel34)), ('stratified', True, True))
    check("sampling records split and selection fingerprints",
          (len(info['test_split_hash']), len(info['selected_hash'])), (10, 10))
    # V33 -> V34 sampling equivalence was verified separately against the V33
    # code in git (20 dataset/design/seed combinations, identical selections).


def main():
    # 1 ── verdict formats
    for text, want in VERDICT_CASES:
        check(f"extract_verdict({text[:34]!r})", A.extract_verdict(text), want)

    # 2 ── section formats
    for text, want in SECTION_CASES:
        got = A.extract_section("SHAP_LIME_ASSESSMENT", text,
                                ["DOMAIN_MATCH", "HISTORICAL"])
        check(f"extract_section({text[:30]!r})", got, want)

    # 3 ── provenance. The whole point of V30: these four outcomes must stay
    #      distinguishable, because scoring an error as a decision is what made
    #      two identical runs disagree.
    all_normal = {'RF': 'Normal', 'DT': 'Normal', 'KNN': 'Normal'}
    check("verdict_source stated",
          parse("Prediction: Attack", all_normal)['verdict_source'], 'stated')
    check("verdict_source repaired",
          parse("Prediction: Attack", all_normal,
                repair_used=True)['verdict_source'], 'repaired')
    check("verdict_source ml_fallback",
          parse("I cannot decide.", all_normal)['verdict_source'], 'ml_fallback')
    check("verdict_source llm_error",
          parse("Error: timeout", all_normal,
                llm_error=True)['verdict_source'], 'llm_error')
    check("llm_error flag is carried",
          parse("Error: timeout", all_normal, llm_error=True)['llm_error'], True)
    check("an error must NOT be reported as a stated verdict",
          parse("Error: timeout", all_normal, llm_error=True)['llm_parsed'], False)

    # 4 ── the LLM must be able to override the ML majority, since the ML
    #      models are deliberately weak and that override is the contribution.
    check("LLM overrides a unanimous Normal vote",
          parse("Prediction: Attack", all_normal)['llm_overrode_ml'], True)
    check("fallback follows the ML majority",
          parse("no verdict", all_normal)['predicted_label'], 'Normal')

    # 5 ── generation budget. This is the GLM bug in one assertion: with the
    #      window Ollama actually granted, Stage 2 collapses to the floor.
    fit = A.OllamaClient._fit_budget
    dummy = type('D', (), {})()
    long_prompt = [{'content': 'x' * 10900}, {'content': 'x' * 8000}]
    check("Stage 2 hits the floor at the granted 4096 window",
          fit(dummy, long_prompt, 4096, 1536), 128)
    # 18,900 prompt chars is ~4,725 tokens, so an 8,192 window leaves ~3,339 --
    # more than GLM's 1,536 request, which is therefore granted in full. The
    # point of the pair is that the SAME prompt is starved at 4,096 and
    # comfortable at 8,192; the window, not the request, was the constraint.
    check("Stage 2 gets its full request at 8192",
          fit(dummy, long_prompt, 8192, 1536), 1536)
    check("a short prompt is never clamped",
          fit(dummy, [{'content': 'x' * 400}], 8192, 1536), 1536)
    check("the clamp still bites when the window is genuinely small",
          fit(dummy, long_prompt, 6000, 1536), 1147)
    check("THINK_MIN_BUDGET is above the floor",
          A.THINK_MIN_BUDGET > 128, True)
    # num_ctx is the lever that makes a TARGET model fit. Substituting a model
    # changes what the study measures; shrinking the window does not. But the
    # window has a real floor, because Stage 2 replays everything Stage 1 saw.
    floor = A.min_viable_num_ctx()
    check("the context floor leaves room for an answer",
          fit(dummy, [{'content': 'x' * 8600}, {'content': 'x' * 3928},
                      {'content': 'x' * 523}, {'content': 'x' * 8192}],
              floor, 1536) >= A.THINK_MIN_BUDGET, True)
    check("the default window is at or above the floor", A.NUM_CTX >= floor, True)
    check("the floor is a whole number of 1024-token blocks", floor % 1024, 0)
    check("Stage 2 defaults to the answer channel",
          A.STAGE2_ANSWER_CHANNEL_ONLY, True)

    # 5b ── per-model generation policy. MODEL_GEN_POLICY is substring matched
    #       with FIRST MATCH WINS, so a specific key placed after a general one
    #       is silently dead. glm4 and qwen2.5 reject think=True; resolving them
    #       to the generic 'glm'/'qwen' entries costs a refused request and a
    #       retry on every single call.
    check("glm4 does not request the reasoning channel",
          A.gen_policy_for('glm4:latest')['thinking'], False)
    check("glm-4.7-flash still requests it",
          A.gen_policy_for('glm-4.7-flash:latest')['thinking'], True)
    check("qwen2.5 does not request the reasoning channel",
          A.gen_policy_for('qwen2.5:7b')['thinking'], False)
    check("qwen3.5 still requests it",
          A.gen_policy_for('qwen3.5:latest')['thinking'], True)
    for specific, general in (('glm4', 'glm'), ('qwen2.5', 'qwen')):
        keys = list(A.MODEL_GEN_POLICY)
        check(f"{specific!r} is matched before {general!r}",
              keys.index(specific) < keys.index(general), True)

    # A specific key was raised to 3072 while its general sibling was left at
    # 1536, so glm-4.7-flash kept the old budget and kept truncating one line
    # before the verdict. Nothing flagged the divergence. Every model must have
    # room for its reasoning channel AND the five-section Stage 2 format.
    for name in ('glm-4.7-flash:latest', 'glm4:latest', 'qwen3.5:latest',
                 'qwen2.5:7b', 'llama3:latest'):
        pol = A.gen_policy_for(name)
        check(f"{name} has a workable Stage 2 budget",
              pol['num_predict'] >= 2048, True)
        check(f"{name} repeat_penalty is not aggressive enough to corrupt tokens",
              pol['repeat_penalty'] <= 1.15, True)
    # The repair read-out must outlast a model that reasons anyway.
    check("the repair budget survives an unrequested reasoning channel",
          A.EVIDSAgentV6TripleLLMV34._repair_budget(None) >= 256, True)
    # A repair that returns reasoning instead of one word must still be read.
    # Splicing the whole blob after "Prediction: " produced an unmatchable line,
    # so a repair that HAD concluded was recorded as a failure.
    for blob, want in [
        ("Attack", 'Malicious'),
        ("  Normal  ", 'Normal'),
        ("The ratio is 1.78, far above 1.0.\nPrediction: Attack", 'Malicious'),
        ("Given the delivery ratio, this is an attack.\nAttack", 'Malicious'),
        ("mumbling with no conclusion at all", None),
    ]:
        got = A.extract_verdict(blob) or A.extract_verdict(
            "Prediction: " + blob.strip())
        check(f"repair blob {blob[:34]!r} reads as {want}", got, want)

    # 6 ── SHAP sign convention. The prompt tells the model "+ = toward
    #      Attack", so attributions must be taken against the Attack class for
    #      every model. Indexing by the PREDICTED class instead inverted the
    #      sign on every Normal-predicting model, which was most of the prompt.
    raw_two_class = [np.array([0.3, -0.1]), np.array([-0.3, 0.1])]
    attack_side = np.array(raw_two_class[A.ATTACK_CLASS]).flatten()
    check("SHAP is read against the Attack class",
          float(attack_side[0]), -0.3)

    # 7 ── every call site the runner depends on still exists. A rename that
    #      updates callers but not definitions compiles cleanly and dies at run
    #      time; that has cost this project a full run before.
    for attr in ('detect', '_parse_llm_response', '_build_stage1_prompt',
                 '_get_system_prompt', '_repair_budget', 'seed_ltm_from_training'):
        check(f"agent.{attr} exists",
              hasattr(A.EVIDSAgentV6TripleLLMV34, attr), True)
    for fn in ('make_llm_client', 'unload_ollama_model', 'extract_verdict',
               'extract_section', 'gen_policy_for', 'auto_train_models_v6',
               'get_column_mapping', 'classify_difficulty_zone'):
        check(f"module.{fn} exists", hasattr(A, fn), True)
    # Both clients must answer the questions the runner asks of them.
    # _guarded and _fit_budget are Ollama-specific: vLLM enforces its own
    # window at launch and its transport already raises on timeout.
    for attr in ('refresh_actual_ctx', 'health', 'generate_with_system',
                 'generate_two_turn'):
        check(f"OllamaClient.{attr} exists",
              hasattr(A.OllamaClient, attr), True)
        check(f"VLLMClient.{attr} exists",
              hasattr(A.VLLMClient, attr), True)
    for attr in ('_guarded', '_fit_budget'):
        check(f"OllamaClient.{attr} exists",
              hasattr(A.OllamaClient, attr), True)

    # 8 ── the healthcheck probes must be internally consistent. The first
    #      version used ONE fixed evidence block for all six probes, so a normal
    #      session at ratio 1.004 was shown SHAP values pointing toward Attack
    #      and an attack at 1.780 was shown a vote tally of 0 Attack. That
    #      measured contradiction-resolution, not the task, and it produced a
    #      misleading accuracy column for Llama and GLM.
    try:
        import healthcheck_v34 as H

        def tally(ratio):
            line = [l for l in H.evidence_for(ratio).split('\n')
                    if 'vote tally' in l][0]
            return int(line.split(':')[1].split('Attack')[0].strip())

        def dlv_shap(ratio):
            line = [l for l in H.evidence_for(ratio).split('\n')
                    if l.strip().startswith('Random Forest')][1]
            return float(line.split('kWhDelivered')[1].split()[0])

        check("normal probe shows no Attack votes", tally(1.004), 0)
        check("attack probe shows Attack votes", tally(1.780) >= 2, True)
        # EVERY block must track the session, not just the SHAP one. Fixing the
        # SHAP block while leaving RAG and memory attack-flavoured still shows a
        # ratio-1.004 session two paragraphs about energy theft.
        check("normal probe retrieves normal-charging knowledge",
              'normal charging' in H.rag_for(1.004), True)
        check("attack probe retrieves energy-theft knowledge",
              'energy theft' in H.rag_for(1.780), True)
        check("normal probe recalls no attack precedents",
              H.ltm_for(1.004).count('Classified Attack'), 0)
        check("attack probe recalls attack precedents",
              H.ltm_for(1.780).count('Classified Attack') >= 2, True)
        check("phantom-charging probe retrieves attack knowledge",
              'Phantom charging' in H.rag_for(0.26), True)
        check("Stage 1 probe does not ask for a prediction",
              'prediction yet' in H.probe_prompt(12.0, 18.0), True)
        # Cloud models run remotely, so local VRAM checks are meaningless for
        # them and must be skipped rather than reported as a fault. They are the
        # only way to run a model whose weights exceed every local card.
        check("a :cloud model is recognised", H.is_cloud_model('glm-5:cloud'), True)
        check("a zero-size model is recognised as cloud",
              H.is_cloud_model('x:latest', 0), True)
        check("a local model is not treated as cloud",
              H.is_cloud_model('glm-4.7-flash:latest', 19e9), False)

        # The gate must judge OUTCOMES, not the residency proxy. These are the
        # real recorded numbers from a 6 GB machine at num_ctx 6144.
        def verdict(**kw):
            base = dict(frac=1.0, total=5.5e9, ctx=A.NUM_CTX, errors=0, n_run=6,
                        stated=6, correct=6, unrecovered=0, repaired=0, clamps=0,
                        projected_h=2.1, n_project=50, cloud=False,
                        transcript_path='t.txt')
            return H.assess(**{**base, **kw})

        v, env, _, cav = verdict(frac=0.76, projected_h=2.1)
        check("76% residency with clean outcomes is a GO", v, 'GO')
        check("...and is reported as a caveat", len(cav), 1)
        check("...with no environment failure", env, [])

        v, env, _, _ = verdict(frac=0.57, errors=2, n_run=2, stated=0, correct=0,
                               projected_h=16.5)
        check("timeouts still FAIL", v, 'FAIL')

        # 0 errors, full context, clean transport, but no verdict survives the
        # repair: that is the MODEL's behaviour, not a broken environment, so it
        # is WEAK rather than FAIL. The run is worth doing and reporting as a
        # documented negative result.
        v, env, behav, _ = verdict(frac=0.22, stated=0, correct=0, unrecovered=6,
                                   projected_h=11.3)
        check("silent model with a clean environment is WEAK, not FAIL", v, 'WEAK')
        check("...and no environment failure is claimed", env, [])
        check("...and the behaviour is recorded", len(behav) >= 1, True)

        v, env, _, cav = verdict(frac=None, total=0, cloud=True)
        check("a cloud model gets no residency caveat", cav, [])
        check("a cloud model is not failed for residency", v, 'GO')

        v, env, _, _ = verdict(ctx=4096)
        check("a short-granted window still FAILs", v, 'FAIL')

        # A SLOW run is not a BROKEN run. A clean Qwen run -- 5/5 correct, no
        # fallbacks, no errors, no timeouts, no clamps, full 8192 context -- was
        # killed at session 5 of 200 for projecting 12 h against an 8 h limit.
        # Sample size is the researcher's decision; only an unusable run is
        # worth abandoning.
        v, env, _, cav = verdict(projected_h=30.0, n_project=200)
        check("a healthy but slow model is a GO", v, 'GO')
        check("...with no environment failure", env, [])
        check("...and the cost reported as a caveat",
              any('cost, not a fault' in x for x in cav), True)
        v, env, _, _ = verdict(projected_h=30.0, errors=3, n_run=6)
        check("slow AND failing still FAILs", v, 'FAIL')
        check("both 1.5 probes agree", tally(1.5) == tally(22.80 / 15.20), True)
        check("SHAP points toward Attack on an attack", dlv_shap(1.78) > 0.1, True)
        check("SHAP is near zero on a normal", abs(dlv_shap(1.004)) < 0.01, True)
        # The prompt must be big enough to reproduce the Stage 2 squeeze.
        p = H.probe_prompt(12.0, 18.0)
        check("probe prompt is realistically sized",
              len(H.SYSTEM) + len(p) > 7000, True)
        check("healthcheck uses the framework's own system prompt",
              H.SYSTEM == A.EVIDSAgentV6TripleLLMV34._get_system_prompt(None), True)
        check("healthcheck uses the framework's own Stage 2 question",
              H.STAGE2_QUESTION == A.EVIDSAgentV6TripleLLMV34.STAGE2_USER, True)
    except Exception as e:
        FAIL.append(f"healthcheck import/probe failed: {e}")

    # 9 ── the runner imports what it says it imports
    try:
        import inspect
        import simple_run_v6_triple_llm_v34 as R
        for fn in ('preflight_gpu_residency', 'check_gpu_residency',
                   'verify_models_installed', 'calculate_metrics',
                   'run_classification', 'main'):
            check(f"runner.{fn} exists", hasattr(R, fn), True)

        # The circuit breaker was originally written into the serial branch
        # only, so a run at workers=8 with a 28% error rate went all 50
        # sessions and cost an hour before reporting itself unpublishable. A
        # guard that covers one code path is not a guard, and nothing but this
        # assertion would have noticed.
        src = inspect.getsource(R.run_classification)
        loop = src[src.index('    if workers <= 1:'):]
        serial, parallel = loop.split('\n    else:\n', 1)
        check("circuit breaker guards the serial path",
              '_breaker()' in serial, True)
        check("circuit breaker guards the PARALLEL path",
              '_breaker()' in parallel, True)
        # The breaker must ABORT only on a dead backend. Aborting on duration
        # discarded a clean 200-session Qwen run at session 5; aborting on a
        # 20% error rate after 5 sessions cut GLM off at 5 of 100.
        breaker = src[src.index('def _breaker'):src.index('if workers <= 1')]
        abort_lines = [l for l in breaker.splitlines()
                       if l.strip().startswith('return (')]
        check("the breaker has exactly one abort condition",
              len(abort_lines), 1)
        check("duration warns instead of aborting",
              'NOT STOPPING' in breaker, True)
        check("the only abort is a run of consecutive dead sessions",
              'streak >= BREAKER_CONSECUTIVE' in breaker, True)
        check("the error RATE no longer aborts",
              'n_error / done > BREAKER_WARN_RATE' in breaker
              and 'BREAKER_MAX_ERROR_RATE' not in src, True)
        _breaker_behaviour_checks(R)
        check("the parallel path cancels queued work when it trips",
              'cancel' in parallel, True)
        check("llm errors are counted in progress", 'llm_error' in src, True)

        # RAGGED RESULTS. The circuit breaker can stop one model early, so the
        # three result sets need not be the same length. Every cross-model
        # figure used to assume they were, and a run with 200 Llama sessions
        # and 5 Qwen crashed in confusion_matrix with "inconsistent numbers of
        # samples: [200, 5]" -- losing the two COMPLETE models' results too.
        import io, contextlib
        ML = ['Random Forest', 'K-Nearest Neighbors', 'Logistic Regression',
              'MLP', 'Support Vector Classifier', 'Decision Tree',
              'Gradient Boosting']

        def _row(i, truth, pred):
            return {'index': i, 'ground_truth': truth, 'predicted': pred,
                    'correct': truth == pred, 'majority_vote': 'Normal',
                    'model_predictions': {m: {'prediction': 'Normal',
                                              'confidence': 0.6} for m in ML},
                    'result': {'predicted_label': pred, 'confidence': 0.7,
                               'llm_confidence': 'high', 'used_fallback': False,
                               'llm_parsed': True, 'llm_error': False,
                               'verdict_source': 'stated',
                               'difficulty_zone': 'EASY_ATTACK' if truth == 'Malicious'
                                                  else 'EASY_NORMAL',
                               'delivery_ratio': 1.8 if truth == 'Malicious' else 1.0,
                               'xai_top_feature': 'kWhDelivered',
                               'llm_xai_assessment': 'kWhDelivered drives it',
                               'llm_reasoning': 'delivered', 'llm_analysis': 'ratio',
                               'knowledge_used': True, 'memory_used': True,
                               'xai_enabled': True, 'ltm_cases_referenced': 2,
                               'rag_sources_used': 2,
                               'complexity': {'llm_latency_sec': 10.0,
                                              'stage1_latency': 6.0,
                                              'stage2_latency': 4.0, 'xai_sec': 1.0,
                                              'prompt_chars': 9000,
                                              'response_words': 400,
                                              'tokens_per_sec': 2.0,
                                              'session_total_sec': 12.0}}}

        truths = ['Malicious' if i % 3 == 0 else 'Normal' for i in range(40)]
        full_a = [_row(i, truths[i], truths[i] if i % 11 else 'Normal')
                  for i in range(40)]
        full_c = [_row(i, truths[i], truths[i] if i % 7 else 'Normal')
                  for i in range(40)]
        short  = [_row(i, truths[i], truths[i]) for i in range(5)]

        import tempfile
        with tempfile.TemporaryDirectory() as td:
            buf = io.StringIO()
            try:
                with contextlib.redirect_stdout(buf):
                    R.print_triple_comparison(full_a, short, full_c, td)
                ok, err = True, ''
            except Exception as exc:
                ok, err = False, f"{type(exc).__name__}: {exc}"
            out = buf.getvalue()
            check(f"a truncated model does not crash the comparison{' — ' + err if err else ''}",
                  ok, True)
            if ok:
                check("the incomplete run is announced",
                      'INCOMPLETE RUN' in out, True)
                check("each model keeps its own n",
                      '5' in out and '40' in out, True)
                check("paired tests report the shared n",
                      'n=5' in out, True)

            # And the equal-length path must be untouched.
            buf2 = io.StringIO()
            with contextlib.redirect_stdout(buf2):
                R.print_triple_comparison(full_a, list(full_c), full_c, td)
            out2 = buf2.getvalue()
            check("a complete run shows no incomplete banner",
                  'INCOMPLETE RUN' in out2, False)
            check("a complete run shows no restriction note",
                  'restricted to' in out2, False)

        check("_common_indices intersects by session id",
              R._common_indices(full_a, short), [0, 1, 2, 3, 4])
        check("_restrict follows the requested order",
              [r['index'] for r in R._restrict(full_a, [3, 1])], [3, 1])
    except Exception as e:
        FAIL.append(f"runner import failed: {e}")

    # 9b ── V33 TRANSPORT: adaptive deadline and one retry.
    try:
        _retry_checks()
    except Exception as e:
        import traceback
        FAIL.append(f"retry checks crashed: {type(e).__name__}: {e}\n"
                    + traceback.format_exc())

    # 9c ── V34: sample composition, standard / hard split, run comparison.
    try:
        _hard_case_checks()
    except Exception as e:
        import traceback
        FAIL.append(f"hard-case checks crashed: {type(e).__name__}: {e}\n"
                    + traceback.format_exc())

    # 10 ── PAPER METRICS. Every number in the paper tables comes from here, so
    #       the core metrics are pinned to hand-computed values, and the
    #       experiment modes are checked against the pipeline they must not alter.
    try:
        _paper_metrics_checks()
    except Exception as e:
        import traceback
        FAIL.append(f"paper metrics checks crashed: {type(e).__name__}: {e}\n"
                    + traceback.format_exc())

    # ── report ──────────────────────────────────────────────────────────────
    # Printed first so a stale copy is obvious before any result is read.
    print(f"\n{A.config_banner()}")
    print(f"\n  V34 OFFLINE SELF-TEST")
    print(f"  {'-'*66}")
    print(f"  passed : {len(PASS)}")
    print(f"  failed : {len(FAIL)}")
    if FAIL:
        print(f"\n  FAILURES")
        for f in FAIL:
            print(f"    - {f}")
        print(f"\n  Do NOT start a run. Fix these first.")
        return 1
    print(f"\n  The decision path behaves as specified.")
    print(f"  Next: python healthcheck_v34.py   (minutes, needs Ollama)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
