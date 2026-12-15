# EV-IDS-Agent V6 — Triple LLM, V34

Pipeline, prompts, the seven-step detection flow, the A/B/C/D scenarios and the
V23-style per-session explainability output are **unchanged**. V34 is a
reporting release: it explains *why* two runs give different numbers, and
records what is needed to tell whether two runs are comparable.

Check you are running this copy: `python selftest_v34.py` prints
**V34 OFFLINE SELF-TEST** and **fingerprint dd5c096b**. The fingerprint is the
same as V33's on purpose: it covers the decision configuration, and that has
not changed.

---

## V34 — investigation and engineering report

### 1. The problem

The V33 Scenario A run (n = 100) reported Llama 0.87, Qwen 0.87 and
GLM-4.7-flash 0.85 accuracy. The V32 run had reported Llama 0.95 and Qwen 1.00.
V33 was meant to change metrics and reporting only. The questions were: what
caused the drop, is it a defect, and what has to change.

### 2. Investigation

**2.1 Did the code change the decisions? No.** Each module was compared
version against version, with version numbers normalised:

| Comparison | Detection pipeline (agent) | Sample selection, model training, per-session classification |
|---|---|---|
| V31 → V32 | 1 docstring line | unchanged |
| V32 → V33 | the Ollama call retry only | identical, function by function |
| V33 → V34 | **identical** | identical; selection verified on 20 dataset/design/seed combinations |

The only V33 change inside the agent is the retry of a failed call. The V33
run had **0 LLM errors** for all three models, so the retry never ran and
could not have changed a single verdict.

**2.2 Did the two runs evaluate the same sessions? No.** The V33 report itself
shows this. The fixed baseline "delivered/requested > 1.3 ⇒ Attack" has no
model in it, so its score depends only on which sessions were drawn:

| | V32 run | V33 run |
|---|---|---|
| Ratio rule (>1.3) accuracy | **1.000** | **0.870** (13 false alarms) |

A rule that cannot change scored differently, so the two samples differ.
V33's zone table shows where: 3 normal sessions in BORDERLINE_HIGH and 10 in
EASY_ATTACK, i.e. **13 normal sessions that delivered more than 1.3× what was
requested**. These are the *hard counterexamples*: the label contradicts the
physics.

**2.3 The V33 run with the hard counterexamples separated.** These figures
come from the V33 report's own zone and confusion tables:

| System | All 100 | Standard sessions (87) | Hard counterexamples (13) |
|---|---|---|---|
| Llama3 agent | 0.870 | **0.989** (86/87) | 1/13 |
| Qwen3.5 agent | 0.870 | **1.000** (87/87) | 0/13 |
| GLM-4.7-flash agent | 0.850 | **0.977** (85/87) | 0/13 |
| Ratio rule (>1.3) | 0.870 | 1.000 (87/87) | 0/13 |
| ML majority vote | 0.720 | 0.724 (63/87) | 9/13 |

On the sessions comparable with V32's sample, V33 scored 0.989 / 1.000 / 0.977,
equal to or better than V32's 0.95 / 1.00. **Every lost point is a hard
counterexample.**

**2.4 Root cause.** The runner offers two sampling designs (since V27):

1. *balanced*: a class-proportional random draw, which almost never contains a
   hard counterexample;
2. *stratified* (the default): the same draw plus all available hard
   counterexamples, up to 20% of the sample.

The V33 run used design 2: its sample contained all 13 hard counterexamples in
the test split. The V32 run contained none, so it used design 1 (or a
different train/test split). **Neither the design nor the split was recorded
in the results file**, so this could not be seen from the results.

**2.5 Ruled out:**
- Qwen was faster in V33 (581 vs 980 s per session). That reflects GPU
  residency on the machine, not decisions.
- GLM's 15 repaired verdicts and 4 ML fallbacks are format compliance, the
  same mechanism as in every earlier version.
- RAG fell back to static text in both runs (no vector store), so it did not
  differ between them.

### 3. Defects (process, not detection)

| # | Defect | Effect |
|---|---|---|
| D1 | The sampling design, hard-case content and train/test split were not saved with the results | Two runs could not be checked for comparability |
| D2 | Reports gave one overall number with no sample composition | Invited comparing numbers from incompatible samples |
| D3 | No automatic comparison with the previous run | A composition change looked like a regression |

### 4. Changes in V34

- **The sample composition is reported first, in every run.** It shows
  sessions, attacks and normals, design, seed and hard counterexamples
  (`table_sample_composition`).
- **Standard vs hard split** (`table_hard_case_split`). For every classifier,
  the majority vote, the ratio rule, the LLM ensemble and each agent, it gives
  accuracy and Macro-F1 on all sessions; accuracy, Macro-F1, MCC, DR and FAR on
  the standard sessions; and accuracy on the hard counterexamples. The standard
  columns are comparable across designs.
- **Automatic comparison with the previous run.** At the end of a run, the
  latest earlier run of the same scenario (any version) is compared with it:
  composition, each agent on all / standard / hard sessions, and the sessions
  both runs evaluated. If the composition differs, it says so
  (`comparison/table_compare_with_previous_run`).
- **Results files record what was evaluated:** `sampling_design`,
  `hard_indices`, `hard_available_in_test`, `test_split_size`,
  `test_split_hash` and `selected_hash`. Two runs evaluated the same sessions
  exactly when `selected_hash` matches.
- **One definition of a hard counterexample**, in
  `paper_metrics_v34.is_hard_case`. The sampler imports it, so the sessions
  forced in are exactly the sessions the report splits out.
- **The design prompt now says what each design does to the headline number.**
- **Checking existing files:** for results saved before V34, the hard
  counterexamples are found from each row's stored ratio.

  ```
  python paper_metrics_v34.py --compare <V32 results.json> <V33 results.json>
  ```

  This is optional. A V34 run does it automatically.
- **Unchanged:** the agent module, the statistics module, which sessions are
  sampled, the prompts, generation settings and verdict parsing.

### 5. Verification

| Check | Result |
|---|---|
| Self-test | 237/237. New checks cover: the hard-case definition and band edges; composition and split on an exact replica of the V33 run (0.87 overall → 86/87 standard for Llama, 87/87 for Qwen); recorded hard set preferred over rounded ratios; comparison table flags differing composition; runner and metrics share one definition; sampling records design and fingerprints |
| Integration test | 41/41 |
| Agent and statistics modules vs V33 | identical apart from the version number |
| Sampling, V33 vs V34 code | identical selections in 20 combinations (5 datasets × 2 designs × 2 seeds, including ratio exactly 1.3, missing ratio, zero demand) |
| Real runner menu, end to end, stand-in LLMs that follow the ratio | Balanced run then stratified run in one workspace: overall 0.96 → 0.82, standard sessions 1.000 → 1.000. The automatic comparison flagged the composition change. All three models 50/50 sessions. |
| Same, with the paper experiments on | All 8 artifacts produced (Tables 6/7, 8a, 8b, 9, 10, Figures 7–8, standard vs hard split); no errors |

### 6. Reporting this in the paper

- The stratified design is the more defensible main evaluation. It includes
  the sessions that separate a reasoning system from a threshold. Report the
  overall numbers **and** the split table.
- On standard sessions the agents reach 0.98–1.00. On the 13 hard
  counterexamples they follow the physics and raise an alarm, as the ratio rule
  does. The ML majority, whose features exclude the ratio, gets 9 of 13 right.
  A reviewer will ask about this. It is the honest limitation, and the split
  table states it.
- To reproduce a V32-style headline, choose design 1, the same seed and
  "Use existing models: yes". The composition table will then show 0 hard
  counterexamples.

### 6b. Results presentation (`make_presentation_v34.py`)

Every run now also writes a PowerPoint deck next to its paper tables:
`ev_ids_workspace_v6/results/paper/<timestamp>/EV-IDS-Agent_results_<run>.pptx`.
It is built from the same tables as the paper, so the deck and the paper cannot
disagree.

- **About 23–25 slides.** Title; key results; setup (pipeline and sample
  composition); detection performance; Tables 6/7; Figure 7; standard vs hard
  split; confidence intervals and McNemar tests; agent agreement; calibration;
  Table 8 (a) and (b); Table 9; Table 10; difficulty zones; decision provenance
  and retrieval; explainability; temperature; Figure 8; ROC/PR; reliability;
  threats to validity; conclusions; appendix (full detection table, cost,
  Table 8 (a) per agent).
- **Each slide pairs a chart or table with a "What it shows" panel.** The
  slide titles state the finding. Every number and sentence is computed from
  the run, and every slide has speaker notes written as paper text.
- **Charts and tables are native PowerPoint objects** (editable). A slide
  whose data is missing is left out; one failing slide never stops the deck.
- **Build it by hand:**
  - `python make_presentation_v34.py` uses the newest paper folder.
  - `python make_presentation_v34.py <results JSON files>` works on V31–V33
    results too.
  - `python make_presentation_v34.py --paper-dir <folder> --author "Name"`
  - Requires `python -m pip install python-pptx`.
- **Supporting change in `paper_metrics_v34.py`:** each table is also written
  as `<table>.json`, which keeps the notes the CSV cannot hold. Figure 8 also
  gets its numbers as `table_figure8_confidence_by_{zone,correct}`.
- `presentation/EV-IDS-Agent_ScenarioA_results.pptx` is the deck for the V33
  Scenario A run (n = 100), built from that run's printed tables. The
  standard-vs-hard split is derived exactly from its zone and confusion
  tables. Regenerate it from the results JSON to add Figure 8, ROC/PR and the
  reliability diagram.

### 6c. Results section for the paper (`make_results_section_v34.py`)

Every run also writes the paper's Results section, in LaTeX, to
`ev_ids_workspace_v6/results/paper/<timestamp>/results_section/`.

- `results.tex` is the section text: one subsection per result plus a
  Discussion with threats to validity. Every number and sentence is computed
  from the run, and every figure and table is cited and discussed.
- **9 figures** are drawn with matplotlib. Each is saved as vector PDF and as a
  300 dpi PNG, uses Times-compatible serif fonts and a colour-blind-safe
  palette, and is sized for a single or double journal column. They are:
  detection with confidence intervals, confusion matrices (Figure 7),
  standard vs hard sessions, difficulty zones, agreement and calibration,
  sensitivity operating points (Table 8), memory weighting (Table 9),
  decision provenance and explanations, and temperature.
- **5 booktabs tables:** detection metrics, per-class F (Tables 6/7),
  significance tests, prompted sensitivity (Table 8) and execution time
  (Table 10).
- `main.tex` is a two-column preview wrapper. It is compiled to
  `results_preview.pdf` when `pdflatex` is installed.
- To put it into the paper, copy the folder and add
  `\input{results_section/results}`. It needs the `graphicx` and `booktabs`
  packages; `placeins` is optional.
- By hand: `python make_results_section_v34.py [results JSON | --paper-dir
  <folder>]`.
- `results_section/` in the repository holds the section for the V33
  Scenario A run (n = 100), built from that run's printed tables.
  `presentation/results_section_overleaf.zip` is the same folder, ready to
  upload to Overleaf.

### 6d. Text that follows the outcome (build 2026-12-15e)

The n = 200 run (V33, seed 42) came out differently from the n = 100 run, and
several sentences in the section and the deck had assumed the n = 100 pattern.
Every claim is now computed from the run itself:

- **Errors:** false alarms vs missed attacks, counted per agent.
- **Ratio rule:** the direction of each significant difference.
- **Agents:** whether any pair differs significantly, and which agent is better.
- **Calibration:** under-confidence is detected when the ECE exceeds the error
  rate. Previously the text named the best-calibrated agent as if it were the
  best system overall.
- **Memory weighting:** a best setting that is not the deployed one is
  reported as a sensitivity result.
- **Temperature:** noise thresholds are computed per agent.
- **Cost:** the trade-off between the most accurate agent and the fastest.
- **Separable samples:** when the ratio rule is perfect, the Discussion and
  the threats to validity say what that sample cannot test.

The deck follows the same rules.

`results_section_A_n100/` and `results_section_A_n200/` hold the sections for
both runs, each with a compiled preview. The matching decks and Overleaf zips
are in `presentation/`.

### 6e. Experimental setup and performance evaluation (build 2026-12-15f)

`make_results_section_v34.py` also writes `setup.tex`: a section "Experimental
setup and evaluation" with two subsections.

- **Experimental setup** covers:
  - the data and its four features, and why the delivery ratio is withheld from
    the classifiers;
  - the train/test split and the evaluation sample: design, seed, hard
    counterexamples and difficulty zones;
  - the seven classifiers, listed in a configuration table read from the code;
  - SHAP and LIME;
  - knowledge and memory: the retrieval score, the seeding, and the fact that
    memory stores only correctly classified sessions (stated as simulated
    analyst confirmation);
  - the LLM agents and the two-stage prompting, follow-up question, ML fallback
    and self-consistency;
  - scenarios, baselines, additional experiments, and the environment.
- **Performance evaluation** covers:
  - the protocol and the metric equations (accuracy, precision, DR, FAR, F1,
    MCC);
  - macro-F1, balanced accuracy, ROC-AUC and PR-AUC;
  - the bootstrap intervals, the exact McNemar test, and Cohen's and Fleiss'
    kappa;
  - ECE (with its equation), Brier score, risk-coverage and AURC;
  - the sensitivity, memory-weight and temperature evaluations;
  - cost, provenance and explanation measures.
- **Inputs you add:** method facts are read from the agent code, and the run's
  configuration from the new `table_run_setup`. Facts only you know are left
  as `% TODO` comments: the dataset citation and how attacks were labelled,
  and the hardware. `--hardware "..."` and `--train-ratio 0.4` fill in the
  hardware and the split.
- The Results section now opens by referring to this section instead of
  repeating it.

### 7. Run order

```
python selftest_v34.py              # fingerprint dd5c096b, 256 passed
python integration_test_v34.py      # 41 passed
python healthcheck_v34.py --n 100
python simple_run_v6_triple_llm_v34.py   # ends with paper tables, deck and Results section
```

### 8. Known limitations (not code defects)

- **RAG:** with no ChromaDB collection, the knowledge text is static. Build the
  knowledge base, or describe it as static domain knowledge.
- **The agents' verdicts track the delivery-ratio rule closely.** On the V33
  run, Qwen's verdicts equal the rule on every session.
- **Hard counterexamples:** whether they are genuine edge cases or label noise
  in the dataset is worth checking in the ACN source before the paper treats
  them as attacks the agent "misses".
- **Speed:** GLM-4.7-flash on the 6 GB machine takes about 21 minutes per
  session.

---

## V33 (previous release) at a glance

**V33 = V32 + one round of fixes to how results are run and reported.** The
detection pipeline (prompts, the two-stage flow, budgets, verdict parsing) is
unchanged since V31. The one change inside the agent file is the Ollama
*transport*: how long a call may take and what happens when it does not
return (§ "One run, all three models" below).

**One run does everything.** Start the runner once: it runs Llama, GLM and Qwen
on the same sessions, then the Table 8 (b) and Table 9 experiments, then writes
every paper table and figure. There is no model-subset prompt, no merge step
and no separate metrics command.

Check you are running this copy: `python selftest_v34.py` prints
**fingerprint dd5c096b** and **V33 OFFLINE SELF-TEST**.

### One run, all three models

The V32 run stopped glm-4.7-flash at 5 of 100 sessions. Its calls were not
failing, they were slow: on that machine GLM runs mostly on the CPU (Stage 1
averaged 724 s), so 2 of its first 5 sessions missed the fixed 300 s deadline,
were recorded as LLM errors, and the breaker's 20% error-rate rule stopped it.
Three changes, all transport, none in the decision path:

- **Adaptive deadline.** Each call's deadline is
  `max(EV_IDS_TIMEOUT, 3 × the model's slowest successful call)`, so it follows
  the model's measured speed on the machine. A model answering in 700 s gets
  about 2,100 s; a fast model keeps 300 s.
- **One retry.** A call that still misses its deadline, or hits a transport
  fault (connection reset, Ollama runner restart), is retried once with the
  identical request and a 4× longer deadline (at least 1,200 s). Only a call
  that fails twice is an LLM error. The console shows `[RETRY]` /
  `[RETRY OK]`, and each model's summary line counts retries and recoveries.
- **The breaker only stops a dead backend:** 5 sessions *in a row* with no
  answer, each already retried. A sporadic error is recorded, reported and
  never scored as a model decision, and the run goes on; a high error rate
  prints one notice instead of stopping the model.

Verified offline: the real runner menu, driven end to end with GLM scripted to
fail 2 of its first 5 sessions exactly as on the V32 run, completes 50/50
sessions for all three models in one run and writes Tables 6–10 and
Figures 7–8. Self-test (218 checks) covers the retry, the adaptive deadline and
the breaker, and fails if any of them is reverted.

### Also since V32

Details of the paper-metrics work in §0b:

- **Three run modes, and every one produces every paper artifact.** The
  separate modes for Table 8 (b) and Table 9 are gone; their runs happen inside
  modes 1–3 after the main comparison, on one LLM as in the paper. The deployed
  λ row is taken from the main run, not run twice.
- **Table 10** (execution time per instance) and **Figure 7** (confusion
  matrices of the majority vote and each agent) added, completing the paper's
  Tables 6–10 and Figures 7–8. A checklist of these ends every run.
- **An agent that stops early no longer shrinks the tables.** Below 90% of the
  sessions it is reported on its own and kept out of the comparisons.
- **RAG reporting corrected:** with no knowledge base, the fixed built-in
  knowledge text is reported as such, not as retrieval.

Files (all in one folder):

```
ev_ids_agent_v6_triple_llm_v34.py   detection pipeline (unchanged since V31) + retrying transport
simple_run_v6_triple_llm_v34.py     interactive runner, run modes 1–3
paper_metrics_v34.py                paper tables and figures from results JSON
llm_eval_metrics_v34.py             statistics helpers
selftest_v34.py                     offline gate, seconds
integration_test_v34.py             end-to-end gate on synthetic data, ~1 min
healthcheck_v34.py                  live-model gate, minutes
```

Run order:

```
python selftest_v34.py
python integration_test_v34.py
python healthcheck_v34.py --n 50
python simple_run_v6_triple_llm_v34.py
```

The results format is unchanged and the XAI cache (`xai_cache.pkl`) carries
over, so the SHAP/LIME work already done is not repeated.

---

## 0. What changed in V31

V31 is V30 with three defects fixed, all of them found by running it on real
hardware rather than by reading it. The pipeline, prompts, seven-step flow,
scenarios and per-session explainability output are unchanged.

### 0.1 A truncated model no longer destroys the whole comparison

A 200-sample run stopped Qwen at session 5 and then died:

```
ValueError: Found input variables with inconsistent numbers of samples: [200, 5]
```

Llama and GLM had both completed all 200 sessions and their results were lost
with it, after about an hour of GPU time. Every cross-model figure assumed the
three result sets were the same length **and in the same order**. Two rules now
apply: each model's own accuracy is computed over the sessions *it* completed,
and anything that *compares* models uses only the sessions all three share.

The second rule matters more than the crash. McNemar and Cohen's kappa are
paired tests — zipping lists of different lengths pairs unrelated sessions and
still prints a p-value. The zone table had the same defect through positional
indexing: it compared one model's third row against another's third row by
*position* rather than by session id. Silently wrong is worse than loudly broken.

### 0.2 The circuit breaker no longer aborts a healthy run for being slow

Qwen was stopped at session 5 of 200 while reporting 5/5 correct, zero
fallbacks, zero LLM errors, zero timeouts, zero budget clamps and the full
8192-token context. Not one health signal was bad. It was killed for projecting
12.0 h against an 8 h limit — while the comment above it read *"It does not stop
a slow run, it stops a broken one."*

The breaker's only abort condition is now the LLM error rate, which is the one
case where continuing produces numbers describing the GPU rather than the model.
Projected duration prints a single notice with the measured per-session rate and
lets the run continue. Sample size and patience are the researcher's decisions;
a slow result is still a result. `healthcheck` likewise reports duration as a
cost, not a fault.

### 0.3 The XAI cache survives a version bump

The cache is validated by a fingerprint of the trained models, not by the
framework version, so it is now named `xai_cache.pkl` rather than carrying a
version number. An existing `xai_cache_v30.pkl` is migrated on first run. Bumping
the name every release would silently discard a valid cache and pay for a full
SHAP recompute — minutes of KernelExplainer work — for no benefit.

---

## 0b. Paper metrics (added on V31, released as V32; metrics only)

`ev_ids_agent_v6_triple_llm_v34.py` is byte-for-byte unchanged by this work, and
a standard run executes exactly the same detection pipeline as before. Every
addition reads the results JSON a run saves.

### `paper_metrics_v34.py`

Runs automatically at the end of every run; there is nothing to run by hand.
It writes every table as CSV **and** LaTeX (booktabs) and every figure as PNG
**and** PDF into `results/paper/<timestamp>/`, with a `README.md` index.

| Output | IDS-Agent paper | What it shows |
|---|---|---|
| `table6_per_class_fscore` | Tables 6/7 | F-score per class (Normal, Attack, Macro Avg) for RF, LR, KNN, MLP, DT, SVC, GB, the majority vote and each LLM agent |
| `table8a_sensitivity_posthoc_*` | Table 8, option (a) | Aggressive / Balanced / Conservative operating points from one run's own confidence. No re-run, no threshold fitted to the labels |
| `table8b_sensitivity_prompted_*` | Table 8, option (b) | Runs with the paper's A.4 prompt instruction (paper experiments, every mode) |
| `table9_ltm_lambda_*` | Table 9 | λ1 (recency) and λ2 (similarity) of the long-term-memory retrieval, the paper's Eq. 1 (paper experiments, Scenarios A and C) |
| `table10_execution_time` | Table 10 | Average time per instance: the framework without its LLM vs each LLM agent |
| `figure7_confusion_matrices` | Figure 7 | Confusion matrices of the majority vote and each LLM agent |
| `table_incomplete_agents` | — | Any agent that stopped early, with its error rate and the projected cost of a full run |
| `figure8_confidence_by_zone`, `_by_correct` | Figure 8 | Confidence histograms per classifier **and per LLM agent** |
| `table_detection_metrics` | — | Acc, balanced acc, precision, recall/DR, specificity, FAR, FNR, F1, macro-F1, weighted-F1, MCC, ROC-AUC, PR-AUC, with TP/TN/FP/FN |
| `table_statistics` | — | Bootstrap 95% CIs for accuracy, macro-F1 and MCC; McNemar for agent vs majority vote, vs best single classifier, vs the ratio rule |
| `table_llm_agreement` | — | Pairwise McNemar and Cohen's κ, plus Fleiss' κ across the three LLMs |
| `table_calibration`, `figure_calibration` | — | ECE, Brier, reliability diagram, risk-coverage curve and AURC |
| `figure_roc_pr` | — | ROC and precision-recall curves |
| `table_difficulty_zones` | — | Detection rate and false-alarm rate per ratio band |
| `table_efficiency` | — | Latency per stage, total hours, prompt and response size |
| `table_provenance_and_retrieval` | — | Where each verdict came from, and whether memory and RAG ever retrieved anything |
| `table_xai_agreement` | — | SHAP–LIME top-feature agreement per classifier; XAI faithfulness |
| `error_analysis.csv` | — | Every misclassified session with its ratio, zone and verdict source |
| `table_seed_robustness` | — | Mean ± std across sampling seeds |
| `table_ablation` | — | Scenarios A/B/C/D × XAI on/off, Δ vs Scenario D |
| `table_temperature_*`, `figure_temperature_*` | — | Effect of decoding temperature |

Every core metric was checked against scikit-learn on 3,000 random cases,
degenerate ones included, and agrees to machine precision (≤ 2.2e-16); ROC-AUC
and PR-AUC agree with tied scores.

### Things to know before quoting these numbers

- **Figure 8 is not an out-of-distribution result.** The paper's split is known
  vs held-out attack types. This dataset has no held-out attack family, so the
  figure splits by difficulty zone and by correct vs incorrect, and its title
  says so.
- **Attack sub-types are not broken out.** Classes are Normal and Attack.
- **Table 8a is post-hoc.** "Sure" is the LLM's stated `CONFIDENCE: high`
  (or, with `--sensitivity-source composite`, composite confidence ≥ 0.7 —
  the paper's own low-confidence threshold from its A.5).
- **"Best ML"** is the classifier with the highest macro-F1 on the same test
  sessions, which favours the baseline; the McNemar comparison is therefore
  conservative for the agent.
- **Check the retrieval table before any memory or RAG claim.** If
  sentence-transformers is missing, retrieval silently returns nothing and a
  "with memory" run is really a "without memory" run. This is the most likely
  explanation of the earlier finding that Scenarios A and D gave identical
  results.
- **LLM-error sessions** stay in the tables so n matches the run, but the
  detection table warns whenever an agent has any.

### Runner changes (reporting and saving only)

- **Results are saved before the comparison prints**, and saved even if one
  model returns nothing. Previously a reporting crash, or one empty model,
  discarded every completed session of the other two.
- Each session row now also records `xai_results` (already returned by
  `detect()`, just not saved), for the SHAP–LIME agreement table.
- Run metadata records `sensitivity`, `ltm_lambda`, `temperature` and
  `self_consistency_k`, so the metrics can group runs without parsing filenames.
- **Three run modes, every one producing every paper artifact.** After the
  main comparison, each mode runs the *paper experiments* on one LLM (as in the
  paper; Llama by default): the three prompted sensitivity levels for Table 8
  (b), and λ = (0.1, 0.9), (0.5, 0.5), (0.9, 0.1) for Table 9. The deployed
  λ = (0.3, 0.7) row is taken from the main run on the same sessions, not run
  twice. Table 9 is skipped, with the reason stated, in Scenarios B and D,
  where memory is off. The sensitivity sentence is added to the Stage 2
  question on the agent *instance* only, and the λ retriever replaces the
  method on the instance only; the agent module is untouched, and at (0.3, 0.7)
  the λ retriever is checked to return exactly what the agent's own method
  returns. The experiments run unattended and refuse to start if memory cannot
  retrieve anything. Answer `n` at the prompt for a quick run without them.
- **A checklist of the paper's artifacts** ends every run: Tables 6/7, 8 (a),
  8 (b), 9 and 10, Figures 7 and 8, each marked present or given a reason.

### Incomplete agents

An agent with fewer than 90% of the sessions the most complete agent has is
**set aside**: reported in `table_incomplete_agents` (sessions reached, LLM
error rate, projected hours for a full run) and excluded from every
comparative table. Previously one model stopped early shrank every table to
the sessions it reached — a run with Llama 100, Qwen 100 and GLM 5 produced
paper tables over n = 5, discarding 95 of the complete models' 100 sessions.
The console comparison follows the same rule.

With the V33 transport this should only happen when a model's backend stops
answering altogether (the breaker's one abort condition); the rule stays as a
safeguard so such a model can never distort the other two.

### RAG in Scenarios A and B

With no vector store — a ChromaDB collection `ev_security_knowledge` under
`knowledge_base/` — the RAG step inserts a fixed built-in domain-knowledge text
chosen by the delivery ratio. That text does reach the prompt, but nothing is
retrieved, so the provenance table reports 0 passages and says so. Describe it
in the paper as static domain knowledge, or build the knowledge base, before
claiming retrieval-augmented generation.

## 1. The GLM problem, and what it actually was

GLM was never failing at the task. Mechanical faults made it impossible for GLM
to answer, and made the resulting damage invisible.

### 1.1 Stage 2 ran on a 128-token budget with the reasoning channel on

`num_ctx` is a **request**. Under VRAM pressure Ollama silently grants less —
`ollama ps` reported `CONTEXT 4096` against the requested 8192.

Stage 2 replays the system prompt, the ~10,900-character Stage 1 prompt, the
Stage 1 response and the Stage 2 question. It is by far the longest prompt in
the pipeline. Within a 4096 window the budget clamp in `_fit_budget` collapses
to its floor:

| granted window | Stage 1 budget | Stage 2 budget |
|---|---|---|
| 4096 (what was granted) | 1243 | **128** |
| 8192 (what was requested) | 1536 | 1536 |

A thinking model handed 128 tokens spends every one of them on its reasoning
channel and returns an **empty answer**. No verdict line was ever written, so
the repair call fired, and when that also failed the session fell back to the
ML majority.

This also explains why raising GLM's `num_predict` in V29.1 made it *worse*
rather than better: the request was never the binding constraint. Pushing it up
only drove generation further past a window that had already been cut in half.

**Fixed by:** reading the granted context from `/api/ps` (`refresh_actual_ctx`)
and clamping against that rather than the requested value; running Stage 2 on
the answer channel only (`STAGE2_ANSWER_CHANNEL_ONLY`), since Stage 1 is where
the reasoning belongs and Stage 2 is a commitment step; and disabling the
reasoning channel outright below `THINK_MIN_BUDGET` (512) rather than letting it
consume a budget too small to finish in.

### 1.1b GLM's poor scores since V23 were configuration, not the model

Six identical probes, one machine, temperature 0. Every difference below comes
from settings in this repository:

| repeat_penalty | num_predict | stated | correct | what happened |
|---|---|---|---|---|
| 1.20 | 1536 | 0/6 | 0/6 | token corruption, model confused by its own output |
| 1.05 | 1536 | 3/6 | 3/6 | corruption gone; answers truncated |
| 1.05 | 3072 | **5/6** | **5/6** | all direct, no repair needed |

Two independent faults, both ours:

**repeat_penalty 1.20** was the highest of any model, applied to the model whose
reasoning channel quotes the evidence block most heavily. Every repeated token
was penalised and the sampler was pushed off the correct spelling onto a near
miss — `"RequestedD emand"`, `"kWhDeli vered"`, `"Delivrerd Energy"` — after
which GLM reasoned about corruption it had produced itself. It was raised to
1.20 to break a runaway generation loop that `num_predict` already bounds.

**num_predict 1536** was left behind when the sibling `glm4` key was raised to
3072, so `glm-4.7-flash` never received the fix. It binds because this model
emits its reasoning channel even when `think=True` is not requested, and that
reasoning is billed against the same budget as the answer. The probes divided
exactly on reasoning length, and every failure stopped after `ATTACK_TYPE` — the
section immediately before the `Prediction` line. The model ran out of budget
mid-format; it never declined to answer.

This is the single most consequential finding in the V30 work. GLM was reported
as the weak model in every version from V23 onward — 24/50 unparseable, 28/50
fallbacks, accuracy 0.46–0.66 — and those numbers measured a misconfiguration.
Any GLM comparison in earlier drafts should be withdrawn rather than reinterpreted.

### 1.2 The granted context varies between runs — and that is the irreproducibility

| run | GLM | Llama |
|---|---|---|
| 19 Aug | 0.46, 37 stated | 0.98 |
| 20 Aug | 0.66, 14 stated | 0.96 |

Same code, same seed, same data, temperature 0. Greedy decoding cannot do that.

The V30 healthcheck, run with the desktop applications closed, reports
`granted context 8192` for `llama3` and `glm4`. Earlier `ollama ps` output on
the same machine reported `CONTEXT 4096` for the same `llama3`. **The window
Ollama grants depends on the VRAM free at load time, so it varies from run to
run** — and per §1.1 that single number swings GLM's Stage 2 budget between
1536 and 128. That is a sufficient mechanism for the observed instability, and
it is now directly evidenced rather than inferred.

An earlier draft of these notes attributed the instability to timeouts. That was
wrong: the V29.2 calls carried no deadline, so they did not time out — they
simply took as long as they took, which is where the two-day runtime came from.
Timeouts are a real hazard that V30 now bounds, but they were not the mechanism
behind the differing accuracies.

### 1.3 A failed call was scored as a model decision

The Ollama call had **no timeout at all**, and a failure returned the string
`"Error: ..."`. No verdict could be parsed from it, so the session silently
became an ML-majority fallback — counted as the model's own answer.

**Fixed by:** every call now carries a deadline (`LLM_CALL_TIMEOUT_SEC`, 300 s).
A missed deadline is recorded as a distinct `verdict_source = 'llm_error'`,
excluded from the behavioural metrics, and reported under its own column with a
**NOT PUBLISHABLE** banner when present.

### 1.4 A timeout was being disguised as a capability problem

`_call` caught *every* exception around `think=True` and retried without
thinking. So a timeout was silently reclassified as "this model can't do
thinking" and never surfaced. Only a genuine unsupported-feature error now
disables the channel; a transport fault propagates and is recorded.

### 1.5 Model selection

Measured on the target machine (Quadro M4000, 8 GB):

| model | size | residency | verdict |
|---|---|---|---|
| `llama3:latest` | 5.2 GB | 100% GPU, ctx 8192 | usable |
| `glm4:latest` | 5.3 GB | 100% GPU, ctx 8192 | usable |
| `glm-4.7-flash:latest` | 19 GB | 67%/33% CPU/GPU | 2.4x the card — never fits |
| `qwen3.5:latest` | 6.1 GB weights / 10.3 GB loaded | **2% GPU** | weights fit; weights + 8k KV cache do not |

`qwen3.5` is the important one, and it needs care: `ollama list` reports
**6.1 GB**, which is the weights on disk, while `/api/ps` reported a **10.3 GB**
footprint — weights plus the KV cache at `num_ctx 8192`. The weights alone fit
in 8 GB; the loaded model does not fit in the 6.3 GB that was free. So this is
not "larger than the card": it is recoverable by freeing the remaining VRAM, or
by halving `num_ctx`, which roughly halves the cache.

What is not recoverable is the past data. Every previous Qwen result, including
the 1.0000, was produced by a model running at ~2% GPU residency. That does not
make the outputs wrong — CPU inference is still inference — but it is the direct
source of the multi-day runtime, and it means Qwen was never measured under the
same conditions as the other two models.

The advisor in `healthcheck_v34.py` now distinguishes weights from loaded
footprint and states which models fit at 8192, which fit only at 4096, and which
cannot fit at all.

---

## 1.6 The target models are fixed; num_ctx is the lever

The study's three models — `llama3`, `glm-4.7-flash`, `qwen3.5` — are set by the
research question. Results from different models are not comparable, so
swapping one to make a run fit a particular GPU changes what is being measured.
An earlier revision of this file defaulted to `glm4` and `qwen2.5:7b` because
they fit an 8 GB card. That was the wrong trade: it silently altered the study
to suit the hardware. The defaults are back to the targets.

Where a target does not fit, the levers are, in order:

1. **Free VRAM.** Desktop applications held 1.7–7.7 GB on the test machine.
2. **Lower `num_ctx`.** The KV cache scales with the window, so this changes
   the VRAM a model needs *without changing the model*.
   `set EV_IDS_NUM_CTX=6144`, or `healthcheck_v34.py --num-ctx 6144`.
3. **A larger GPU.** `glm-4.7-flash` is 19 GB and needs a 24 GB card.

`num_ctx` has a hard floor, computed by `min_viable_num_ctx()` from the actual
prompt sizes: Stage 2 replays the system prompt, the Stage 1 prompt, the whole
Stage 1 response and the question, and what remains must still hold a verdict.
That floor is **6144**. Below it the budget clamp collapses and the model
returns reasoning with no answer — the original GLM failure, reached by a
different route. Both the runner and the healthcheck refuse to run below it.

A substitution, if one is genuinely unavoidable, is a documented deviation to
be reported in the write-up — not a default.

---

## 2. Three gates, so a broken run costs minutes rather than two days

Run them in order. Each must exit 0 before the next is worth running.

| gate | time | needs | catches |
|---|---|---|---|
| `python selftest_v34.py` | seconds | nothing | verdict/section parsing, provenance, budget arithmetic, SHAP sign, renamed-symbol `NameError`s |
| `python integration_test_v34.py` | ~1 min | nothing | the seven steps wired together: real classifiers, real SHAP, scripted model, 41 assertions |
| `python healthcheck_v34.py --n 50` | minutes | Ollama | VRAM residency, the context actually granted, verdict rate, error rate, and the **projected total hours** |

Neither of the first two needs Ollama, a GPU, or your dataset — the integration
test generates synthetic sessions and trains the seven classifiers on them.

Every unusable run this project has paid for was detectable by one of these
three within minutes of starting:

| version | what went wrong | which gate catches it now |
|---|---|---|
| V25 | a global 900-token cap truncated Qwen's reasoning | selftest (budget arithmetic) |
| V26 | the section parser required a colon → "XAI referenced 0/50" | selftest (section formats) |
| V29 | a helper renamed at call sites but not at its definition | selftest (symbol existence) |
| V29.1 | GLM's Stage 2 on a 128-token floor with thinking on | selftest + healthcheck |
| V29.2 | failed calls silently scored as ML fallbacks | integration test + healthcheck |
| all | granted context varying with free VRAM | healthcheck (granted ctx column) |
| all | model not resident in VRAM → hours per session | healthcheck (projected hours) |

### A note on the healthcheck's own probes

The healthcheck needed two rounds of correction, both the same defect in
different places, and both found by running it rather than by reading it.

**Round one.** One fixed evidence block was used for all six probes, so a normal
session at ratio 1.004 was shown SHAP values pointing toward Attack and an
attack at 1.780 was shown a vote tally of "0 Attack, 4 Normal". Its accuracy
column measured contradiction-resolution, not the task. Its prompt was also
1,445 characters against the study's ~10,900, so it did not exercise the Stage 2
squeeze it exists to detect.

**Round two.** The SHAP block was fixed to track the session, but the RAG and
long-term-memory blocks were left constant and attack-flavoured — so a
ratio-1.004 session was still being shown two paragraphs about energy theft and
a recalled case of meter tampering. The real pipeline picks its RAG query from
the ratio, so it never does this. Llama answered Attack on all six probes under
those conditions, which is not evidence about Llama.

Also corrected in round two: the healthcheck omitted the pipeline's repair call,
so a model that needed one was recorded as never answering; and the Stage 1
instruction asked for a prediction, contradicting the framework's own system
prompt, which reserves the verdict for Stage 2.

Every block now tracks the session, the repair call is included, and
`selftest_v34.py` asserts all of it — 75 assertions — so it cannot regress.
Raw Stage 1, Stage 2 and repair responses are written to
`healthcheck_transcript_<model>.txt` on every run, because diagnosing "no
verdict stated" from a counter alone is guesswork.

**Any correctness figure from a healthcheck run before these fixes should be
discarded.**

### The in-run circuit breaker

Even after the gates pass, `run_classification` stops the run after five
sessions if more than 20% are LLM errors, or if the measured per-session cost
projects past 8 hours for that model. It reports the measured figures and points
at the healthcheck. It does not stop a *slow* run — it stops a *broken* one.

---

## 3. Reporting changes

- **Decision provenance** now has four columns: `stated`, `repaired`,
  `ML fallback`, `LLM error`. Only the first two are the model's own judgement;
  the fourth means no model was involved at all.
- **Transport integrity** is printed *before* any accuracy table, because a
  non-zero error rate makes every number below it a measurement of the GPU.
- **Format compliance** excludes sessions that never reached the model —
  counting a timeout as a formatting failure blames the model for the hardware.
- **XAI faithfulness** reports `n/a` instead of `0.0000` for an empty split. A
  model that got everything right has no incorrect sessions to measure, and
  "faithfulness when wrong = 0.0000" read as a catastrophic finding when it was
  an absent denominator.

---

## 4. What is still open, and is not a code problem

These are experimental-design questions the code cannot settle:

1. **Reproducibility gate.** Re-run Scenario D, seed 42, workers 1, and confirm
   it matches. Until a run reproduces, no comparison between runs means anything.
2. **Qwen's 1.00.** The `ratio > 1.3` oracle also scores 1.0000 on the balanced
   sample. Qwen is tracking dataset separability, not demonstrating superiority.
   Seeds 7, 13 and 99 plus the aggregator are what retire a bare 1.00.
3. **Whether RAG and LTM contribute anything.** Scenario A and Scenario D
   produced byte-identical confusion matrices for Llama and Qwen across three
   runs despite 941 more characters of prompt in A. Before publishing that as a
   finding, confirm `ltm_cases_referenced` and `rag_sources_used` were non-zero —
   otherwise the finding is that they were never live.
4. **The XAI ablation.** `use_xai=False` on the same samples is the only direct
   evidence that SHAP/LIME cause the improvement. It has still not been run.
