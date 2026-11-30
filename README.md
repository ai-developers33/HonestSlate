# HonestSlate Reproducibility Repository & Electronic Supplement

Article: HonestSlate: Adaptive Ranking Optimization for Trustworthy and Resilient Personalized Recommendation

Journal: Journal of King Saud University – Computer and Information Sciences (Springer Nature)

Keywords: Recommender systems · Personalized recommendation · User satisfaction modeling · Group fairness · Dynamic slate sizing · Uncertainty quantification

Online Resource 2 contains the anonymous executable code, declared configurations, all recorded V5.3 run checkpoints, and analysis outputs supporting the manuscript. Online Resource 1 contains the mathematical supplement. Online Resource 3 is a separate copy of the combined per-seed metrics CSV.

## What is included

The seven suites contain 1,835 completed method-run records and 1,755 distinct experiment identities. The 80 nominal configurations repeated in the measured alpha grid are retained and are not additional independent replications. Every scientific source file and the evaluation runner are byte-identical to those used for the reported executions. Each checkpoint retains source, configuration, runtime, and data hashes.

The initial five-seed synthetic study and the later fixed 20-seed follow-up remain separate. The follow-up was planned after inspection of the initial study, with its own declared seeds and fixed sample size; neither study is pooled with the other. Previously examined real-data splits remain reevaluation evidence, not new untouched confirmation.

Author-identifying files, original manuscript archives, private title/declaration information, and document-generation utilities are not included. The three small files in `results_v5_jksu/main_eval/` are preserved historical metric fixtures required by the unchanged reporter and its before/after regression tests. Their earlier claims are superseded by V5.3. No historical manuscript is included.

## Verify and install

Run from the extracted `honestslate_review` directory:

```bash
python scripts/verify_reviewer_package.py
python -m pip install -r requirements_v53_recorded.txt
python -m unittest discover -s tests -p 'test_v53_*.py' -v
```

The recorded environment used Python 3.12.14. `requirements_v53_recorded.txt` records the observed direct dependencies; it is not a platform-independent transitive lock. `requirements.txt` gives permissive minimum dependencies. The anonymous package contains 28 pipeline, certificate, and reporting regression tests. The separate manuscript-consistency tests are part of document preparation and are not included here.

The checksum verifier should run before modifying or regenerating files. New output directories are used below so the archived outputs remain intact. Original execution paths in provenance are retained; the reporter resolves packaged checkpoints relative to the supplied manifest and does not require the original machine's paths.

## Recompute summaries without downloading datasets

All recorded checkpoints are present, so the tables and uncertainty analyses can be regenerated directly:

```bash
python scripts/summarize_v53_results.py --manifest results_v53/main_bandit/manifest.json --out-dir reproduced_summaries/main_bandit --n-boot 1000
python scripts/summarize_v53_results.py --manifest results_v53/session/manifest.json --out-dir reproduced_summaries/session --n-boot 1000
python scripts/summarize_v53_results.py --manifest results_v53/backbones/manifest.json --out-dir reproduced_summaries/backbones --n-boot 1000
python scripts/summarize_v53_results.py --manifest results_v53/fresh_synthetic/manifest.json --out-dir reproduced_summaries/fresh_synthetic --n-boot 1000
python scripts/summarize_v53_results.py --manifest results_v53/followup_synthetic/manifest.json --out-dir reproduced_summaries/followup_synthetic --n-boot 1000 --study-protocol configs/v53_followup_confirmation_protocol.json --study-label followup_synthetic_20
python scripts/summarize_v53_results.py --manifest results_v53/exploratory/manifest.json --out-dir reproduced_summaries/exploratory --n-boot 1000
python scripts/summarize_v53_results.py --manifest results_v53/matched_coverage/manifest.json --out-dir reproduced_summaries/matched_coverage --n-boot 1000
```

These commands regenerate analyses from stored execution outputs; they do not rerun learning. Summary provenance paths change when the package is relocated. Numeric results should be compared by task, method, seed, backbone, feedback mode, and alpha, not by path or whole-file hashes of regenerated summaries.

## Obtain raw inputs and rerun learning

Raw datasets are obtained from their original providers or checksum-verified mirrors rather than redistributed here. Sources and data construction notes appear in `configs/V53_DATA_ACQUISITION.md`. The downloader verifies all ten original raw-file hashes and sizes.

```bash
python scripts/download_v53_data.py --data-dir ../real_data
python scripts/download_v53_data.py --data-dir ../real_data --verify-only
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python scripts/run_v53_evaluation.py --data-dir ../real_data --out-dir rerun_results/main_bandit --datasets kuairec mind ml-1m jester synthetic --seeds 42 43 44 45 46 --backbones mf --feedback-modes bandit_dr --methods all --workers 2
python scripts/run_v53_evaluation.py --data-dir ../real_data --out-dir rerun_results/session --datasets kuairec mind ml-1m jester synthetic --seeds 42 43 44 45 46 --backbones mf --feedback-modes session_act --workers 2
python scripts/run_v53_evaluation.py --data-dir ../real_data --out-dir rerun_results/backbones --datasets kuairec mind ml-1m jester synthetic --seeds 42 43 44 45 46 --backbones seq_attn lightgcn --feedback-modes bandit_dr --workers 2
python scripts/run_v53_evaluation.py --data-dir ../real_data --out-dir rerun_results/fresh_synthetic --datasets synthetic --seeds 20042 20043 20044 20045 20046 --backbones mf --feedback-modes bandit_dr session_act --cohort fresh_synthetic_confirmation --workers 2
python scripts/run_v53_evaluation.py --data-dir ../real_data --out-dir rerun_results/followup_synthetic --datasets synthetic --seeds 30042 30043 30044 30045 30046 30047 30048 30049 30050 30051 30052 30053 30054 30055 30056 30057 30058 30059 30060 30061 --backbones mf --feedback-modes bandit_dr --cohort fresh_synthetic_confirmation --workers 2
python scripts/run_v53_evaluation.py --data-dir ../real_data --out-dir rerun_results/exploratory --datasets lastfm amazon-games amazon-music --seeds 42 43 44 45 46 --backbones mf --feedback-modes bandit_dr session_act --workers 2
python scripts/run_v53_evaluation.py --data-dir ../real_data --out-dir rerun_results/matched_coverage --datasets kuairec mind ml-1m jester --seeds 42 43 44 45 46 --backbones mf --feedback-modes bandit_dr --alphas 0.03 0.05 0.07 0.10 0.14 0.20 --workers 2
```

The default four methods are HonestSlate, Group-Direct, DualHead, and Group-Watch; the main suite explicitly requests all thirteen methods. Run suites sequentially; reduce workers to one on memory-constrained machines. Apply the summary commands above to the new manifests after execution, retaining the separate follow-up protocol and study label. A changed runtime produces a new execution identity, and measured latency is environment dependent.

## Interpretation

`coverage_pct` is a compatibility field: served coverage after probes for Bandit-DR, initial calibrated-slate coverage for Session-Act. Explicit initial and final coverage fields distinguish the two. Primary coverage and ranking measurements use actionable post-warm-up rounds. All-round exposure includes non-actionable rounds and full-pool probes; whole-stream exposure additionally includes startup. The first 20% of the stream uses 35% probing; 6% is the nominal later budget.

The observable martingale certificates describe realized coverage within one declared finite stream under their stated assumptions. They do not establish a 90% groupwise floor, future-population coverage, or validity under slate-dependent overload. Bootstrap intervals retain paired observations and recompute the worst group; their uncertainty is conditional on recorded adaptive trajectories. Holm families, denominators, attainable target ranges, and Monte Carlo resolution are explicit in the saved reports.

MIND satisfaction is a constructed proxy rather than observed dwell-time satisfaction. Jester exposure/click labels are constructed from ratings. Sampled unobserved items in MovieLens and Amazon receive zero replay outcomes by protocol. The study remains an offline replay evaluation with these limitations.
