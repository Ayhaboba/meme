# MB2: 24 further preregistered archive model formulations

**24 of 24 formulations scored; no fit warnings or run errors; all 24 froze WAIT.** With [MB1](marathon-models.md), that is **53 model formulations plus one unconditional prior**, not 53 independent hypotheses or unrelated architecture families. Two MB1 models scored with convergence warnings. July was fitting data, earlier October 15 determined whether a fixed policy could arm, and later October 15 was reused diagnostic data. No independent economic confirmation. No sealed August files read, no production weights changed, no orders.

Local preregistration commit `2ab8a1a696542befc646120aaf82c9c14ee02de4`, `prereg2.json` SHA-256 `b413b6b5de56bc062bc0a395510fb4e8a761e0561a97e5bae638ead5453d1bf7`. MB2 targets were chosen with knowledge of the MB1 development result; MB2 rules were locked before MB2 outcomes, not a clean global holdout. Same pinned corpus, strict prior feature/depth matrix, label and timestamp cutoffs, fees, position / account, matched random and WAIT criteria as MB1. Auxiliary July calibration splits in pair rank and signed-smearing require a full 11-second label embargo. The archived survival formulations model whether a **future archive observation** appears by the pre-fixed 5–8s window after entry; this is not time-to-fill, nor proof that a live quote was usable. Known round-trip value, closed-exit probability conditional on entry, and zero-recovery joint stress are separate; an unknown lock is not realized PnL. The lower expectile is a downside location, not a calibrated mean or probability, so it remains diagnostic.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -m research.marathon_models.bank2 \
  --corpus /path/to/sequence-jul-oct-plus-early-v1.jsonl \
  --out /tmp/mb2.json --events /tmp/mb2.events.jsonl
python3 -m unittest -v research.marathon_models.test_models research.marathon_models.test_bank2
```

All models are displayed below, not only later winners. Late shadow is the predeclared formula replay **without** arming and never alters the frozen classification.

| Formulation | Math | Late Brier | Late priced MAE | Shadow signals | Shadow base free $ | Frozen action |
|---|---|---:|---:|---:|---:|---|
| hurdle_logit | factorized entry and conditional quote-hurdle probabilities | 0.139774 | 0.310518 | 0 | 20.000000 | WAIT |
| competing_multinomial | joint competing three-state softmax | 0.140111 | 0.310518 | 0 | 20.000000 | WAIT |
| split_tail_severity | joint four-state logits with conditional positive/negative severities | 0.140069 | 0.309814 | 3 | 20.170684 | WAIT |
| cumlogit_severity | multiple cumulative logits with noncrossing ordered probabilities | 0.135570 | 0.310598 | 0 | 20.000000 | WAIT |
| pooled_logit_hazard | person-period discrete-time logistic survival | 0.141507 | 0.310518 | 9 | 19.762520 | WAIT |
| product_limit_hazard | regime-stratified product-limit survival with pooled risk sets | 0.134199 | 0.310518 | 1 | 19.964578 | WAIT |
| aalen_hazard | time-varying additive risk increments | 0.139260 | 0.310518 | 7 | 19.695228 | WAIT |
| cox_breslow | proportional hazards partial likelihood with Breslow ties | 0.133688 | 0.310518 | 0 | 20.000000 | WAIT |
| student_t_location | heavy-tailed Student-t ridge location via IRLS | 0.157185 | 0.305335 | 21 | 19.631501 | WAIT |
| lower_expectile | asymmetric downside expectile; diagnostic only | — | 0.306046 | 0 | 20.000000 | WAIT |
| signed_log_smear | signed log error plus residual distribution bias correction | 0.150789 | 0.309077 | 0 | 20.000000 | WAIT |
| local_linear | first-order moving weighted least squares | 0.135549 | 0.316686 | 289 | 19.075563 | WAIT |
| supervised_rbf | explicit center RBF network with supervised output | 0.136328 | 0.308646 | 0 | 20.000000 | WAIT |
| projection_pursuit | iterative supervised nonlinear single-index addends | 0.138364 | 0.310225 | 0 | 20.000000 | WAIT |
| pairwise_rank | pairwise preference likelihood plus disjoint tail calibration | 0.139597 | 0.310641 | 0 | 20.000000 | WAIT |
| latent_hmm | Baum–Welch discrete latent tape state filtered before decision | 0.136186 | 0.308683 | 0 | 20.000000 | WAIT |
| recurrent_reservoir | fixed recurrent fading-memory reservoir readout | 0.133425 | 0.308173 | 0 | 20.000000 | WAIT |
| kalman_trend | local-linear dynamic state-space filter readout | 0.136436 | 0.308713 | 0 | 20.000000 | WAIT |
| haar_sparse | multiscale orthogonal contrasts plus sparse response basis | 0.133616 | 0.308678 | 0 | 20.000000 | WAIT |
| sparse_dictionary | unsupervised sparse dictionary code and trained readout | 0.138638 | 0.310694 | 0 | 20.000000 | WAIT |
| matern_gp | subsampled Matérn Gaussian-process posterior | 0.145214 | 0.330920 | 178 | 14.566025 | WAIT |
| joint_group_lasso | multihead shared support via group-lasso proximal loss | 0.136841 | 0.308566 | 0 | 20.000000 | WAIT |
| deep_sets | learned permutation-invariant set encoder | 0.133539 | 0.312329 | 0 | 20.000000 | WAIT |
| decay_rnn | learned continuous-time exponential state decay and event update | 0.139820 | 0.311283 | 0 | 20.000000 | WAIT |

## What separated a promising shadow from a policy

* Split-tail severity had $21.2999 earlier and $20.1707 later in the unarmed shadow. Earlier cash came from only **one** priced exit (three required); later there were two priced exits and its adverse priced PnL minus its best priced trade was **−$0.05245**. It did not arm.
* The local-linear shadow signaled 289 times on the late section but left only $19.0756 free. The Matérn GP shadow signaled 178 and left $14.5660 free. More signals were not useful on this reused sample.
* The recurring and set-based neural learners did not issue signals under the fixed gate. Their architecture is not evidence that the underlying market data has predictive advantage.
* The rerun after strengthening the within-July embargo preserved 23 of 24 prediction digests byte-for-byte; only signed-log smearing changed numerically. Its zero late signals and all 24 WAIT decisions were unchanged.
* This archive has just one reused late day, modeled cost and unverified timely quote provenance. Do not select anything here for execution or claim a confidence interval. A fresh, causally verified multiday tape would be necessary before reopening the question.

Method background: [Cox, Regression Models and Life-Tables](https://doi.org/10.1111/j.2517-6161.1972.tb00899.x) and [Zaheer et al., Deep Sets](https://proceedings.neurips.cc/paper/2017/hash/f22e4747da1aa27e363d86d40ff442fe-Abstract.html). These are adapted model formulations, not replication of those papers' empirical settings.
