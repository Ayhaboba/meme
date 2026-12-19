# MB1: first preregistered archive model bank

Development-only. The first bank scored **29 formulations** and one unconditional control. Huber and MLP hit convergence limits on some heads; 27 non-control methods gave scores without a convergence warning. Counting architectures more broadly, these are related families, not 29 independent statistical tests. No calibration or model searches against the reserved August data. No coin is recommended; the experiment submits no orders.

## Reproduce

Preregistration was committed before results: local `bbbaaa4`, `prereg.json` SHA-256 `35cf34970cb6d0caf7015aabaeda7be040d2c18530dace2726b15acd265d2ab7`. The augmented archive-proxy JSONL must match the pinned digest ending `ce2e`; use the [early July augmentation recipe](sequence-early-augmentation.md) and [corpus audit](sequence-data-audit.md). Write every new attempt to a different aggregate/events path. Dependency versions used were NumPy 2.3.5, scikit-learn 1.8.0 and CPU PyTorch 2.16.0+cpu. The latter is only required for the three `torch_` models.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -m research.marathon_models.run \
  --corpus /path/to/sequence-jul-oct-plus-early-v1.jsonl \
  --out /tmp/mb1.json --events /tmp/mb1.events.jsonl
python3 -m unittest -v research.marathon_models.test_models
```

July fits: 15,962 distinct mints, 11,941 priced conditional-return labels, 13,291 observed outcome-availability labels, and 15,962 joint stress targets. Chronologically earlier October: 6,310 rows to arm or leave the fixed rule in WAIT. Later October: 3,335 rows (2,311 priced, 431 unknown, 593 unfilled), same reused October 15 UTC date; no valid day-block interval and no independent confirmation. Rows with late or absent label evidence are not treated as priced. The 11-second timing embargo was applied uniformly; it removed no rows in this corpus. No raw inputs, weights, account journals or trade IDs are committed.

Market input uses only bins strictly earlier than the decision second. Matching uses prior reserve, activity, hour and same source tier/venue. The universe of opportunity rows, delay, reserves, SOL-denomination tag and costs are still reconstructed archive assumptions; data has neither receipt/proof clock nor verified quote-mint and execution coverage across this sample. A fixed rule requires positive forecast priced PnL and positive forecast **joint** adverse cash, with exit probability ≥.75 conditional on entry. The whole-account validation additionally requires ≥3 priced exits, no unknown lock, base and +2 pp adverse cash better than same-stratum random, adverse cash above WAIT, and positive adverse priced PnL without the biggest winner. Arms only if all pass earlier October. The same chronological $20 account, $0.75 position and modeled fees are used for all methods and 128 Monte Carlo comparisons. Same-second ambiguity cannot release a pending position. Missing exits remain locked; a zero-recovery assumption supplies a stress score, **not an accounting loss**.

## Results

All 30 rows, including the control, locked **WAIT**, thus ended at $20 in the frozen policy; an empty random comparison cannot show an advantage. The third and fourth columns below show the unfunded shadow of the pre-fixed formula on the reused October date, **including models that did not arm**. This diagnoses the gate; it is not a list of selected strategies. Brier is for conditional exit availability; MAE is conditional net-return fraction, not whole-account PnL.

| Formulation | Formulation detail | Late Brier | Late priced MAE | Shadow signals | Shadow base free $ | Frozen action |
|---|---|---:|---:|---:|---:|---|
| constant_mean | unconditional prior (control) | 0.135570 | 0.308041 | 0 | 20.000000 | WAIT |
| ols | unpenalized linear projection | 0.139361 | 0.310932 | 0 | 20.000000 | WAIT |
| ridge | L2 linear shrinkage | 0.139321 | 0.310626 | 0 | 20.000000 | WAIT |
| lasso | L1 sparse linear shrinkage | 0.136866 | 0.308010 | 0 | 20.000000 | WAIT |
| elastic_net | mixed L1/L2 linear shrinkage | 0.137399 | 0.308502 | 0 | 20.000000 | WAIT |
| huber | Huber product location | 0.157183 | 0.305107 | 11 | 19.679676 | WAIT |
| lad | median pinball product location | — | 0.305279 | 0 | 20.000000 | WAIT |
| bayes_ridge | empirical-Bayes shared prior precision | 0.139255 | 0.308808 | 0 | 20.000000 | WAIT |
| ard | empirical-Bayes feature-wise precisions | 0.137275 | 0.308041 | 0 | 20.000000 | WAIT |
| pls | supervised cross-covariance factors | 0.139449 | 0.309825 | 0 | 20.000000 | WAIT |
| pcr | unsupervised principal components regression | 0.138031 | 0.310111 | 0 | 20.000000 | WAIT |
| spline_gam | spline additive response | 0.134253 | 0.309974 | 1 | 20.000000 | WAIT |
| quadratic | global second-order interactions | 0.132762 | 0.317237 | 77 | 21.154572 | WAIT |
| cart | recursive single regression partition | 0.133184 | 0.314644 | 14 | 20.188880 | WAIT |
| random_forest | bagged split-optimized partitions | 0.128968 | 0.313427 | 63 | 19.272816 | WAIT |
| extra_trees | random-threshold partition ensemble | 0.130260 | 0.310644 | 10 | 19.250000 | WAIT |
| hist_boost | additive histogram gradient trees | 0.129427 | 0.312175 | 78 | 19.389471 | WAIT |
| adaboost_r2 | adaptive loss-reweighted partitions | 0.126724 | 0.328116 | 567 | 19.998125 | WAIT |
| knn | inverse-distance local regression | 0.135922 | 0.310742 | 74 | 18.383071 | WAIT |
| nystrom_krr | approximate Gaussian-kernel ridge | 0.134045 | 0.310832 | 1 | 21.917475 | WAIT |
| gaussian_mixture | soft mixture-regime posterior means | 0.137480 | 0.308157 | 0 | 20.000000 | WAIT |
| hierarchical_bins | partial pooling over fixed market state bins | 0.134438 | 0.310204 | 41 | 17.410033 | WAIT |
| markov_state2 | order-2 discrete transition/readout | 0.135570 | 0.309740 | 0 | 20.000000 | WAIT |
| isotonic | nonparametric monotone state-score regression | 0.137554 | 0.308637 | 2 | 19.250000 | WAIT |
| mlp | trainable dense nonlinear network | 0.134393 | 0.309275 | 0 | 20.000000 | WAIT |
| random_temporal_conv | fixed random multiscale temporal convolution + trainable readout | 0.134241 | 0.310392 | 2 | 19.768969 | WAIT |
| ordinal_gaussian_nb | Gaussian generative classification with discretized response moments | 0.135570 | 0.327321 | 26 | 20.365499 | WAIT |
| torch_cnn | trainable temporal convolution + masked pooling | 0.136034 | 0.309732 | 1 | 20.349807 | WAIT |
| torch_gru | gated recurrent sequence regression | 0.135936 | 0.310440 | 0 | 20.000000 | WAIT |
| torch_transformer | causally masked self-attention sequence regression | 0.133801 | 0.310958 | 0 | 20.000000 | WAIT |

* Quadratic shadow looks materially positive late ($21.1546 base, $20.9896 adverse; maximum-one-winner subtraction still leaves $0.8451 adverse **priced** PnL). But the earlier validation account fell to $18.5964 ($18.5664 adverse): 2 priced exits, one locked unknown, and some exact-sized random strata had no alternatives. No threshold was changed to promote it.
* Nyström shadow shows $21.9175 on exactly one later priced trade. Without that winner its priced gain is $0. Earlier validation locked the only bought position and ended at $19.25. It is not evidence of edge.
* CNN ended validation at $21.3101, but had only 2 priced exits, short of the frozen minimum. It had one late shadow exit ($20.3498 base, leave-best priced $0). Transformer predicted zero fixed-formula signals and stayed in WAIT.
* AdaBoost.R2's $0.126724 Brier score was below the unconditional 0.135570, but its MAE was higher (0.328116 vs 0.308041), and the earlier whole-account gate failed. A calibrated-looking availability number alone is not authorization for a trade. Do not rank methods economically by MAE or by this Brier.
* LAD is a conditional median (not a mean) diagnostic, so its availability head is not interpreted as a probability and it cannot arm. Conservative reporting also flags the nonconverged Huber/MLP head solves; don't interpret those rankings as settled.

API and architecture references: [scikit-learn supervised learning](https://scikit-learn.org/stable/supervised_learning.html), [Attention Is All You Need](https://arxiv.org/abs/1706.03762). The neural implementations here are deliberately small research baselines, not replications of the paper's training setup, and the mathematical methods do not establish trading profitability.
