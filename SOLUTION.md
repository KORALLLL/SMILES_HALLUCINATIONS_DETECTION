# SOLUTION - SMILES-2026 Hallucination Detection

Detect whether a small language model's answer is hallucinated or truthful using the model's own hidden states.

Final predictions are in [`predictions.csv`](predictions.csv).

## IMPORTANT - DETERMINISM

1. Different gpu architectures (ada lovelace vs blackwell vs something else) have different matmul tiles. To make it fully reproducible, please, use Ada lovelace GPUs, e.g. RTX 40 series, RTX 2000/4000/4500/5000/5880/6000 ADA, L4/l40/l40G/l40cnx. I find it on wiki, but it would be great if you can use rtx 4070 ti super.
2. I use 48 threads. If you you less, it may affect determinism. 
3. HistGradientBoosting in sklearn has documente non-determinism :(
4. Cuda, cuDNN versions. Please, If possible, use CUDA 13.0. 

overall: I run this code on my machine 11 times and obtain determenistic results. Please, if you have any problems, contact me via application mail. reserve contact tg: KORALLLL

## Results

| Checkpoint | Accuracy | F1 | AUROC |
|---|---:|---:|---:|
| Majority-class baseline | 70.10% | 82.42% | - |
| HallucinationProbe (test) | 75.62% | 83.95% | 77.50% |
| HallucinationProbe (train) | 90.96% | 92.60% | 96.44% |


## How to run

```bash
git clone <repo_name>
pip install -r requirements.txt
python solution.py
```

Python 3.10, CUDA 13.0, ~10 min on RTX 4070 Ti Super.

## `aggregation.py`. total feature size is 7333

Four blocks per sample:

1. Last token's embedding at layers 12, 16, 20, 24 that was concatenated. Intermediate layers have a lot of important information for different kinds of tasks, so it was also helpful for hallucination detection.
2. Mean-pool over the last 64 tokens at the same four layers.  It gives me the biggest improve over ablation, but not so high in absolute values (+0.025 AUROC).
3. Trajectory of the last token across layers (74 dims): one more feature layers over existed ones, e.g.  L2 norms, consecutive-layer cosines, max over abs activations.
4. Enrichment block (91 dims): top-8 eigenvalues + log-sum + log-det of the Gram matrix of the last-64 embeddings, at layers {16, 20, 24}; within-response coherence at layer 24 - cosines, effective dim, response length; logit-lens - `lm_head` applied to every layer's last-token state, max log-prob and entropy of the next-token distribution.




## `probe.py`

Six common learner with an addition meta-learner to deal all of them:

| # | Learner | View |
|---|---|---|
| L1 | LR(C=1e-3) + PCA(32) | baseline 7242 |
| L2 | LR(C=1e-3) + PCA(128) | baseline 7242 |
| L3 | HistGradientBoosting(max_depth=4) | full 7333 |
| L4 | Nystroem RBF(200) + LR | baseline to PCA(64) |
| L5 | MLP(64 hidden) | baseline to PCA(64) |
| L6 | LR(C=1.0) | enrichment 91 |

`fit()` runs cross validation with 5 folds. It needed to obtain a matrix of probes that are out of fold. Then it fits the logistic regression for meta learner on it, and picks the best threshold on F1 metric. Threshold tuning is inside `fit()` in this file, because the `fit()` in `solution.py` only calls `fit()`, not `fit_hyperparameters`.

## `splitting.py`

Stratified 5-fold cross validation - common colution. The probe tunes a thresholds, because using of an outer val split could lead to data wasting. With `idx_val = None`, the metrics per each folde (check `results.json`) match what `predictions.csv` was produced from. I trained the final probe on all the samples, that was provided in this repo.

## Ablations

Aggregation (single LR, PCA=128):

| Aggregation | dim | AUROC |
|---|---:|---:|
| `last_L24` | 896 | 0.6958 |
| `last_all` | 21504 | 0.7055 |
| `tail64_multi4` | 3584 | 0.7051 |
| `last_plus_tail64_multi4` | 7168 | 0.7256 |
| `last_plus_tail64_multi4_traj` (baseline block) | 7242 | 0.7287 |
| `fullmean_multi4` (mean over ALL tokens) | 3584 | 0.6461 |

`last_L24`: There was used only the last hidden layer for the last token. Naive approach, poor results, I think.

`last_all`: There was used evary transormer layer. From each of this there last token was used. Last tokens from wach layer were stacker. I thought, that using each layer would be mor beneficial, however, some layers mostly add noise, that doesn't help to identify hallucinations.

`tail64_multi4`: simple mean over the last 64 tokenvs over selecters 4 layers. There was used only 4 layers, but results pretty the same as in a prevous setup. As I mentioned, there was some noise.

`last_plus_tail64_multi4`: simple conctenation of `last_L24` and `tail64_multi4`. They complementary, but concateantion of them give notable perfomance boost, surpisingly.

`last_plus_tail64_multi4_traj`: similar to the previous one, but there have been added trajectory features, see block 3 earlier in section related to `aggregation.py`. Small enhancemente

`fullmean_multi4`: mean poolint over the whole sequence, even over the prompts. I guess, prompt token drown the signal it this is why this result is not good.


Stacking vs single LR:

| Probe | AUROC | Acc |
|---|---:|---:|
| Single LR + PCA(32) on baseline | 0.7639 | 0.7504 |
| Single LR on all 7333 features | 0.7636 | 0.7489 |
| Stacked ensemble | 0.7752 | 0.7547 |

`Single LR + PCA(32) on baseline`: a single tuned logreg on the 7242 base features. This is a good sinle-model baseline

`Single LR on all 7333 features`: the same logreg, but with added 91 enrichment features that were been added directly. Slightly worse, but it's hard to judge because of the small sample size. Basing on this, treat such feature as not lenearly useful.

`Stacked ensemble`: 6 base learners with a logreg meta. A classic kaggle approach, that is useful. +1.1 AUROC over the the single logreg. If we drop any single learner, it will costs 0.002 to 0.005 AUROC, the benefit is spread across all the ansemble models,



## What didn't work :(

1. Per-layer ensemble. Stacking layers gave 0.7028–0.7060, worse than diverse learner types.
2. balanced class weight 
3. 70/15/15 split instead of cross validation
4. Outer val + `fit_hyperparameters` threshold. 83 samples too small to pick a threshold on. Test accuracy dropped to 72.57% vs 75.04%(inner-CV tuning).
5. EigenScore alone. ~0.61 AUROC. Only useful inside the stack. It based on my hallucination research. Eigen values can help to describe the nature of hallucination, however they can't be used for autonomous hallucination detection. 
