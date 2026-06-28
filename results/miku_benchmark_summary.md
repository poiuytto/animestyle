# ASRSE Miku Benchmark Summary

**Date**: 2026-06-19

This document closes the current Miku benchmark phase. The purpose of this
phase was not to build a final universal artist-retrieval model, but to answer
whether the repaired Miku-centered Pixiv dataset can support a useful ASRSE
style encoder and reference-selection protocol for the AIGC route.

## Benchmark Scope

Dataset:

```text
D:\Coding\illustration\data\miku_dataset
```

Protocol:

| Item | Value |
|------|------:|
| Images | 2858 |
| Artists | 178 |
| Train artists | 106 |
| Test artists | 72 |
| Gallery images | 615 |
| Query images | 463 |
| Split | deterministic artist-holdout |
| Split seed | 2021 |

The dataset is Miku-centered but not Miku-only. At least half of the images are
Miku illustrations, while each selected artist also has non-Miku works when
available. This makes the benchmark useful for testing whether the encoder can
separate artist style from shared character identity.

## Frozen Results

### Training Recipe

The best trained encoder is:

```text
M3_epochs60 = WR-Triplet + PK(16,4), 60 epochs, milestones [30,45]
```

| Run | Change | mAP | R@1 | R@5 | R@10 | Decision |
|-----|--------|----:|----:|----:|-----:|----------|
| M0_rebaseline | 30-epoch baseline | 24.11% | 40.17% | 62.85% | 72.14% | repaired baseline |
| M3_epochs60 | 60 epochs | 25.60% | 43.20% | 65.23% | 74.73% | best trained encoder |
| M6_pk8x8_epochs60 | PK(8,8), 60 epochs | 24.87% | 42.76% | 64.79% | 74.95% | weaker than M3 |
| M7_batchhard_epochs60 | batch-hard, 60 epochs | 25.42% | 42.55% | 64.58% | 72.35% | reject vs M3 |
| M8_epochs90 | 90 epochs | 25.16% | 41.04% | 65.23% | 73.65% | over-training / top-1 regression |

Training-side conclusions:

- Extending the baseline recipe to 60 epochs is the only clearly useful
  training-side improvement.
- PK(8,8) helps early but does not beat PK(16,4) at 60 epochs.
- Batch-hard Triplet is not better than WeightedRegularizedTriplet at 60
  epochs.
- RandomErasing p=0.5 should be rejected.
- 90 epochs hurts top-1 and should not be continued.

Training recipe ablation is therefore stage-complete. Further small
optimizer/loss/sampler tweaks are not a priority.

### Inference And Ranking

The best deployable ranking protocol is:

```text
M3 + multiscale + hybrid_singlequery_top1_multiscale
```

| Mode | mAP | R@1 | R@5 | R@10 | Role |
|------|----:|----:|----:|-----:|------|
| M3 baseline | 25.60% | 43.20% | 65.23% | 74.73% | trained encoder reference |
| multiscale | 28.14% | 48.60% | 66.95% | 75.59% | broad candidate pool |
| single-query rerank | 31.95% | 49.46% | 63.07% | 69.33% | narrow top-1/mAP setting |
| hybrid top1 | 28.26% | 49.46% | 66.95% | 75.38% | deployment default |

Inference-side conclusions:

- Multiscale embedding is the strongest simple inference improvement. It gives
  +2.54pp mAP and +5.40pp R@1 over M3 baseline.
- Horizontal flip TTA is not useful; it damages R@1.
- Full single-query re-ranking is credible and not dependent on query-query
  transductive information, but it narrows the candidate pool.
- Hybrid top1 keeps the single-query re-ranking R@1 gain while preserving the
  multiscale R@5 and nearly all of its R@10.

Recommended use:

```text
general reference retrieval:
  hybrid_singlequery_top1_multiscale

broad candidate exploration:
  multiscale

offline mAP-focused analysis:
  full single-query rerank
```

## Failure Analysis

The failure analysis shows that remaining errors are not mainly caused by the
ranking rule.

Hybrid top1 vs multiscale:

| Transition | Count |
|------------|------:|
| stable_hit | 208 |
| persistent_fail | 217 |
| rescued | 21 |
| regressed | 17 |

Hybrid top1 is a small positive intervention: it rescues 21 query images and
regresses 17, for a net +4 top-1 queries.

### Miku Queries Are Harder

| Mode | Query Type | Queries | AP | R@1 |
|------|------------|--------:|---:|----:|
| hybrid top1 | miku | 231 | 24.65% | 44.16% |
| hybrid top1 | other | 232 | 31.85% | 54.74% |

The shared Miku character identity makes artist-style discrimination harder.
This is a core property of the benchmark and should be reported explicitly.

### Dataset Size Matters

| Dataset Images Per Artist | Artists | Queries | Weighted R@1 |
|---------------------------|--------:|--------:|-------------:|
| 0-5 | 5 | 9 | 11.11% |
| 6-10 | 15 | 56 | 37.50% |
| 11-15 | 17 | 94 | 39.36% |
| 16+ | 35 | 304 | 55.92% |

The full benchmark should remain the main result, but a reliable-subset report
for artists with at least 16 images is useful for separating model weakness
from low-support evaluation noise.

### Persistent-Fail Artists Likely Include Style Drift

Manual inspection suggests that some persistent-fail artists have large
intra-artist style variation. A plausible cause is long collection time span:
older and newer works by the same artist may differ substantially in linework,
color, rendering, composition, and subject treatment.

This changes the interpretation of persistent failures:

- They should not all be treated as simple label noise.
- Some are legitimate hard cases: the benchmark asks the encoder to connect an
  artist across style periods.
- If an artist's style drift is too large, the benchmark may be measuring
  chronological style consistency rather than only artist identity.

Therefore, persistent-fail artists should be annotated rather than removed by
default. A future version can add metadata such as upload year or style-period
clusters, but this should not block the current benchmark closure.

### Confusions Are Diffuse

| Mode | Top-1 Misses | Top-10 Confusion Count | Top-10 Share |
|------|-------------:|-----------------------:|-------------:|
| baseline | 263 | 22 | 8.4% |
| multiscale | 238 | 21 | 8.8% |
| hybrid top1 | 234 | 21 | 9.0% |

The errors are not dominated by a few duplicate or near-duplicate artist
pairs. Cleaning a small number of confusions will not materially solve the
benchmark.

## Closed Decisions

The following decisions are frozen for this benchmark phase:

| Topic | Decision |
|-------|----------|
| Best trained checkpoint | `M3_epochs60_asrse_best.pt` |
| Deployment ranking | `multiscale + hybrid_singlequery_top1` |
| Broad candidate ranking | `multiscale` |
| mAP-focused offline ranking | full single-query rerank |
| Training recipe search | stop |
| Ranking variant search | stop |
| Persistent-fail handling | document and annotate; do not delete by default |
| Next improvement axis | content-controlled style learning or style-focused views |

## How To Use This In The AIGC Route

For v141 and later reference-selector work, use Miku benchmark findings as a
selector-validation layer, not as the final reference source.

Recommended selector logic:

```text
1. Encode candidate references with M3 multiscale.
2. Apply hybrid_singlequery_top1 when choosing the first reference.
3. Use multiscale order for secondary candidates.
4. Keep leakage-aware visual checks before downstream use.
```

The benchmark supports reference selection and analysis. It does not by itself
solve downstream image editing or generation tasks.

## Remaining Limitations

These limitations should be stated if the benchmark is used in a report:

- Single training seed for most trained checkpoints.
- Artist-holdout split is deterministic but not repeated across multiple
  random splits.
- No upload-time metadata is currently used, so style-period drift is not
  explicitly controlled.
- Miku-centered content is intentionally challenging but can overweight
  character-content similarity.
- Pixiv artist names in some local terminal displays may appear mojibake,
  though the JSON/CSV files parse correctly as UTF-8.

## Recommended Next Work

Do not continue local recipe or ranking ablations for this benchmark.

The next meaningful experiments are:

1. **Reliable subset report**: compute official metrics for all artists and for
   artists with at least 16 images.
2. **Persistent-fail audit**: annotate whether failures are due to style drift,
   mixed media, manga/text-heavy works, collaborations, or low-quality images.
3. **Content-controlled metric learning**:
   - Miku-vs-Miku hard negatives.
   - Same-artist miku/other positive pairs.
   - CID-balanced PK sampling.
   - Separate miku-query and other-query metrics.
4. **Style-focused views**:
   - Full image + multiscale.
   - Local texture/line/color crops.
   - Fusion only if it improves Miku-query results without hurting R@5/R@10.

## Source Documents

```text
docs/asrse_miku_ablation_results.md
docs/asrse_miku_failure_analysis.md
docs/asrse_ablation_experiment_plan.md
docs/miku_dataset_audit_2026_06_15.md
```
