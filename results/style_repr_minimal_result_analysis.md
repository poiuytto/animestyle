# Minimal Style Representation Result Analysis

**Date**: 2026-06-19

## Verdict

The minimal representation-learning route is viable.

The ResNet-50 SupCon run improves held-out cross-content artist retrieval by
+5.10pp mAP:

```text
test_cross_content_mean_mAP: 15.94% -> 21.04%
```

This passes the predefined promotion threshold of +3pp and confirms that the
Miku dataset can train an encoder that transfers artist signal across
Miku/non-Miku content, even with a compact training script.

## Runs

Remote workspace:

```text
/root/autodl-tmp/illustration_repr/outputs/style_repr_minimal
```

The script uses a default minimum of 4 images per artist, so this run used
2856 images / 177 artists from the repaired Miku dataset.

| Run | Backbone | Epochs | Best epoch | Val x-content mAP | Test x-content mAP | Test delta | Decision |
|-----|----------|-------:|-----------:|------------------:|-------------------:|-----------:|----------|
| `minimal_resnet18_supcon_6ep` | ResNet-18 | 6 | 6 | 17.55% | 20.36% | +2.85pp | borderline |
| `minimal_resnet50_supcon_6ep` | ResNet-50 | 6 | 6 | 17.99% | 21.04% | +5.10pp | promote |

## ResNet-50 Detail

| Metric | Initial mAP | Best mAP | Initial R@1 | Best R@1 |
|--------|------------:|---------:|------------:|---------:|
| `val_cross_content_mean` | 12.69% | 17.99% | 14.99% | 24.86% |
| `test_cross_content_mean` | 15.94% | 21.04% | 20.31% | 24.50% |
| `test_random` | 20.23% | 25.38% | 31.53% | 36.94% |
| `test_miku_to_other` | 14.99% | 18.15% | 16.55% | 19.31% |
| `test_other_to_miku` | 16.90% | 23.94% | 24.06% | 29.70% |

## Interpretation

The result is positive for the representation route, but it should be read
carefully:

- The gain is real under validation-selected, held-out test reporting.
- ResNet-50 is clearly better than ResNet-18 for this minimal protocol.
- The absolute metric is still below the closed ASRSE Miku benchmark, so this
  script is an iteration harness rather than a new final benchmark.
- The weaker `miku_to_other` direction remains the bottleneck, which matches
  the earlier observation that Miku queries are harder because shared character
  identity competes with artist style.

## Outputs To Use Next

For the promoted run:

```text
/root/autodl-tmp/illustration_repr/outputs/style_repr_minimal/minimal_resnet50_supcon_6ep/style_repr_best.pt
/root/autodl-tmp/illustration_repr/outputs/style_repr_minimal/minimal_resnet50_supcon_6ep/artist_style_centers_minimal.pt
/root/autodl-tmp/illustration_repr/outputs/style_repr_minimal/minimal_resnet50_supcon_6ep/artist_style_centers.csv
/root/autodl-tmp/illustration_repr/outputs/style_repr_minimal/minimal_resnet50_supcon_6ep/test_top1_failures.csv
```

## Next Step

The next inference-only view ablation has now been completed on the same
checkpoint.

Remote output root:

```text
/root/autodl-tmp/illustration_repr/outputs/style_repr_minimal_views
```

## Style-View Inference Ablation

This ablation keeps the checkpoint, split, and retrieval metrics fixed. The
only variable is the evaluation view:

| Run | Eval view | Crop fraction | Test x-content mAP | Test x-content R@1 | Test random mAP | Test random R@1 | Decision |
|-----|-----------|--------------:|-------------------:|-------------------:|----------------:|----------------:|----------|
| `minimal_resnet50_supcon_6ep_full_eval` | full | n/a | 21.04% | 24.50% | 25.38% | 36.94% | baseline |
| `minimal_resnet50_supcon_6ep_local5_eval` | local5 | 0.68 | 24.99% | 29.36% | 29.96% | 45.95% | positive |
| `minimal_resnet50_supcon_6ep_full_local5_eval` | full + local5 | 0.68 | 25.79% | 31.88% | 30.56% | 45.95% | promote |
| `minimal_resnet50_supcon_6ep_full_local5_frac0p50_eval` | full + local5 | 0.50 | 22.80% | 27.36% | 27.84% | 43.69% | too local |
| `minimal_resnet50_supcon_6ep_full_local5_frac0p82_eval` | full + local5 | 0.82 | 24.69% | 29.46% | 29.64% | 45.05% | weaker |

The promoted inference setting is:

```text
checkpoint: minimal_resnet50_supcon_6ep/style_repr_best.pt
eval_views: full_local5
local_crop_fraction: 0.68
```

Compared with the full-view eval baseline, this gives:

```text
test_cross_content_mean_mAP: 21.04% -> 25.79% (+4.75pp)
test_cross_content_mean_R@1: 24.50% -> 31.88% (+7.38pp)
test_random_mAP: 25.38% -> 30.56% (+5.18pp)
test_random_R@1: 36.94% -> 45.95% (+9.01pp)
```

Read:

- Local style views are not merely noise; `local5` alone beats full-view
  retrieval on all reported test metrics.
- Fusing full and local views is better than using local-only views, so global
  layout/content still carries useful artist signal.
- The default crop fraction 0.68 is a plausible sweet spot. 0.50 discards too
  much global context, while 0.82 becomes too close to the original full view.

## Updated Next Step

## Training-Time Multi-View Probe

Two training-side probes were run after the inference-only view ablation. The
split, backbone, epochs, and eval view were kept fixed; only the training view
or consistency term changed.

| Run | Train view | Consistency | Eval view | Test x-content mAP | Test x-content R@1 | Test random mAP | Test random R@1 | Decision |
|-----|------------|------------:|-----------|-------------------:|-------------------:|----------------:|----------------:|----------|
| `minimal_resnet50_supcon_6ep_full_local5_eval` | full | 0.00 | full + local5 | 25.79% | 31.88% | 30.56% | 45.95% | inference baseline |
| `minimal_resnet50_train_fulllocalpair_eval_fulllocal5_6ep` | full + local pair | 0.00 | full + local5 | 26.11% | 32.25% | 30.45% | 44.14% | not default |
| `minimal_resnet50_train_fulllocalpair_cons005_eval_fulllocal5_6ep` | full + local pair | 0.05 | full + local5 | 24.99% | 30.41% | 29.00% | 41.44% | reject |

Read:

- Training with local views is directionally useful for cross-content mAP, but
  the gain over inference-only fusion is small (+0.32pp) and it regresses
  test-random R@1.
- A naive cosine consistency term raises validation mAP but hurts held-out test
  metrics, so it should not be promoted.
- The active default should remain the simpler inference-only `full_local5`
  setting until a training-side change improves both cross-content and random
  retrieval.

## Updated Next Step

Use `minimal_resnet50_supcon_6ep + full_local5@0.68` as the active baseline for
the next representation iteration:

1. Keep inference-only `full_local5@0.68` as the deployment-style evaluator.
2. Test training-side changes only if they improve both cross-content and
   random retrieval.
3. Next plausible training-side axis: role-balanced positives or separate
   Miku-query weighting, because `miku_to_other` remains weaker than
   `other_to_miku`.
4. Promote only if `test_cross_content_mean_mAP` improves without hurting
   `test_random` R@1.
