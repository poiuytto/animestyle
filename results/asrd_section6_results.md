# ASRD Section 6 Reproduction Results

Updated: 2026-06-21

## Remote Paper-Text ResNet50

Track:

```text
papertext_resnet50
ASR-main official CNN implementation
DATALOADER.SAMPLER = softmax_triplet
PK = 16 roles x 4 images
SGD, 100 epochs, warmup LR 1e-4 -> 1e-2, milestones [40, 80]
```

Local log archive:

```text
remote_results/asrd_section6_repro/
```

All five folds finished with `exit_code=0` and no `Traceback` in the successful
run logs.

## Epoch-100 Results

These are the paper-aligned reproduction numbers because the paper setup uses
100 training epochs.

| Fold | mINP | mAP | R@1 | R@5 | R@10 | Log |
| ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 1 | 13.6% | 48.1% | 73.4% | 87.5% | 92.0% | `papertext_resnet50_fold1_20260621_160202.log` |
| 2 | 13.4% | 44.3% | 70.5% | 86.6% | 91.4% | `papertext_resnet50_fold2_20260621_165400.log` |
| 3 | 18.3% | 51.1% | 78.9% | 88.5% | 92.0% | `papertext_resnet50_fold3_20260621_174630.log` |
| 4 | 11.8% | 48.8% | 75.5% | 89.3% | 93.6% | `papertext_resnet50_fold4_20260621_183824.log` |
| 5 | 18.5% | 48.2% | 73.1% | 86.7% | 91.2% | `papertext_resnet50_fold5_20260621_150340.log` |
| Mean | 15.12% | 48.10% | 74.28% | 87.72% | 92.04% | 5 folds |
| Std | 2.75pp | 2.19pp | 2.80pp | 1.04pp | 0.84pp | population std |

## ASRSE Epoch-100 Retest

Track:

```text
asrse_section6_epoch100
torchvision ResNet50 ImageNet backbone + GeM(p=3) + BNNeck
same ASR-main KCrossASRD fold tree and query/gallery split
PK = 16 works x 4 images
SGD, 100 epochs, warmup LR 1e-4 -> 1e-2, milestones [40, 80]
input 256, pad 10, random erasing 0.5
```

Local archive:

```text
remote_results/asrd_section6_repro/asrse_section6_epoch100/
```

The first launch completed fold 1 and then stopped on an over-strict local
assertion for one single-character work (`JP600`). ASR-main allows this case and
the metric skips queries with no gallery match. The assertion was removed and
the run resumed with `--skip-existing`, preserving fold 1 and completing folds
2-5.

| Fold | mINP | mAP | R@1 | R@5 | R@10 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 8.60% | 41.08% | 69.09% | 84.40% | 89.40% |
| 2 | 10.59% | 39.67% | 63.98% | 82.66% | 88.50% |
| 3 | 14.12% | 45.21% | 74.15% | 86.43% | 90.35% |
| 4 | 9.25% | 44.28% | 72.48% | 86.48% | 90.85% |
| 5 | 14.18% | 43.53% | 66.98% | 83.14% | 88.99% |
| Mean | 11.35% | 42.75% | 69.34% | 84.62% | 89.62% |
| Std | 2.38pp | 2.06pp | 3.67pp | 1.60pp | 0.86pp |

## Paper Comparison

| Method | mINP | mAP | R@1 | R@5 |
| --- | ---: | ---: | ---: | ---: |
| Paper AGW ResNet50 | 12.48% | 40.84% | 72.06% | 88.60% |
| This run, paper-text ResNet50 mean | 15.12% | 48.10% | 74.28% | 87.72% |
| Delta vs AGW ResNet50 | +2.64pp | +7.26pp | +2.22pp | -0.88pp |
| ASRSE retest mean | 11.35% | 42.75% | 69.34% | 84.62% |
| ASRSE delta vs AGW ResNet50 | -1.13pp | +1.91pp | -2.72pp | -3.98pp |
| ASRSE delta vs paper-text ResNet50 | -3.77pp | -5.35pp | -4.94pp | -3.10pp |
| Paper TransReID ViT-S | -- | 42.76% | 76.68% | 91.04% |
| Delta vs TransReID ViT-S | -- | +5.34pp | -2.40pp | -3.32pp |

Interpretation labels:

```text
mINP: [matched/exceeded]
mAP:  [matched/exceeded]
R@1:  [matched/exceeded AGW, gap to TransReID]
R@5:  [small gap to AGW, larger gap to TransReID]
```

## Curve Diagnostics

The final epoch is the paper-aligned number, but it is not the strongest point
on the validation curve.

| Same epoch | Mean mINP | Mean mAP | Mean R@1 | Mean R@5 | Mean R@10 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 20 | 14.76% | 48.16% | 74.76% | 88.50% | 92.94% |
| 50 | 14.64% | 48.42% | 74.82% | 88.42% | 92.42% |
| 65 | 15.06% | 48.50% | 74.66% | 87.90% | 92.16% |
| 100 | 15.12% | 48.10% | 74.28% | 87.72% | 92.04% |

The best same-epoch mean mAP appears around epoch 65, and the best same-epoch
mean R@5 appears around epoch 25-45. This suggests mild late-epoch overfitting
or checkpoint-selection sensitivity, but it does not invalidate the epoch-100
paper comparison.

## Current Conclusion

The Section 6 reproduction gate is passed for the paper-text ResNet50 track.
The ASRSE retest also passes the protocol sanity check: it reproduces a
paper-scale mAP level and is almost exactly tied with the paper TransReID mAP
row, but it is not competitive with the reproduced paper-text ResNet50 track.
The deficit is mostly top-rank retrieval: ASRSE is -4.94pp R@1 and -3.10pp R@5
behind the paper-text ResNet50 run under the same fold protocol.

The earlier poor author2021 ASRD results are therefore unlikely to be caused by
a broken metric implementation or an unusable ASRD image pipeline. The main
reason those results were worse is protocol difference: the author2021 split is
a different, harder diagnostic split and should be reported separately from the
paper's Section 6 5-fold setting.

Remaining caveat: these runs use the locally generated `ASRDf` fold tree. It is
close to the paper table and follows the bundled ASR-main fold interface, but it
is not proven to be the exact original private split. Treat the result as a
credible reproduction gate pass, not as a claim that the exact original split
has been recovered bit-for-bit.
