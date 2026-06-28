# Checkpoints

Large model checkpoints are not included in this code release.

Expected optional files:

```text
checkpoints/M3_epochs60_asrse_best.pt
checkpoints/style_repr_best.pt
checkpoints/resnet50-0676ba61.pth
```

Typical usage:

```powershell
$env:MIKU_EVAL_CKPT = "checkpoints/M3_epochs60_asrse_best.pt"
python src\evaluation\miku\build_miku_inference_eval.py
```

Third-party backbone weights should be downloaded into an external cache or
supplied through environment variables. They should not be committed into this
repository.
