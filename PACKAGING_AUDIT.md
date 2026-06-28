# Packaging Audit

Date: 2026-06-28

This audit records the release checks for the non-AIGC upload to
`poiuytto/animestyle`.

## Scope

The repository contains model training/evaluation scripts, benchmark helpers,
Miku+ dataset metadata builders, the dataset display web demo, metadata files,
and non-AIGC result summaries.

## Checks

| Check | Result |
| --- | --- |
| ASR-main source included | No |
| AIGC source included | No |
| AI generation demo included | No |
| Dataset image files included | No `.jpg`, `.jpeg`, `.png`, `.webp`, or `.gif` files |
| Large model weights included | No `.pt`, `.pth`, `.safetensors`, or `.bin` files |
| Web build/cache folders included | No `node_modules`, `dist`, or `thumbs` directories |
| Remote credentials included | No |
| Real Pixiv/HF tokens included | No |

## Notes

- Pixiv collection scripts keep token arguments and `PIXIV_REFRESH_TOKEN`
  environment variable names because they are required for reproducible data
  collection. No token value is packaged.
- `package-lock.json` naturally contains dependency paths such as
  `node_modules/js-tokens`; no actual `node_modules` directory is included.
- Hugging Face model identifiers such as `hf_hub:animetimm/...` are public model
  references, not credentials.
- Large checkpoints are intentionally excluded. See `checkpoints/README.md` for
  expected checkpoint placement.
