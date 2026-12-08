# Trained method checkpoints

The model files are distributed through the private repository's [v1.0.0 Release](https://github.com/Vermouth145/fog-causal-detection/releases/tag/v1.0.0).

| Dataset | File | Epoch |
|---|---|---:|
| VOCfoggy | [vocfoggy.pth](https://github.com/Vermouth145/fog-causal-detection/releases/download/v1.0.0/vocfoggy.pth) | 12 |
| FOC | [foc.pth](https://github.com/Vermouth145/fog-causal-detection/releases/download/v1.0.0/foc.pth) | 8 |
| RTTS split4 | [rtts.pth](https://github.com/Vermouth145/fog-causal-detection/releases/download/v1.0.0/rtts.pth) | 12 |

Download while signed into an account with repository access, and place the files in this directory. Alternatively, run from the project root:

```bash
python tools/download_checkpoints.py
```

The script uses `GITHUB_TOKEN` from the environment or an existing Git credential helper, validates SHA-256 against `provenance/models.json`, and keeps credentials out of URLs and output. The original local model files remain present after publishing; they are excluded from Git tracking.
