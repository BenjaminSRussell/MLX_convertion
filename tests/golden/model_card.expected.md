---
library_name: mlx
tags:
  - mlx
  - quantized
  - 8-bit
base_model: typeform/distilbert-base-uncased-mnli
---

# someone/distilbert-base-uncased-mnli-mlx-8bit

8-bit MLX conversion of [`typeform/distilbert-base-uncased-mnli`](https://huggingface.co/typeform/distilbert-base-uncased-mnli).

| field | value |
|-------|-------|
| strategy | encoder |
| bits | 8 |
| source commit | abc1234 |
| converted | 2026-01-02T03:04:05+00:00 |

## Quality gates

| metric | value |
|--------|-------|
| min_cosine | 0.9999 |
| n | 3 |
| tiny | 1e-05 |

## Files

| file | bytes |
|------|-------|
| `config.json` | 15 |
| `sub/toké.txt` | 10 |
| `weights.bin` | 768 |

## Usage

```python
from mlx_lm import load  # or the matching mlx loader for this task
model, tokenizer = load("someone/distilbert-base-uncased-mnli-mlx-8bit")
```

Converted with [MLX_convertion](https://github.com/BenjaminSRussell/MLX_convertion).
