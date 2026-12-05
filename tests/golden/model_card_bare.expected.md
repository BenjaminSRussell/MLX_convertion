---
library_name: mlx
tags:
  - mlx
  - quantized
  - 8-bit
base_model: typeform/distilbert-base-uncased-mnli
---

# x/y

8-bit MLX conversion of [`typeform/distilbert-base-uncased-mnli`](https://huggingface.co/typeform/distilbert-base-uncased-mnli).

| field | value |
|-------|-------|
| strategy | n/a |
| bits | 8 |
| source commit | n/a |
| converted | 2026-01-02T03:04:05+00:00 |

## Quality gates

_none recorded_

## Files

| file | bytes |
|------|-------|
| `config.json` | 15 |
| `sub/toké.txt` | 10 |
| `weights.bin` | 768 |

## Usage

```python
from mlx_lm import load  # or the matching mlx loader for this task
model, tokenizer = load("x/y")
```

Converted with [MLX_convertion](https://github.com/BenjaminSRussell/MLX_convertion).
