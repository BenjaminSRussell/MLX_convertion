#!/usr/bin/env python3
"""Regenerate the golden fixtures from the ORIGINAL Python implementation (kept verbatim in
``legacy/``). The Rust tests in ``tests/parity.rs`` must reproduce these byte-for-byte / bit-for-bit.

    python tests/golden/gen_golden.py        # needs numpy only

Only run this when the legacy behaviour is meant to change; otherwise the fixtures are the contract.
"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "legacy"))
import artifacts  # noqa: E402
import dataset_lock  # noqa: E402
import optimize  # noqa: E402
import types  # noqa: E402

_u = types.ModuleType("utils")  # publish_hf imports utils.artifacts
_u.artifacts = artifacts
sys.modules["utils"], sys.modules["utils.artifacts"] = _u, artifacts
import publish_hf  # noqa: E402
import quantize  # noqa: E402


def inputs():
    rng = np.random.default_rng(1234)
    emb = rng.standard_normal((50, 48)).astype(np.float32)
    return {
        "embeddings.word_embeddings.weight": emb,
        "lm_head.weight": emb.copy(),                                   # tied
        "layer.0.attention.query.weight": rng.standard_normal((33, 70)).astype(np.float32) * 3,  # needs padding
        "layer.0.attention.query.bias": rng.standard_normal(70).astype(np.float32),              # 1-D: kept
        "layer.0.output.LayerNorm.weight": np.ones(64, dtype=np.float32),                        # norm: kept
        "position_embeddings.weight": rng.standard_normal((8, 64)).astype(np.float32),           # position: kept
        "conv.kernel": rng.standard_normal((3, 4, 32)).astype(np.float32) - 5.0,                 # 3-D, offset
        "const.weight": np.full((4, 64), 2.5, dtype=np.float32),                                 # scale == 0
        "half.weight": rng.standard_normal((16, 16)).astype(np.float16),                         # f16 input
        "double.weight": rng.standard_normal((10, 13)).astype(np.float64),                       # f64 input
        "ids.int": np.arange(12, dtype=np.int64).reshape(3, 4),                                  # int: kept
        "tiny.weight": rng.standard_normal((2, 3)).astype(np.float32),                           # < group: kept
        "optimizer.state.0.exp_avg": np.zeros((4, 4), dtype=np.float32),                         # dropped
        "bn.num_batches_tracked": np.array(7, dtype=np.int64),                                   # dropped
        "ties/é.alias": emb.copy(),                                                         # tied, non-ascii name
    }


def main():
    out = HERE
    w = inputs()
    np.savez(out / "inputs.npz", **w)
    exp = {}
    for bits in (8, 4):
        meta = quantize.quantize_npz(out / "inputs.npz", out / f"q{bits}.npz", bits=bits, group_size=64)
        exp[f"q{bits}"] = {k: meta[k] for k in ("bits", "group_size", "quantized", "kept", "min_cosine", "max_relative_error")}
    exp["q4_g32"] = {}
    quantize.quantize_npz(out / "inputs.npz", out / "q4_g32.npz", bits=4, group_size=32)
    for name, fp16 in (("opt", False), ("opt16", True)):
        rep = optimize.optimize_npz(out / "inputs.npz", out / f"{name}.npz", fp16=fp16)
        exp[name] = {k: rep[k] for k in ("dropped", "tied", "fp16", "tensors_in", "tensors_out")}

    # dataset fingerprints
    cases = [
        [{"a": 1, "b": "x"}, {"a": 2, "b": "y"}],
        [{"i": i} for i in range(10)],
        [{"t": "café ☃ \U0001f600", "q": "it's \"quoted\"", "n": None, "ok": True, "f": 0.1}],
        [{"f1": 1e-5, "f2": 1e16, "f3": 1e15, "f4": 123456789.123, "f5": 1.0, "f6": -0.0, "i": 12345678901234567890}],
        [{"nested": [1, "a", None, True, 2.5, {"k": "v'", "z": [ ]}], "d": {"x": 1, "y": "it's"}}],
        [{"s": "line\nbreak\ttab " + chr(92) + " back", "e": ""}],
        [{"zz": 1, "aa": 2, "Mm": 3, "é": 4}],
        [],
    ]
    exp["dataset_cases"] = [{"rows": c, "sha256": dataset_lock.fingerprint_rows(c),
                             "canonical": dataset_lock.canonical_rows(c).decode("utf-8")} for c in cases]

    # float repr / str repr
    floats = [0.1, 1e-5, 1e16, 1e15, 123456789.123, 5e-324, 1.7976931348623157e308, 100.0, 1.5e-7, 0.0001,
              0.00001234, 2.0 ** 60, 1 / 3, 0.30000000000000004, 12345678901234567.0, 9007199254740993.0, 1e22, 1e23]
    exp["float_repr"] = [[f, repr(f)] for f in floats]

    # artifact metadata
    adir = out / "artifact"
    if adir.exists():
        shutil.rmtree(adir)
    (adir / "sub").mkdir(parents=True)
    (adir / "weights.bin").write_bytes(bytes(range(256)) * 3)
    (adir / "config.json").write_bytes(json.dumps({"hidden": 768}).encode())
    (adir / "sub" / "toké.txt").write_bytes("hello ☃\n".encode())
    meta = artifacts.build_metadata("typeform/distilbert-base-uncased-mnli", 8, adir, strategy="encoder",
                                    metrics={"min_cosine": 0.9999, "n": 3, "tiny": 1e-5}, git_sha="abc1234", run_id=7)
    meta["created_at"] = "2026-01-02T03:04:05+00:00"
    for f in meta["files"]:  # the legacy code leaks OS separators on Windows; golden is POSIX-style
        f["path"] = f["path"].replace(chr(92), "/")
    artifacts.write_metadata(adir, meta)
    # normalise to LF: the legacy write_text() emits CRLF on Windows
    (out / "metadata.expected.json").write_bytes((adir / "metadata.json").read_bytes().replace(bytes([13, 10]), bytes([10])))
    (adir / "metadata.json").unlink()
    card = publish_hf.render_model_card(meta, "someone/distilbert-base-uncased-mnli-mlx-8bit",
                                        template=HERE.parents[1] / "templates" / "model_card.md")
    (out / "model_card.expected.md").write_bytes(card.encode())
    bare = dict(meta, metrics={}, strategy=None, git_sha=None)
    (out / "model_card_bare.expected.md").write_bytes(
        publish_hf.render_model_card(bare, "x/y", template=HERE.parents[1] / "templates" / "model_card.md").encode())
    exp["slug"] = artifacts.model_slug("typeform/distilbert-base-uncased-mnli")

    (out / "expected.json").write_text(json.dumps(exp, indent=1, ensure_ascii=True), encoding="utf-8")
    print("golden fixtures written to", out)


if __name__ == "__main__":
    main()
