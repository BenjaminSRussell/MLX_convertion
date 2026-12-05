//! Parity with the ORIGINAL Python implementation. The fixtures in `tests/golden` were produced by
//! `tests/golden/gen_golden.py` running the unchanged legacy code (`tests/golden/legacy`); every
//! assertion here demands bit-for-bit / byte-for-byte agreement (floats in metrics: 1e-5).

use mlxconv::artifacts::{build_metadata, write_metadata};
use mlxconv::dataset_lock::{canonical_rows, fingerprint_rows};
use mlxconv::npy::{npy_bytes, parse_npy, read_npz, Data, Weights};
use mlxconv::optimize::{optimize_npz, restore_ties};
use mlxconv::pyjson::{float_repr, py_str};
use mlxconv::quant::quantize_npz;
use serde_json::{Map, Value};
use std::io::Read;
use std::path::{Path, PathBuf};

fn golden() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("golden")
}

fn expected() -> Value {
    serde_json::from_str(&std::fs::read_to_string(golden().join("expected.json")).unwrap()).unwrap()
}

fn assert_same_archive(got: &Weights, want: &Weights, what: &str) {
    let g: Vec<&String> = got.iter().map(|(k, _)| k).collect();
    let w: Vec<&String> = want.iter().map(|(k, _)| k).collect();
    assert_eq!(g, w, "{what}: tensor names/order differ");
    for ((name, a), (_, b)) in got.iter().zip(want) {
        assert_eq!(a, b, "{what}: tensor {name} differs from the Python output");
    }
}

fn strs(v: &Value) -> Vec<String> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_str().unwrap().to_string())
        .collect()
}

#[test]
fn quantize_matches_python_bit_for_bit() {
    let exp = expected();
    let dir = tempfile::tempdir().unwrap();
    for (tag, bits, group) in [("q8", 8u32, 64usize), ("q4", 4, 64), ("q4_g32", 4, 32)] {
        let dst = dir.path().join(format!("{tag}.npz"));
        let (_, err, meta) = quantize_npz(&golden().join("inputs.npz"), &dst, bits, group).unwrap();
        let got = read_npz(&dst).unwrap();
        let want = read_npz(&golden().join(format!("{tag}.npz"))).unwrap();
        assert_same_archive(&got, &want, tag);
        if let Some(e) = exp.get(tag).filter(|e| e.get("kept").is_some()) {
            assert_eq!(
                strs(&meta["quantized"]),
                strs(&e["quantized"]),
                "{tag} quantized list"
            );
            assert_eq!(strs(&meta["kept"]), strs(&e["kept"]), "{tag} kept list");
            assert!(
                (err.min_cosine - e["min_cosine"].as_f64().unwrap()).abs() < 1e-5,
                "{tag} min_cosine"
            );
            assert!(
                (err.max_relative_error - e["max_relative_error"].as_f64().unwrap()).abs() < 1e-5,
                "{tag} rel err"
            );
        }
    }
}

#[test]
fn optimize_matches_python_bit_for_bit() {
    let exp = expected();
    let dir = tempfile::tempdir().unwrap();
    for (tag, fp16) in [("opt", false), ("opt16", true)] {
        let dst = dir.path().join(format!("{tag}.npz"));
        let rep = optimize_npz(&golden().join("inputs.npz"), &dst, fp16).unwrap();
        assert_same_archive(
            &read_npz(&dst).unwrap(),
            &read_npz(&golden().join(format!("{tag}.npz"))).unwrap(),
            tag,
        );
        let e = &exp[tag];
        assert_eq!(strs(&rep["dropped"]), strs(&e["dropped"]), "{tag} dropped");
        assert_eq!(
            rep["tied"], e["tied"],
            "{tag} tied map (incl. order and non-ascii names)"
        );
        assert_eq!(rep["tensors_in"], e["tensors_in"]);
        assert_eq!(rep["tensors_out"], e["tensors_out"]);
    }
}

#[test]
fn restore_ties_round_trips_the_python_archive() {
    let restored = restore_ties(&read_npz(&golden().join("opt.npz")).unwrap()).unwrap();
    let orig = read_npz(&golden().join("inputs.npz")).unwrap();
    for name in [
        "lm_head.weight",
        "ties/\u{e9}.alias",
        "embeddings.word_embeddings.weight",
    ] {
        let a = restored
            .iter()
            .find(|(k, _)| k == name)
            .map(|(_, a)| a)
            .expect(name);
        let b = orig
            .iter()
            .find(|(k, _)| k == name)
            .map(|(_, a)| a)
            .unwrap();
        assert_eq!(a, b, "{name}");
    }
    assert!(restored
        .iter()
        .all(|(k, _)| k != "__tied__" && !k.contains("optimizer")));
}

#[test]
fn npy_serialization_is_byte_identical_to_numpy() {
    // every entry of every golden npz must survive parse -> serialize unchanged (header formatting incl.)
    let mut checked = 0;
    for f in ["inputs.npz", "q8.npz", "q4.npz", "opt.npz", "opt16.npz"] {
        let mut zip = zip::ZipArchive::new(std::fs::File::open(golden().join(f)).unwrap()).unwrap();
        for i in 0..zip.len() {
            let mut e = zip.by_index(i).unwrap();
            let mut raw = Vec::new();
            e.read_to_end(&mut raw).unwrap();
            let a = parse_npy(&raw).unwrap();
            assert_eq!(
                npy_bytes(&a),
                raw,
                "{f}:{} differs from numpy's bytes",
                e.name().unwrap()
            );
            checked += 1;
        }
    }
    assert!(checked > 60, "only {checked} entries checked");
}

#[test]
fn dataset_fingerprints_match_python() {
    let exp = expected();
    for (i, case) in exp["dataset_cases"].as_array().unwrap().iter().enumerate() {
        let rows: Vec<Map<String, Value>> = case["rows"]
            .as_array()
            .unwrap()
            .iter()
            .map(|r| r.as_object().unwrap().clone())
            .collect();
        assert_eq!(
            String::from_utf8(canonical_rows(&rows)).unwrap(),
            case["canonical"].as_str().unwrap(),
            "case {i} canonical text"
        );
        assert_eq!(
            fingerprint_rows(&rows),
            case["sha256"].as_str().unwrap(),
            "case {i} sha256"
        );
    }
}

#[test]
fn float_repr_matches_python() {
    for pair in expected()["float_repr"].as_array().unwrap() {
        let (x, want) = (pair[0].as_f64().unwrap(), pair[1].as_str().unwrap());
        assert_eq!(float_repr(x), want, "repr({x:e})");
    }
}

#[test]
fn python_str_of_containers_uses_python_syntax() {
    let v: Value =
        serde_json::from_str(r#"[1, "a", null, true, 2.5, {"k": "v'", "z": []}]"#).unwrap();
    assert_eq!(
        py_str(&v),
        r#"[1, 'a', None, True, 2.5, {'k': "v'", 'z': []}]"#
    );
}

#[test]
fn metadata_json_is_byte_identical_to_python() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("art");
    std::fs::create_dir_all(dir.join("sub")).unwrap();
    for rel in ["weights.bin", "config.json", "sub/tok\u{e9}.txt"] {
        std::fs::copy(golden().join("artifact").join(rel), dir.join(rel)).unwrap();
    }
    let mut metrics = Map::new();
    metrics.insert("min_cosine".into(), 0.9999.into());
    metrics.insert("n".into(), 3.into());
    metrics.insert("tiny".into(), 1e-5.into());
    let mut meta = build_metadata(
        "typeform/distilbert-base-uncased-mnli",
        8,
        &dir,
        Some("encoder"),
        Some(metrics),
        Some("abc1234"),
        Some(7),
    )
    .unwrap();
    meta["created_at"] = "2026-01-02T03:04:05+00:00".into();
    let written = write_metadata(&dir, &meta).unwrap();
    let got = std::fs::read(written).unwrap();
    let want = std::fs::read(golden().join("metadata.expected.json")).unwrap();
    assert_eq!(
        String::from_utf8_lossy(&got),
        String::from_utf8_lossy(&want)
    );
}

#[test]
fn archives_hold_every_dtype_the_pipeline_meets() {
    let w = read_npz(&golden().join("inputs.npz")).unwrap();
    let kinds: std::collections::BTreeSet<&str> = w.iter().map(|(_, a)| a.dtype_name()).collect();
    assert_eq!(
        kinds.into_iter().collect::<Vec<_>>(),
        vec!["float16", "float32", "float64", "int64"]
    );
    let scalar = w
        .iter()
        .find(|(k, _)| k == "bn.num_batches_tracked")
        .unwrap();
    assert!(scalar.1.shape.is_empty() && matches!(scalar.1.data, Data::I64(_)));
}

#[test]
fn model_card_matches_python_rendering() {
    let meta: Value = serde_json::from_str(
        &std::fs::read_to_string(golden().join("metadata.expected.json")).unwrap(),
    )
    .unwrap();
    let tpl = mlxconv::publish::MODEL_CARD_TEMPLATE;
    let want = std::fs::read_to_string(golden().join("model_card.expected.md")).unwrap();
    assert_eq!(
        mlxconv::publish::render_model_card(
            &meta,
            "someone/distilbert-base-uncased-mnli-mlx-8bit",
            tpl
        ),
        want
    );
    let mut bare = meta.clone();
    bare["metrics"] = serde_json::json!({});
    bare["strategy"] = Value::Null;
    bare["git_sha"] = Value::Null;
    let want = std::fs::read_to_string(golden().join("model_card_bare.expected.md")).unwrap();
    assert_eq!(
        mlxconv::publish::render_model_card(&bare, "x/y", tpl),
        want,
        "missing fields render as n/a / _none recorded_"
    );
    assert!(!want.contains("{{"), "every placeholder is substituted");
}
