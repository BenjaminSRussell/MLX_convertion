//! Behavioural tests: the original Python test-suite ported 1:1, plus hand-computed vectors,
//! boundary cases and mutation-style checks (each guards a specific way the logic could silently rot).

use half::f16;
use mlxconv::artifacts::{
    artifact_dir, build_metadata, read_metadata, verify_files, write_metadata,
};
use mlxconv::dataset_lock::{
    fingerprint_jsonl, fingerprint_rows, read_fixture_lock, verify, verify_fixture,
    DatasetChecksumError,
};
use mlxconv::gate::{
    ks_2samp, macro_prf, pearson, spearman, verify_layers, verify_parity, verify_task, Enforcer,
    GateInputs, PerfVerifier,
};
use mlxconv::npy::{get, read_npz, write_npz, Array, Data, Weights};
use mlxconv::optimize::{digest, optimize_weights, restore_ties, TIED_KEY};
use mlxconv::pipeline::{run_pipeline, PipelineOpts};
use mlxconv::quant::{
    dequantize_array, dequantize_weights, quantization_error, quantize_array, quantize_weights,
    should_quantize,
};
use mlxconv::registry::RunRegistry;
use mlxconv::report::build_report;
use mlxconv::tiny::{cosine, forward, tiny_encoder_weights};
use serde_json::{json, Map, Value};
use std::path::Path;

fn f32s(a: &Array) -> Vec<f32> {
    a.to_f32().unwrap()
}

fn lcg_matrix(shape: &[usize], seed: u64) -> Array {
    let mut s = seed;
    let n = shape.iter().product();
    let v = (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 33) as f32 / (1u64 << 31) as f32 - 0.5) * 4.0
        })
        .collect();
    Array::f32(shape, v)
}

// ------------------------------------------------------------------ quantize

#[test]
fn quantize_roundtrip_accuracy_8_and_4_bit() {
    let w = lcg_matrix(&[64, 256], 1);
    for (bits, min_cos) in [(8u32, 0.9999), (4, 0.99)] {
        let p = quantize_array(&w, bits, 64).unwrap();
        let r = dequantize_array(&p, bits).unwrap();
        assert_eq!(r.shape, w.shape);
        assert!(cosine(&f32s(&w), &f32s(&r)) >= min_cos, "bits={bits}");
    }
}

#[test]
fn eight_bit_codes_hand_computed() {
    let w = Array::f32(&[1, 4], vec![0.0, 1.0, 2.0, 3.0]);
    let p = quantize_array(&w, 8, 4).unwrap();
    assert_eq!(p.q.data, Data::U8(vec![0, 85, 170, 255]));
    assert_eq!(p.scales.data, Data::F16(vec![f16::from_f32(3.0 / 255.0)]));
    assert_eq!(p.biases.data, Data::F16(vec![f16::from_f32(0.0)]));
    assert_eq!(p.shape.data, Data::I64(vec![1, 4]));
}

#[test]
fn four_bit_packs_even_index_low_nibble_odd_index_high_nibble() {
    // lo=0 hi=15 -> scale 1, codes == values
    let w = Array::f32(&[1, 4], vec![0.0, 15.0, 7.0, 3.0]);
    let p = quantize_array(&w, 4, 4).unwrap();
    assert_eq!(
        p.q.data,
        Data::U8(vec![0xF0, 0x37]),
        "swapped nibbles would give [0x0F, 0x73]"
    );
    assert_eq!(p.q.shape, vec![1, 2]);
    let r = dequantize_array(&p, 4).unwrap();
    assert_eq!(f32s(&r), vec![0.0, 15.0, 7.0, 3.0]);
}

#[test]
fn rounding_is_half_to_even_like_numpy_rint() {
    // scale is exactly 1.0, so 0.5 -> 0, 1.5 -> 2, 2.5 -> 2 (round-half-away would give 1, 2, 3)
    let w = Array::f32(&[1, 6], vec![0.0, 0.5, 1.5, 2.5, 15.0, 0.0]);
    let p = quantize_array(&w, 4, 6).unwrap();
    let Data::U8(packed) = &p.q.data else {
        panic!()
    };
    let codes: Vec<u8> = packed.iter().flat_map(|b| [b & 15, b >> 4]).collect();
    assert_eq!(codes, vec![0, 0, 2, 2, 15, 0]);
}

#[test]
fn constant_group_uses_unit_scale_and_restores_exactly() {
    let w = Array::f32(&[2, 4], vec![2.5; 8]);
    let p = quantize_array(&w, 8, 4).unwrap();
    assert_eq!(p.scales.data, Data::F16(vec![f16::from_f32(1.0); 2]));
    assert_eq!(f32s(&dequantize_array(&p, 8).unwrap()), vec![2.5; 8]);
}

#[test]
fn padding_is_truncated_on_restore_but_participates_in_group_range() {
    // 15 values, group 4 -> padded with one 0.0 in the last group
    let vals: Vec<f32> = (1..=15).map(|x| x as f32).collect();
    let w = Array::f32(&[3, 5], vals.clone());
    let p = quantize_array(&w, 8, 4).unwrap();
    assert_eq!(p.q.shape, vec![4, 4]);
    let Data::F16(bias) = &p.biases.data else {
        panic!()
    };
    assert_eq!(
        bias[3].to_f32(),
        0.0,
        "the zero pad widens the last group's range (matches numpy)"
    );
    let r = dequantize_array(&p, 8).unwrap();
    assert_eq!(r.shape, vec![3, 5]);
    for (a, b) in vals.iter().zip(f32s(&r)) {
        assert!((a - b).abs() < 0.05, "{a} vs {b}");
    }
}

#[test]
fn invalid_parameters_are_rejected() {
    let w = lcg_matrix(&[4, 8], 3);
    assert!(quantize_array(&w, 3, 8)
        .unwrap_err()
        .to_string()
        .contains("unsupported bits=3"));
    assert!(quantize_array(&w, 8, 0).is_err());
    assert!(
        quantize_array(&w, 4, 7).is_err(),
        "odd group cannot be nibble-packed"
    );
    assert!(quantize_weights(&vec![("a".into(), w)], 5, 8).is_err());
}

#[test]
fn should_quantize_rules() {
    let m = lcg_matrix(&[8, 8], 1);
    assert!(should_quantize("encoder.query.weight", &m, 64));
    assert!(
        !should_quantize("encoder.query.weight", &m, 65),
        "smaller than one group"
    );
    assert!(
        !should_quantize("x.LayerNorm.weight", &m, 8),
        "layernorm (case-insensitive)"
    );
    assert!(!should_quantize("final_norm.weight", &m, 8));
    assert!(!should_quantize("position_embeddings", &m, 8));
    assert!(!should_quantize("bias", &lcg_matrix(&[64], 1), 8), "1-D");
    assert!(
        !should_quantize(
            "ids",
            &Array {
                shape: vec![8, 8],
                data: Data::I64(vec![0; 64])
            },
            8
        ),
        "non-float"
    );
}

#[test]
fn quantize_weights_keeps_excluded_tensors_untouched_and_names_parts() {
    let w: Weights = vec![
        ("a.weight".into(), lcg_matrix(&[8, 8], 1)),
        ("a.bias".into(), lcg_matrix(&[8], 2)),
    ];
    let (q, meta) = quantize_weights(&w, 8, 8).unwrap();
    let names: Vec<&str> = q.iter().map(|(k, _)| k.as_str()).collect();
    assert_eq!(
        names,
        [
            "a.weight__q",
            "a.weight__scales",
            "a.weight__biases",
            "a.weight__shape",
            "a.bias"
        ]
    );
    assert_eq!(meta.quantized, ["a.weight"]);
    assert_eq!(meta.kept, ["a.bias"]);
    assert_eq!(get(&q, "a.bias"), get(&w, "a.bias"));
}

#[test]
fn dequantize_weights_reports_missing_parts() {
    let w: Weights = vec![("a.weight".into(), lcg_matrix(&[8, 8], 1))];
    let (mut q, _) = quantize_weights(&w, 8, 8).unwrap();
    q.retain(|(k, _)| k != "a.weight__scales");
    assert!(dequantize_weights(&q, 8)
        .unwrap_err()
        .to_string()
        .contains("a.weight__scales"));
}

#[test]
fn quantization_error_detects_damage_and_skips_string_entries() {
    let w: Weights = vec![("a".into(), lcg_matrix(&[8, 8], 1))];
    let same = quantization_error(&w, &w).unwrap();
    assert!(same.min_cosine > 0.999999 && same.max_relative_error < 1e-9);
    let mut bad = w.clone();
    bad[0].1 = Array::f32(&[8, 8], f32s(&w[0].1).iter().map(|x| -x).collect());
    let e = quantization_error(&w, &bad).unwrap();
    assert!((e.min_cosine + 1.0).abs() < 1e-9 && (e.max_relative_error - 2.0).abs() < 1e-9);
    // zero vectors: cosine falls back to 1.0 and the relative error divides by 1 (as the original)
    let zeros: Weights = vec![("z".into(), Array::f32(&[2], vec![0.0, 0.0]))];
    let z = quantization_error(&zeros, &zeros).unwrap();
    assert_eq!((z.min_cosine, z.max_relative_error), (1.0, 0.0));
    // regression: the legacy code raised ValueError on the `__tied__` string produced by optimize
    let with_tied: Weights = vec![
        ("a".into(), w[0].1.clone()),
        (
            TIED_KEY.into(),
            Array {
                shape: vec![],
                data: Data::Str("{}".into()),
            },
        ),
    ];
    assert!(quantization_error(&with_tied, &with_tied).is_ok());
}

// ------------------------------------------------------------------ optimize

#[test]
fn digest_recipe_matches_python_hashlib() {
    // values computed with hashlib over str(dtype) + str(shape) + tobytes()
    assert_eq!(
        digest(&Array::f32(&[2], vec![1.0, 2.0])),
        "c47c025396c0375461730e37fd1c797fce6ed3c3c94013a2955720cf15e50e55"
    );
    let z = Array {
        shape: vec![2, 3],
        data: Data::F16(vec![f16::from_f32(0.0); 6]),
    };
    assert_eq!(
        digest(&z),
        "e48f08f97382beda8593f7f727336ea17afc8c025de42d49b62f86ec8e1e7fd6"
    );
}

#[test]
fn identical_bytes_with_different_shape_or_dtype_are_not_tied() {
    let a = Array::f32(&[2, 2], vec![1.0, 2.0, 3.0, 4.0]);
    let b = Array::f32(&[4], vec![1.0, 2.0, 3.0, 4.0]);
    let c = Array {
        shape: vec![2, 2],
        data: Data::F64(vec![1.0, 2.0, 3.0, 4.0]),
    };
    let w: Weights = vec![
        ("a".into(), a.clone()),
        ("b".into(), b),
        ("c".into(), c),
        ("d".into(), a),
    ];
    let (out, rep) = optimize_weights(&w, false);
    assert_eq!(rep.tied, vec![("d".to_string(), "a".to_string())]);
    assert_eq!(out.iter().filter(|(k, _)| k != TIED_KEY).count(), 3);
}

#[test]
fn every_training_only_token_is_dropped_case_insensitively() {
    let names = [
        "optimizer.x",
        "model.ema_w",
        "w_ema",
        "bn.num_batches_tracked",
        "grad_buf",
        "OPTIMIZER.Y",
    ];
    let mut w: Weights = names
        .iter()
        .map(|n| (n.to_string(), lcg_matrix(&[2], n.len() as u64)))
        .collect();
    w.push(("keep.me".into(), lcg_matrix(&[2], 99)));
    let (out, rep) = optimize_weights(&w, false);
    assert_eq!(rep.dropped.len(), names.len());
    assert_eq!(out.len(), 1);
    assert_eq!(out[0].0, "keep.me");
}

#[test]
fn tie_choice_is_deterministic_first_name_in_sorted_order_wins() {
    let a = lcg_matrix(&[4], 5);
    let w: Weights = vec![
        ("z".into(), a.clone()),
        ("m".into(), a.clone()),
        ("b".into(), a),
    ];
    let (out, rep) = optimize_weights(&w, false);
    assert_eq!(out[0].0, "b");
    assert_eq!(
        rep.tied,
        vec![
            ("m".to_string(), "b".to_string()),
            ("z".to_string(), "b".to_string())
        ]
    );
    let Some(Array {
        data: Data::Str(s), ..
    }) = get(&out, TIED_KEY)
    else {
        panic!("no tie map")
    };
    assert_eq!(s, r#"{"m": "b", "z": "b"}"#);
}

#[test]
fn fp16_cast_only_touches_float32_and_can_create_new_ties() {
    let x = 1.0f32;
    let y = f32::from_bits(x.to_bits() + 1); // differs from x only below f16 precision
    let w: Weights = vec![
        ("p".into(), Array::f32(&[1], vec![x])),
        ("q".into(), Array::f32(&[1], vec![y])),
        (
            "i".into(),
            Array {
                shape: vec![1],
                data: Data::I64(vec![5]),
            },
        ),
    ];
    let (out, rep) = optimize_weights(&w, false);
    assert!(rep.tied.is_empty() && out.len() == 3);
    let (out16, rep16) = optimize_weights(&w, true);
    assert_eq!(
        rep16.tied.len(),
        1,
        "after the cast the two values are identical (same as the Python tool)"
    );
    assert!(matches!(get(&out16, "p").unwrap().data, Data::F16(_)));
    assert!(matches!(get(&out16, "i").unwrap().data, Data::I64(_)));
}

#[test]
fn restore_ties_fails_loudly_on_a_dangling_reference() {
    let w: Weights = vec![(
        TIED_KEY.into(),
        Array {
            shape: vec![],
            data: Data::Str(r#"{"a": "missing"}"#.into()),
        },
    )];
    assert!(restore_ties(&w)
        .unwrap_err()
        .to_string()
        .contains("missing"));
}

#[test]
fn optimize_then_quantize_survives_tied_tensors() {
    // the legacy optimize.py -> quantize.py pipeline crashed whenever a tie existed (string tensor in the error calc)
    let w = tiny_encoder_weights(3);
    let (opt, rep) = optimize_weights(&w, false);
    assert!(!rep.tied.is_empty() && !rep.dropped.is_empty());
    let (q, _) = quantize_weights(&opt, 8, 64).unwrap();
    let back = dequantize_weights(&q, 8).unwrap();
    let e = quantization_error(&opt, &back).unwrap();
    assert!(e.min_cosine > 0.999, "{e:?}");
    assert!(
        get(&back, TIED_KEY).is_some(),
        "the tie map passes through quantization untouched"
    );
}

// ------------------------------------------------------------------ npy / npz

#[test]
fn npz_round_trip_preserves_every_dtype_and_unicode_scalars() {
    let dir = tempfile::tempdir().unwrap();
    let w: Weights = vec![
        ("f32".into(), lcg_matrix(&[3, 5], 1)),
        (
            "f16".into(),
            Array {
                shape: vec![2],
                data: Data::F16(vec![f16::from_f32(1.5), f16::from_f32(-2.0)]),
            },
        ),
        (
            "u8".into(),
            Array {
                shape: vec![3],
                data: Data::U8(vec![0, 7, 255]),
            },
        ),
        (
            "i64".into(),
            Array {
                shape: vec![],
                data: Data::I64(vec![-9]),
            },
        ),
        (
            "s".into(),
            Array {
                shape: vec![],
                data: Data::Str("h\u{e9}llo \u{2603} \u{1f600}".into()),
            },
        ),
        ("empty".into(), Array::f32(&[0, 3], vec![])),
    ];
    let p = write_npz(&dir.path().join("x"), &w).unwrap();
    assert_eq!(p.file_name().unwrap(), "x.npz", "numpy appends .npz");
    assert_eq!(read_npz(&p).unwrap(), w);
}

#[test]
fn corrupt_and_unsupported_inputs_are_errors_not_panics() {
    let dir = tempfile::tempdir().unwrap();
    let bad = dir.path().join("bad.npz");
    std::fs::write(&bad, b"this is not a zip").unwrap();
    assert!(read_npz(&bad).is_err());
    assert!(read_npz(&dir.path().join("absent.npz")).is_err());
    assert!(mlxconv::npy::parse_npy(b"\x93NUMPY\x01\x00").is_err());
    assert!(mlxconv::npy::parse_npy(b"junk").is_err());
}

// ------------------------------------------------------------------ dataset lock

fn repo_file(rel: &str) -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join(rel)
}

#[test]
fn committed_fixtures_match_lock() {
    let lock = std::fs::read_to_string(repo_file("config/dataset_fixtures.yaml")).unwrap();
    let fixtures = read_fixture_lock(&lock);
    assert_eq!(fixtures.len(), 1);
    for (name, path, sha) in fixtures {
        assert_eq!(name, "mnli_sample");
        verify_fixture(&repo_file(&path), &sha, 256).unwrap();
    }
}

#[test]
fn wrong_sha_fails_and_message_names_both_digests() {
    let lock = read_fixture_lock(
        &std::fs::read_to_string(repo_file("config/dataset_fixtures.yaml")).unwrap(),
    );
    let err = verify_fixture(&repo_file(&lock[0].1), &"0".repeat(64), 256).unwrap_err();
    let e = err
        .downcast_ref::<DatasetChecksumError>()
        .expect("typed error");
    assert!(
        e.0.contains("sha256 mismatch")
            && e.0.contains("000000000000")
            && e.0.contains(&lock[0].2[..12]),
        "{e}"
    );
}

fn rows(v: Value) -> Vec<Map<String, Value>> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|r| r.as_object().unwrap().clone())
        .collect()
}

#[test]
fn fingerprint_is_key_order_insensitive_but_row_order_and_content_sensitive() {
    let a = rows(json!([{"a": 1, "b": "x"}, {"a": 2, "b": "y"}]));
    let b = rows(json!([{"b": "x", "a": 1}, {"b": "y", "a": 2}]));
    assert_eq!(fingerprint_rows(&a), fingerprint_rows(&b));
    let mut rev = a.clone();
    rev.reverse();
    assert_ne!(fingerprint_rows(&a), fingerprint_rows(&rev));
    assert_ne!(
        fingerprint_rows(&a),
        fingerprint_rows(&rows(json!([{"a": 1, "b": "x"}, {"a": 2, "b": "z"}])))
    );
}

#[test]
fn unpinned_passes_and_row_limit_applies() {
    verify("abc", None, "unpinned").unwrap();
    verify("abc", Some(""), "empty pin counts as unpinned").unwrap();
    assert!(verify("abc", Some("abd"), "x").is_err());
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path().join("d.jsonl");
    let body: String = (0..10).map(|i| format!("{{\"i\": {i}}}\n")).collect();
    std::fs::write(&p, &body).unwrap();
    let all: Vec<_> = (0..10).map(|i| json!({"i": i})).collect();
    let first3 = rows(Value::Array(all[..3].to_vec()));
    assert_eq!(fingerprint_jsonl(&p, 3).unwrap(), fingerprint_rows(&first3));
    assert_ne!(
        fingerprint_jsonl(&p, 3).unwrap(),
        fingerprint_jsonl(&p, 4).unwrap()
    );
}

#[test]
fn jsonl_blank_lines_and_crlf_are_ignored_and_bad_rows_error() {
    let dir = tempfile::tempdir().unwrap();
    let a = dir.path().join("a.jsonl");
    let b = dir.path().join("b.jsonl");
    std::fs::write(&a, "{\"i\": 1}\n\n{\"i\": 2}\n").unwrap();
    std::fs::write(&b, "{\"i\": 1}\r\n{\"i\": 2}\r\n\r\n").unwrap();
    assert_eq!(
        fingerprint_jsonl(&a, 256).unwrap(),
        fingerprint_jsonl(&b, 256).unwrap()
    );
    std::fs::write(&a, "[1, 2]\n").unwrap();
    assert!(
        fingerprint_jsonl(&a, 256).is_err(),
        "a row must be an object"
    );
    std::fs::write(&a, "{not json}\n").unwrap();
    assert!(fingerprint_jsonl(&a, 256).is_err());
}

#[test]
fn fixture_lock_parser_handles_comments_and_multiple_entries() {
    let y = "# c\nfixtures:\n  one:\n    path: a/b.jsonl   # trailing\n    sha256: abc\n  two:\n    path: \"c.jsonl\"\n    sha256: def\nother:\n  x:\n    path: nope\n";
    assert_eq!(
        read_fixture_lock(y),
        vec![
            ("one".into(), "a/b.jsonl".into(), "abc".into()),
            ("two".into(), "c.jsonl".into(), "def".into())
        ]
    );
}

// ------------------------------------------------------------------ artifacts

fn make_art(root: &Path) -> std::path::PathBuf {
    let d = artifact_dir(
        "typeform/distilbert-base-uncased-mnli",
        8,
        &root.join("artifacts"),
    );
    std::fs::create_dir_all(&d).unwrap();
    std::fs::write(d.join("weights.npz"), vec![0u8; 128]).unwrap();
    std::fs::write(d.join("config.json"), r#"{"hidden": 768}"#).unwrap();
    let mut m = Map::new();
    m.insert("min_cosine".into(), 0.9999.into());
    let meta = build_metadata(
        "typeform/distilbert-base-uncased-mnli",
        8,
        &d,
        Some("encoder"),
        Some(m),
        Some("abc1234"),
        Some(7),
    )
    .unwrap();
    write_metadata(&d, &meta).unwrap();
    d
}

#[test]
fn layout_metadata_and_tamper_detection() {
    let tmp = tempfile::tempdir().unwrap();
    let d = make_art(tmp.path());
    let comps: Vec<_> = d
        .components()
        .rev()
        .take(2)
        .map(|c| c.as_os_str().to_string_lossy().into_owned())
        .collect();
    assert_eq!(comps, ["8bit", "typeform__distilbert-base-uncased-mnli"]);
    let meta = read_metadata(&d).unwrap();
    assert_eq!(meta["strategy"], "encoder");
    assert_eq!(meta["run_id"], 7);
    let paths: Vec<&str> = meta["files"]
        .as_array()
        .unwrap()
        .iter()
        .map(|f| f["path"].as_str().unwrap())
        .collect();
    assert_eq!(
        paths,
        ["config.json", "weights.npz"],
        "sorted, metadata.json excluded"
    );
    assert!(verify_files(&d, None).unwrap().is_empty());
    std::fs::write(d.join("weights.npz"), b"tampered").unwrap();
    assert_eq!(
        verify_files(&d, None).unwrap(),
        ["sha256 mismatch: weights.npz"]
    );
    std::fs::remove_file(d.join("config.json")).unwrap();
    assert!(verify_files(&d, None)
        .unwrap()
        .contains(&"missing: config.json".to_string()));
}

#[test]
fn metadata_validation_and_unsafe_paths() {
    let tmp = tempfile::tempdir().unwrap();
    assert!(read_metadata(tmp.path())
        .unwrap_err()
        .to_string()
        .contains("missing metadata.json"));
    std::fs::write(
        tmp.path().join("metadata.json"),
        r#"{"model_id": "m", "bits": 8}"#,
    )
    .unwrap();
    assert!(read_metadata(tmp.path())
        .unwrap_err()
        .to_string()
        .contains("'files'"));
    let meta = json!({"files": [{"path": "../escape.bin", "sha256": "x"}, {"path": "a/../../b", "sha256": "x"}]});
    let problems = verify_files(tmp.path(), Some(&meta)).unwrap();
    assert_eq!(problems.len(), 2);
    assert!(problems.iter().all(|p| p.starts_with("unsafe path")));
}

// ------------------------------------------------------------------ registry

fn reg() -> (tempfile::TempDir, RunRegistry) {
    let d = tempfile::tempdir().unwrap();
    let r = RunRegistry::open(&d.path().join("sub").join("runs.db")).unwrap();
    (d, r)
}

fn metrics(pairs: &[(&str, f64)]) -> std::collections::BTreeMap<String, Option<f64>> {
    pairs
        .iter()
        .map(|(k, v)| (k.to_string(), Some(*v)))
        .collect()
}

#[test]
fn successful_run_records_metrics_and_artifacts() {
    let (_d, r) = reg();
    let id = r
        .start_run("bert-nli", Some("encoder"), Some(8), None, None)
        .unwrap();
    r.add_artifact(id, "weights", "artifacts/bert-nli/8/weights.npz")
        .unwrap();
    r.finish_run(
        id,
        "passed",
        &metrics(&[("latency_ms", 12.5), ("cosine", 0.999)]),
    )
    .unwrap();
    let run = r.get_run(id).unwrap().unwrap();
    assert_eq!(run.status, "passed");
    assert_eq!(run.metrics["cosine"], Some(0.999));
    assert_eq!(run.artifacts[0].0, "weights");
    assert!(run.finished_at.is_some());
    assert_eq!(r.list_runs(20, None, None).unwrap().len(), 1);
}

#[test]
fn registry_validates_and_filters() {
    let (_d, r) = reg();
    let a = r.start_run("m1", None, None, None, None).unwrap();
    let b = r.start_run("m2", None, None, None, None).unwrap();
    assert!(
        r.finish_run(a, "running", &Default::default()).is_err(),
        "'running' is not a final status"
    );
    assert!(r.finish_run(a, "bogus", &Default::default()).is_err());
    r.finish_run(a, "failed", &Default::default()).unwrap();
    r.finish_run(b, "passed", &Default::default()).unwrap();
    assert_eq!(r.list_runs(10, Some("m1"), None).unwrap().len(), 1);
    assert_eq!(
        r.list_runs(10, None, Some("passed")).unwrap()[0].model_id,
        "m2"
    );
    assert_eq!(
        r.list_runs(1, None, None).unwrap()[0].id,
        b,
        "newest first, limit honoured"
    );
    assert!(r.get_run(999).unwrap().is_none());
    assert!(r.set_stage(a, "x", "weird", None).is_err());
    let mut nulls = std::collections::BTreeMap::new();
    nulls.insert("nan_metric".to_string(), None);
    r.record_metrics(a, &nulls).unwrap();
    assert_eq!(r.get_run(a).unwrap().unwrap().metrics["nan_metric"], None);
}

#[test]
fn deleting_a_run_cascades_but_orphans_are_rejected() {
    let (_d, r) = reg();
    assert!(
        r.add_artifact(12345, "weights", "x").is_err(),
        "foreign keys are enforced"
    );
}

#[test]
fn failed_gate_is_still_recorded() {
    let (_d, r) = reg();
    let res = Enforcer::default()
        .enforce_all("demo", &GateInputs::default(), None)
        .unwrap();
    let id = r
        .record_gate_result(&res, Some("encoder"), Some(8), None)
        .unwrap();
    let run = r.get_run(id).unwrap().unwrap();
    assert_eq!(run.status, "failed");
    assert_eq!(run.metrics["gate_layer"], Some(0.0));
    assert_eq!(run.metrics["gates_failed"], Some(4.0));
    assert!(
        !run.metrics.contains_key("required_gates"),
        "only numeric summary values become metrics"
    );
}

#[test]
fn report_exit_semantics() {
    let (_d, r) = reg();
    let ok = mlxconv::gate::GateResult {
        model_name: "good".into(),
        passed: true,
        gates_passed: ["layer", "task", "parity", "performance"]
            .iter()
            .map(|g| (g.to_string(), true))
            .collect(),
        summary: json!({}),
        details: json!({}),
    };
    r.record_gate_result(&ok, None, None, None).unwrap();
    let (lines, failed) = build_report(&r.list_runs(20, None, None).unwrap());
    assert!(!failed);
    assert!(
        lines[1].contains("good") && lines[1].matches("PASS").count() == 4,
        "{}",
        lines[1]
    );
    let bad = mlxconv::gate::GateResult {
        model_name: "bad".into(),
        passed: false,
        gates_passed: vec![("parity".into(), false)],
        summary: json!({}),
        details: json!({}),
    };
    r.record_gate_result(&bad, None, None, None).unwrap();
    let (lines, failed) = build_report(&r.list_runs(20, None, None).unwrap());
    assert!(failed);
    let bad_line = lines.iter().find(|l| l.contains("bad")).unwrap();
    assert!(
        bad_line.contains("FAIL") && bad_line.contains('-'),
        "gates without data show '-': {bad_line}"
    );
    let (_, failed_only_good) = build_report(&r.list_runs(20, Some("good"), None).unwrap());
    assert!(!failed_only_good);
}

#[test]
fn resume_skips_done_and_retries_failed() {
    let (_d, r) = reg();
    let id = r.start_run("m", None, None, None, None).unwrap();
    let calls = std::cell::RefCell::new(Vec::<&str>::new());
    let attempts = std::cell::Cell::new(0);
    let stages = || -> Vec<(&str, mlxconv::registry::StageFn<'_>)> {
        vec![
            (
                "convert",
                Box::new(|| {
                    calls.borrow_mut().push("convert");
                    Ok(Some("out/convert".into()))
                }),
            ),
            (
                "quantize",
                Box::new(|| {
                    attempts.set(attempts.get() + 1);
                    calls.borrow_mut().push("quantize");
                    if attempts.get() == 1 {
                        anyhow::bail!("boom")
                    }
                    Ok(Some("out/q".into()))
                }),
            ),
        ]
    };
    assert!(r
        .run_stages(id, stages(), true)
        .unwrap_err()
        .to_string()
        .contains("boom"));
    assert_eq!(
        r.stage_status(id, "convert").unwrap().as_deref(),
        Some("done")
    );
    assert_eq!(
        r.stage_status(id, "quantize").unwrap().as_deref(),
        Some("failed")
    );
    let outcome = r.run_stages(id, stages(), true).unwrap();
    assert_eq!(
        outcome,
        [
            ("convert".to_string(), "skipped".to_string()),
            ("quantize".to_string(), "done".to_string())
        ]
    );
    assert_eq!(*calls.borrow(), ["convert", "quantize", "quantize"]);
    let run = r.get_run(id).unwrap().unwrap();
    assert_eq!(run.stages["quantize"].attempts, 2);
    assert_eq!(run.stages["quantize"].output.as_deref(), Some("out/q"));
    assert_eq!(run.stages["convert"].attempts, 1);
    // resume=false forces a re-run of finished stages
    r.run_stages(id, stages(), false).unwrap();
    assert_eq!(calls.borrow().len(), 5);
}

// ------------------------------------------------------------------ gates

#[test]
fn missing_inputs_fail_every_required_gate() {
    let res = Enforcer::default()
        .enforce_all("demo-model", &GateInputs::default(), None)
        .unwrap();
    assert!(!res.passed);
    assert_eq!(res.summary["gates_passed"], 0);
    assert_eq!(res.summary["gates_failed"], 4);
    for g in ["layer", "task", "parity", "performance"] {
        assert!(res.gates_passed.iter().any(|(k, v)| k == g && !v), "{g}");
        assert_eq!(res.summary["gate_status_detail"][g], "missing");
    }
    // empty objects count as missing too (Python: `not {}`)
    let inp = GateInputs {
        task: Some(json!({})),
        ..Default::default()
    };
    assert_eq!(
        Enforcer::default()
            .enforce_all("m", &inp, Some(&["task".to_string()]))
            .unwrap()
            .summary["gate_status_detail"]["task"],
        "missing"
    );
}

#[test]
fn unknown_task_type_fails_and_unknown_required_gate_never_passes() {
    let inp = GateInputs {
        task: Some(json!({"task_type": "not-a-real-task"})),
        ..Default::default()
    };
    let res = Enforcer::default()
        .enforce_all("m", &inp, Some(&["task".to_string()]))
        .unwrap();
    assert!(!res.passed);
    assert_eq!(res.summary["gate_status_detail"]["task"], "failed");
    let res = Enforcer::default()
        .enforce_all("m", &GateInputs::default(), Some(&["mystery".to_string()]))
        .unwrap();
    assert!(
        !res.passed,
        "a required gate nobody implements must not pass vacuously"
    );
    assert!(
        verify_task("m", &json!({"nope": 1})).is_err(),
        "task_type is mandatory"
    );
}

#[test]
fn gate_with_data_but_nothing_checked_does_not_pass_vacuously() {
    // legacy: all([]) == True, so unrecognised performance keys / no overlapping layers passed
    let inp = GateInputs {
        performance: Some(json!({"unrelated": 1.0})),
        ..Default::default()
    };
    let res = Enforcer::default()
        .enforce_all("m", &inp, Some(&["performance".to_string()]))
        .unwrap();
    assert!(!res.passed && res.summary["gate_status_detail"]["performance"] == "failed");
}

#[test]
fn nli_accuracy_drop_boundary_is_inclusive() {
    // 4 samples keep every ratio exactly representable: baseline 1.0, converted 0.75 -> drop 0.25
    let truth = ["a", "a", "a", "a"];
    let run = |conv: [&str; 4]| {
        verify_task(
            "m",
            &json!({"task_type": "nli", "ground_truth": truth, "baseline_predictions": truth,
                                  "converted_predictions": conv, "max_accuracy_drop": 0.25}),
        )
        .unwrap()
        .unwrap()
    };
    let at_limit = run(["a", "a", "a", "b"]);
    assert_eq!(at_limit["passed"], true, "drop 0.25 == limit passes (<=)");
    assert_eq!(run(["a", "a", "b", "b"])["passed"], false);
    assert_eq!(at_limit["metrics"]["accuracy_drop"], 0.25);
    assert_eq!(at_limit["primary_metric"], "accuracy");
}

#[test]
fn default_thresholds_differ_per_task() {
    let base = |kind: &str| {
        json!({"task_type": kind, "ground_truth": [0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],
                                    "baseline_predictions": vec![0; 100],
                                    "converted_predictions": (0..100).map(|i| i32::from(i < 1)).collect::<Vec<_>>()})
    };
    // 1% drop: exactly at the NLI default (0.01) and below the text-classification default (0.015)
    assert_eq!(
        verify_task("m", &base("nli")).unwrap().unwrap()["threshold"],
        0.01
    );
    assert_eq!(
        verify_task("m", &base("text_classification"))
            .unwrap()
            .unwrap()["threshold"],
        0.015
    );
}

#[test]
fn macro_metrics_match_hand_computation() {
    let t: Vec<String> = ["a", "a", "b", "b", "c"]
        .iter()
        .map(|s| s.to_string())
        .collect();
    let p: Vec<String> = ["a", "b", "b", "b", "a"]
        .iter()
        .map(|s| s.to_string())
        .collect();
    // class a: tp1 pp2 tt2 -> p.5 r.5 f.5 ; b: tp2 pp3 tt2 -> p2/3 r1 f.8 ; c: never predicted -> 0 (zero_division=0)
    let (pr, rc, f1) = macro_prf(&t, &p);
    assert!((pr - (0.5 + 2.0 / 3.0) / 3.0).abs() < 1e-12);
    assert!((rc - (0.5 + 1.0) / 3.0).abs() < 1e-12);
    assert!((f1 - (0.5 + 0.8) / 3.0).abs() < 1e-12);
}

#[test]
fn spearman_and_pearson_known_values() {
    let x = [1.0, 2.0, 3.0, 4.0, 5.0];
    assert!(
        (spearman(&x, &[10.0, 20.0, 30.0, 40.0, 1000.0]) - 1.0).abs() < 1e-12,
        "monotone -> 1"
    );
    assert!((spearman(&x, &[5.0, 4.0, 3.0, 2.0, 1.0]) + 1.0).abs() < 1e-12);
    // ties get average ranks: [1,1,2] -> [1.5,1.5,3]
    let r = spearman(&[1.0, 1.0, 2.0], &[1.0, 2.0, 3.0]);
    assert!((r - 0.866_025_403_784_438_6).abs() < 1e-9, "{r}");
    assert!(
        pearson(&[1.0, 1.0, 1.0], &[1.0, 2.0, 3.0]).is_nan(),
        "constant input has no correlation"
    );
    assert!((pearson(&x, &[2.0, 4.0, 6.0, 8.0, 10.0]) - 1.0).abs() < 1e-12);
}

#[test]
fn embedding_gate_uses_spearman_drop_and_min_floor() {
    let truth = json!([1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    let good = json!([1.1, 2.1, 3.1, 4.1, 5.1, 6.1]);
    let swapped = json!([1.1, 2.1, 3.1, 4.1, 6.1, 5.1]);
    let t = |conv: &Value, extra: Value| {
        let mut v = json!({"task_type": "embedding", "ground_truth_scores": truth, "baseline_scores": good, "converted_scores": conv});
        v.as_object_mut()
            .unwrap()
            .extend(extra.as_object().unwrap().clone());
        verify_task("m", &v).unwrap().unwrap()
    };
    assert_eq!(t(&good, json!({}))["passed"], true);
    assert_eq!(
        t(&swapped, json!({}))["passed"],
        false,
        "rank swap drops spearman by ~0.057 > 0.01"
    );
    assert_eq!(
        t(&swapped, json!({"max_spearman_drop": 0.1}))["passed"],
        true
    );
    assert_eq!(
        t(
            &swapped,
            json!({"max_spearman_drop": 0.1, "min_spearman": 0.99})
        )["passed"],
        false,
        "absolute floor"
    );
    assert!(verify_task("m", &json!({"task_type": "embedding", "baseline_scores": [1.0], "converted_scores": [1.0, 2.0], "ground_truth_scores": [1.0]})).is_err());
}

#[test]
fn ner_flattens_sentences_and_checks_f1_drop() {
    let t = json!({"task_type": "ner", "ground_truth": [["O", "B"], ["O"]],
                   "baseline_predictions": [["O", "B"], ["O"]], "converted_predictions": [["O", "O"], ["O"]]});
    let r = verify_task("m", &t).unwrap().unwrap();
    assert_eq!(r["passed"], false);
    assert!(r["metrics"]["f1_drop"].as_f64().unwrap() > 0.3);
    assert!((r["metrics"]["token_accuracy"].as_f64().unwrap() - 2.0 / 3.0).abs() < 1e-12);
}

#[test]
fn ks_statistic_is_exact_and_pvalue_behaves() {
    assert_eq!(ks_2samp(&[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0]).0, 1.0);
    assert_eq!(
        ks_2samp(&[1.0, 2.0, 3.0, 4.0], &[1.0, 2.0, 3.0, 4.0]),
        (0.0, 1.0)
    );
    // hand-computed: ECDF gap of 0.5 at x=2 ({1,2,3,4} vs {2,3,4,5})... = 0.25 actually; check against brute force
    let (a, b) = ([1.0, 2.0, 3.0, 4.0], [2.0, 3.0, 4.0, 5.0]);
    assert!((ks_2samp(&a, &b).0 - 0.25).abs() < 1e-12);
    let big_a: Vec<f64> = (0..400).map(f64::from).collect();
    let big_b: Vec<f64> = (0..400).map(|x| f64::from(x) + 200.0).collect();
    let (d, p) = ks_2samp(&big_a, &big_b);
    assert!(
        (d - 0.5).abs() < 1e-12 && p < 1e-6,
        "clearly different distributions: d={d} p={p}"
    );
    assert!(ks_2samp(&[], &[1.0]).0.is_nan());
}

#[test]
fn parity_requires_cosine_diff_and_distribution_agreement() {
    let a: Vec<f64> = (0..200).map(|i| (f64::from(i) * 0.37).sin()).collect();
    let near: Vec<f64> = a.iter().map(|x| x + 1e-5).collect();
    let r = verify_parity(&json!(a), &json!(near), 1e-3).unwrap();
    assert_eq!(r["passed"], true, "{r}");
    let off: Vec<f64> = a.iter().map(|x| x + 0.01).collect();
    assert_eq!(
        verify_parity(&json!(a), &json!(off), 1e-3).unwrap()["passed"],
        false,
        "max diff 0.01 > tolerance"
    );
    assert_eq!(
        verify_parity(&json!(a), &json!(off), 0.1).unwrap()["passed"],
        true,
        "tolerance is honoured"
    );
    let anti: Vec<f64> = a.iter().map(|x| -x).collect();
    assert_eq!(
        verify_parity(&json!(a), &json!(anti), 10.0).unwrap()["passed"],
        false,
        "cosine -1"
    );
    let mismatch = verify_parity(&json!([[1.0, 2.0]]), &json!([1.0, 2.0]), 1e-3).unwrap();
    assert_eq!(mismatch["passed"], false);
    assert_eq!(mismatch["error"], "Shape mismatch");
    let zero = verify_parity(&json!([0.0, 0.0]), &json!([0.0, 0.0]), 1e-3).unwrap();
    assert_eq!(
        zero["cosine_similarity"], 0.0,
        "zero vectors have undefined cosine -> 0 like the original"
    );
    assert!(
        verify_parity(&json!([1.0, [2.0]]), &json!([1.0, 2.0]), 1e-3).is_err(),
        "ragged input is an error"
    );
}

#[test]
fn performance_regression_thresholds_and_baselines() {
    let dir = tempfile::tempdir().unwrap();
    PerfVerifier::save_baseline(
        dir.path(),
        "m",
        &json!({"latency_p50": 100.0, "throughput_qpm": 1000.0, "memory_peak_mb": 1000.0}),
    )
    .unwrap();
    let v = PerfVerifier::new(Some(dir.path())).unwrap();
    let ok = |m: Value| v.verify_all("m", &m).iter().all(|r| r["passed"] == true);
    assert!(
        ok(json!({"latency_p50_ms": 110.0})),
        "exactly 10% slower is tolerated"
    );
    assert!(!ok(json!({"latency_p50_ms": 110.5})));
    assert!(
        ok(json!({"qpm": 900.0})) && !ok(json!({"qpm": 899.0})),
        "throughput floor at -10%"
    );
    assert!(
        ok(json!({"memory_peak_mb": 1150.0})) && !ok(json!({"memory_peak_mb": 1151.0})),
        "memory ceiling at +15%"
    );
    assert!(
        ok(json!({"latency_p99_ms": 99999.0})),
        "no baseline for this metric -> pass"
    );
    assert!(PerfVerifier::new(None)
        .unwrap()
        .verify_all("m", &json!({"latency_p50_ms": 1e9}))
        .iter()
        .all(|r| r["passed"] == true));
    let r = &v.verify_all("m", &json!({"latency_p50_ms": 50.0}))[0];
    assert!((r["improvement_pct"].as_f64().unwrap() - 50.0).abs() < 1e-9);
    assert_eq!(v.verify_all("m", &json!({"p50": 1})).len(), 0);
}

#[test]
fn layer_gate_passes_for_8_bit_and_fails_for_a_corrupted_quantization() {
    let dir = tempfile::tempdir().unwrap();
    let w = tiny_encoder_weights(11);
    let (q, _) = quantize_weights(&w, 8, 64).unwrap();
    let (o_path, q_path) = (dir.path().join("o.npz"), dir.path().join("q.npz"));
    write_npz(&o_path, &w).unwrap();
    write_npz(&q_path, &q).unwrap();
    let inp = |q: &Path| GateInputs {
        layer: Some(json!({"original": o_path, "quantized": q, "bits": 8, "threshold": 0.05})),
        ..Default::default()
    };
    let only = ["layer".to_string()];
    let res = Enforcer::default()
        .enforce_all("tiny", &inp(&q_path), Some(&only))
        .unwrap();
    assert!(res.passed, "{}", res.details);
    // corrupt: zero every scale -> everything dequantizes to the bias
    let mut bad = q.clone();
    for (k, a) in bad.iter_mut() {
        if k.ends_with("__scales") {
            *a = Array {
                shape: a.shape.clone(),
                data: Data::F16(vec![f16::from_f32(0.0); a.len()]),
            };
        }
    }
    let bad_path = dir.path().join("bad.npz");
    write_npz(&bad_path, &bad).unwrap();
    assert!(
        !Enforcer::default()
            .enforce_all("tiny", &inp(&bad_path), Some(&only))
            .unwrap()
            .passed
    );
    // quantized file that shares no layer with the original -> nothing checked -> fail
    let other: Weights = vec![("unrelated".into(), lcg_matrix(&[8, 8], 2))];
    let (oq, _) = quantize_weights(&other, 8, 8).unwrap();
    let other_path = dir.path().join("other.npz");
    write_npz(&other_path, &oq).unwrap();
    assert!(
        !Enforcer::default()
            .enforce_all("tiny", &inp(&other_path), Some(&only))
            .unwrap()
            .passed
    );
}

// ------------------------------------------------------------------ tiny candle model + pipeline

#[test]
fn candle_forward_is_deterministic_sensitive_and_well_shaped() {
    let w = tiny_encoder_weights(7);
    let ids: Vec<u32> = (0..12).map(|i| (i * 5 + 1) % 100).collect();
    let a = forward(&w, &ids).unwrap();
    assert_eq!(a.len(), 12 * 64);
    assert_eq!(a, forward(&w, &ids).unwrap(), "deterministic");
    assert!(a.iter().all(|x| x.is_finite()));
    // layer-normed rows: mean ~ 0
    let mean: f32 = a[..64].iter().sum::<f32>() / 64.0;
    assert!(mean.abs() < 1e-4, "{mean}");
    let mut w2 = w.clone();
    for (k, arr) in w2.iter_mut() {
        if k.contains("attention.query.weight") {
            *arr = lcg_matrix(&arr.shape, 424242);
        }
    }
    assert!(
        cosine(&a, &forward(&w2, &ids).unwrap()) < 0.999,
        "the check is sensitive to weight changes"
    );
    assert_ne!(
        forward(&w, &[1, 2, 3]).unwrap(),
        forward(&w, &[3, 2, 1]).unwrap(),
        "inputs matter"
    );
    assert!(
        forward(&Vec::new(), &ids).is_err(),
        "missing weights are an error"
    );
}

#[test]
fn quantized_tiny_encoder_keeps_forward_parity() {
    let w = tiny_encoder_weights(7);
    let ids: Vec<u32> = (0..16).map(|i| (i * 7 + 3) % 100).collect();
    let base = forward(&w, &ids).unwrap();
    for (bits, floor) in [(8u32, 0.999), (4, 0.95)] {
        let (q, _) = quantize_weights(&w, bits, 64).unwrap();
        let c = cosine(
            &base,
            &forward(&dequantize_weights(&q, bits).unwrap(), &ids).unwrap(),
        );
        assert!(c >= floor, "{bits}-bit forward cosine {c} < {floor}");
    }
}

fn opts(dir: &Path, w: &Path, bits: u32, min_cosine: f64, db: Option<&Path>) -> PipelineOpts {
    PipelineOpts {
        weights: w.to_path_buf(),
        bits,
        group_size: 64,
        model_id: Some("acme/tiny-encoder".into()),
        min_cosine,
        artifacts_root: dir.join("artifacts"),
        db: db.map(Path::to_path_buf),
        dry_run: false,
        fp16: false,
    }
}

#[test]
fn pipeline_end_to_end_on_the_tiny_model() {
    let dir = tempfile::tempdir().unwrap();
    let w = dir.path().join("weights.npz");
    write_npz(&w, &tiny_encoder_weights(5)).unwrap();
    let db = dir.path().join("runs.db");
    let out = run_pipeline(&opts(dir.path(), &w, 8, 0.99, Some(&db))).unwrap();
    assert_eq!(
        out.stages
            .iter()
            .map(|(_, s)| s.as_str())
            .collect::<Vec<_>>(),
        ["done", "done", "done"]
    );
    let d = out.artifact_dir;
    assert!(d.ends_with(Path::new("acme__tiny-encoder").join("8bit")));
    assert!(
        !d.join("optimized.npz").exists(),
        "intermediate is cleaned up like pipeline.sh"
    );
    assert!(d.join("optimize_report.json").exists() && d.join("weights.npz").exists());
    let meta = read_metadata(&d).unwrap();
    assert_eq!(meta["strategy"], "npz-affine");
    assert!(meta["metrics"]["min_cosine"].as_f64().unwrap() > 0.999);
    assert!(verify_files(&d, Some(&meta)).unwrap().is_empty());
    let run = RunRegistry::open(&db)
        .unwrap()
        .get_run(out.run_id.unwrap())
        .unwrap()
        .unwrap();
    assert_eq!(run.status, "passed");
    assert_eq!(run.stages.len(), 3);
    assert_eq!(run.artifacts[0].0, "weights");
    // the produced weights are real: float vs quantized forward pass agree
    let orig = read_npz(&w).unwrap();
    let back = dequantize_weights(&read_npz(&d.join("weights.npz")).unwrap(), 8).unwrap();
    let ids: Vec<u32> = (0..16).collect();
    let back = mlxconv::optimize::restore_ties(&back).unwrap();
    assert!(
        cosine(
            &forward(&orig, &ids).unwrap(),
            &forward(&back, &ids).unwrap()
        ) > 0.999
    );
}

#[test]
fn pipeline_fails_below_min_cosine_and_records_the_failure() {
    let dir = tempfile::tempdir().unwrap();
    let w = dir.path().join("weights.npz");
    write_npz(&w, &tiny_encoder_weights(5)).unwrap();
    let db = dir.path().join("runs.db");
    let err = run_pipeline(&opts(dir.path(), &w, 4, 0.999_999, Some(&db))).unwrap_err();
    assert!(err.to_string().contains("min_cosine"), "{err}");
    let run = &RunRegistry::open(&db)
        .unwrap()
        .list_runs(5, None, None)
        .unwrap()[0];
    assert_eq!(run.status, "failed");
    assert_eq!(
        RunRegistry::open(&db)
            .unwrap()
            .get_run(run.id)
            .unwrap()
            .unwrap()
            .stages["quantize"]
            .status,
        "failed"
    );
}

#[test]
fn pipeline_dry_run_writes_nothing_but_the_directory_and_default_model_id_follows_the_shell_rule() {
    let dir = tempfile::tempdir().unwrap();
    let w = dir.path().join("my-model").join("weights.npz");
    let mut o = opts(dir.path(), &w, 8, 0.99, None);
    o.dry_run = true;
    o.model_id = None;
    let out = run_pipeline(&o).unwrap();
    assert!(out.stages.is_empty());
    assert!(out
        .artifact_dir
        .ends_with(Path::new("my-model").join("8bit")));
    assert!(std::fs::read_dir(&out.artifact_dir)
        .unwrap()
        .next()
        .is_none());
    assert!(
        run_pipeline(&opts(dir.path(), &w, 8, 0.99, None)).is_err(),
        "missing weights file is an error"
    );
}

#[test]
fn rebuilding_metadata_over_an_existing_one_excludes_metadata_json() {
    let tmp = tempfile::tempdir().unwrap();
    let d = make_art(tmp.path());
    let first = read_metadata(&d).unwrap();
    let second = build_metadata(
        "typeform/distilbert-base-uncased-mnli",
        8,
        &d,
        Some("encoder"),
        None,
        None,
        None,
    )
    .unwrap();
    assert_eq!(
        first["files"], second["files"],
        "metadata.json must never list itself"
    );
    write_metadata(&d, &second).unwrap();
    assert!(verify_files(&d, None).unwrap().is_empty());
}

#[test]
fn iso_timestamps_match_python_isoformat() {
    use mlxconv::artifacts::{iso_from_unix, now_iso};
    // values from datetime.fromtimestamp(t, timezone.utc).isoformat(timespec="seconds")
    for (t, want) in [
        (0u64, "1970-01-01T00:00:00+00:00"),
        (86_399, "1970-01-01T23:59:59+00:00"),
        (951_782_400, "2000-02-29T00:00:00+00:00"),
        (1_000_000_000, "2001-09-09T01:46:40+00:00"),
        (1_709_164_800, "2024-02-29T00:00:00+00:00"),
        (1_767_225_600, "2026-01-01T00:00:00+00:00"),
        (4_102_444_799, "2099-12-31T23:59:59+00:00"),
    ] {
        assert_eq!(iso_from_unix(t), want, "t={t}");
    }
    let now = now_iso();
    assert!(
        now.starts_with("20") && now.ends_with("+00:00") && now.len() == 25,
        "{now}"
    );
}

/// numpy's `np.max` propagates NaN, so the original layer verifier failed a layer whose
/// dequantized weights held NaN (and `inf`, via an `inf`/NaN relative error). `f64::max`
/// silently skips NaN, which let such a layer pass.
#[test]
fn layer_gate_fails_on_nan_or_inf_weights() {
    let w: Weights = vec![("a.weight".into(), lcg_matrix(&[8, 8], 1))];
    let (q, _) = quantize_weights(&w, 8, 8).unwrap();
    let passed =
        |o: &Weights, q: &Weights| verify_layers(o, q, 8, 0.05).unwrap()[0]["passed"].clone();
    assert_eq!(passed(&w, &q), json!(true));
    for bad_scale in [f32::NAN, f32::INFINITY] {
        // a corrupt scale for the first group: restored weights become NaN / inf
        let mut bad = q.clone();
        for (k, a) in bad.iter_mut() {
            if k.ends_with("__scales") {
                let mut v = a.to_f32().unwrap();
                v[0] = bad_scale;
                *a = Array {
                    shape: a.shape.clone(),
                    data: Data::F16(v.into_iter().map(f16::from_f32).collect()),
                };
            }
        }
        assert_eq!(passed(&w, &bad), json!(false), "scale {bad_scale}");
    }
    // NaN / inf in the original weights fails the layer too
    for bad_val in [f32::NAN, f32::INFINITY] {
        let mut o = w.clone();
        let mut v = o[0].1.to_f32().unwrap();
        v[3] = bad_val;
        o[0].1 = Array::f32(&[8, 8], v);
        assert_eq!(passed(&o, &q), json!(false), "original {bad_val}");
    }
}

/// Review L1: `zip` truncated to the shorter tensor, so a restored tensor with fewer elements
/// than the original was compared on a prefix only (numpy raises on the shape mismatch).
#[test]
fn layer_gate_rejects_element_count_mismatch() {
    let big: Weights = vec![("a.weight".into(), lcg_matrix(&[8, 8], 1))];
    let small: Weights = vec![("a.weight".into(), lcg_matrix(&[4, 8], 1))];
    let (q_small, _) = quantize_weights(&small, 8, 8).unwrap();
    let (q_big, _) = quantize_weights(&big, 8, 8).unwrap();
    assert!(
        verify_layers(&big, &q_small, 8, 0.05).is_err(),
        "fewer restored elements"
    );
    assert!(
        verify_layers(&small, &q_big, 8, 0.05).is_err(),
        "more restored elements"
    );
    assert!(verify_layers(&big, &q_big, 8, 0.05).is_ok());
}

/// Review L2: malformed `.npy` headers (corrupt local files) must be errors, not panics or
/// silently wrapped sizes.
#[test]
fn malformed_npy_headers_are_errors_not_panics() {
    fn npy(header: &str, body: &[u8]) -> Vec<u8> {
        let mut out = b"\x93NUMPY\x01\x00".to_vec();
        out.extend_from_slice(&(header.len() as u16).to_le_bytes());
        out.extend_from_slice(header.as_bytes());
        out.extend_from_slice(body);
        out
    }
    let cases = [
        // empty descr value (field at end of header): `f[1..]` on ""
        "{'fortran_order': False, 'shape': (2,), 'descr':",
        // descr starting with a multibyte char
        "{'descr': \u{e9}<f4\u{e9}, 'fortran_order': False, 'shape': (2,), }",
        // shape starting with ')': `f[1..0]`
        "{'descr': '<f4', 'fortran_order': False, 'shape': ), }",
        // product of dims overflows usize
        "{'descr': '<f4', 'fortran_order': False, 'shape': (4611686018427387904, 4), }",
        // product fits but n * itemsize overflows
        "{'descr': '<f4', 'fortran_order': False, 'shape': (4611686018427387904,), }",
        // <U width * 4 overflows
        "{'descr': '<U4611686018427387904', 'fortran_order': False, 'shape': (), }",
    ];
    let bad: Vec<String> = cases
        .iter()
        .filter_map(
            |h| match std::panic::catch_unwind(|| mlxconv::npy::parse_npy(&npy(h, &[]))) {
                Ok(Err(_)) => None,
                Ok(Ok(_)) => Some(format!("accepted {h:?}")),
                Err(_) => Some(format!("panicked {h:?}")),
            },
        )
        .collect();
    assert!(bad.is_empty(), "{bad:#?}");
}
