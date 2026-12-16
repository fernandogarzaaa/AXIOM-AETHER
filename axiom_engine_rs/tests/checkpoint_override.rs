#![cfg(unix)]

use std::{fs, process::Command};

#[test]
fn mcp_only_prefers_home_when_checkpoint_is_omitted() {
    let home = tempfile::tempdir().unwrap();
    let models = home.path().join(".axiom/models");
    fs::create_dir_all(&models).unwrap();
    let name = "axiom_kernel_v1.safetensors";
    let local = home.path().join(name);
    let installed = models.join(name);
    // Empty safetensors dictionaries let the pipeline report which file it loaded.
    for path in [&local, &installed] {
        fs::write(path, b"\x08\0\0\0\0\0\0\0{}      ").unwrap();
    }

    let run = |args: &[&str], env: &[(&str, &str)], expected: &str, bpe: bool| {
        let out = Command::new(env!("CARGO_BIN_EXE_axiom"))
            .args(["--mode", "mcp"])
            .args(args)
            .env_clear()
            .envs(env.iter().copied())
            .env("HOME", home.path())
            .current_dir(home.path())
            .output()
            .unwrap();
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(out.status.success(), "{stderr}");
        let expected_line = format!("[+] Loaded checkpoint from {expected}");
        assert!(stderr.lines().any(|line| line == expected_line), "{stderr}");
        assert_eq!(stderr.contains("PRODUCTION MODEL = BPE"), bpe, "{stderr}");
    };
    let pin = ["--checkpoint", name];
    run(&[], &[], installed.to_str().unwrap(), false);
    run(&pin, &[], name, false);

    let production = models.join("axiom_production_bpe.bin");
    fs::copy(&installed, &production).unwrap();
    fs::write(
        models.join("axiom_bpe.json"),
        r#"{"version":"1.0","model":{"type":"BPE","vocab":{"a":0,"b":1,"c":2},"merges":[]}}"#,
    )
    .unwrap();
    run(&[], &[], production.to_str().unwrap(), true);
    run(&pin, &[], name, false);
    run(&pin, &[("AXIOM_PRODUCTION_BPE", "1")], name, true);
    let relative = ".axiom/models/axiom_production_bpe.bin";
    run(&["--checkpoint", relative], &[], relative, true);
}

#[test]
fn mcp_reports_an_unreadable_fallback_instead_of_using_random_weights() {
    let home = tempfile::tempdir().unwrap();
    let name = "axiom_kernel_v1.safetensors";
    std::os::unix::fs::symlink(name, home.path().join(name)).unwrap();
    let out = Command::new(env!("CARGO_BIN_EXE_axiom"))
        .args(["--mode", "mcp"])
        .env_clear()
        .env("HOME", home.path())
        .current_dir(home.path())
        .output()
        .unwrap();
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(!out.status.success(), "{stderr}");
    assert!(stderr.contains(name), "{stderr}");
}

#[test]
fn mcp_loads_a_pinned_copy_with_its_own_dimensions() {
    use candle_core::{DType, Device, Tensor};

    let home = tempfile::tempdir().unwrap();
    let models = home.path().join(".axiom/models");
    fs::create_dir_all(&models).unwrap();
    let installed = models.join("axiom_production_bpe.bin");
    let embeddings = Tensor::zeros((3, 256), DType::F32, &Device::Cpu).unwrap();
    candle_core::safetensors::save(
        &std::collections::HashMap::from([("embeddings.weight".to_string(), embeddings)]),
        &installed,
    )
    .unwrap();
    fs::write(
        models.join("axiom_bpe.json"),
        r#"{"version":"1.0","model":{"type":"BPE","vocab":{"a":0,"b":1,"c":2},"merges":[]}}"#,
    )
    .unwrap();
    fs::copy(installed, home.path().join("copy.bin")).unwrap();
    fs::write(
        home.path().join("copy.meta.json"),
        r#"{"d_model":256,"n_layers":1,"vocab_size":3,"lr_inner":0.001,"norm_eps":1e-6,"val_ce":3.0,"tokenizer":"checkpoints/axiom_bpe.json"}"#,
    )
    .unwrap();
    let out = Command::new(env!("CARGO_BIN_EXE_axiom"))
        .args(["--mode", "mcp", "--checkpoint", "copy.bin"])
        .env_clear()
        .env("HOME", home.path())
        .current_dir(home.path())
        .output()
        .unwrap();
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "{stderr}");
    assert!(
        stderr.contains("[+] Loaded checkpoint from copy.bin"),
        "{stderr}"
    );
    assert!(stderr.contains("[+] Loaded tokenizer from"), "{stderr}");
}
