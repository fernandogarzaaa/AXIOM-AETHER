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
