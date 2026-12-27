use axiom_engine::skeleton::skeletonize_ranked;
use std::hint::black_box;
use std::io::{self, Write};
use std::time::Instant;

fn main() -> io::Result<()> {
    let mut inputs = Vec::new();
    for path in std::env::args().skip(1) {
        let lang = if path.ends_with(".rs") { "rust" } else { "" };
        inputs.push((std::fs::read_to_string(path)?, lang));
    }
    if inputs.is_empty() {
        let count = 4096;
        let source = (0..count)
            .map(|i| format!("def task_{i}(x):\n    return task_{}(x)\n", (i + 1) % count))
            .collect();
        inputs.push((source, "python"));
    }

    let start = Instant::now();
    let outputs: Vec<_> = inputs
        .iter()
        .map(|(text, lang)| skeletonize_ranked(black_box(text), lang, Some(512)))
        .collect();
    let elapsed = start.elapsed();
    let mut stdout = io::stdout().lock();
    for digest in outputs {
        writeln!(stdout, "{}\n{digest}", digest.len())?;
    }
    eprintln!("{} files, {} us", inputs.len(), elapsed.as_micros());
    Ok(())
}
