# MAS-Steer

<!-- product-intro-video -->
<a href="https://github.com/awdemos/mas-steer/releases/download/intro-video/awdemos-mas-steer-intro.mp4?v=3"><img src="https://github.com/awdemos/mas-steer/releases/download/intro-video/awdemos-mas-steer-preview.gif?v=3" alt="MAS-Steer intro video preview (click for full video with sound)" width="100%"></a>

<p align="center"><a href="https://github.com/awdemos/mas-steer/releases/download/intro-video/awdemos-mas-steer-intro.mp4?v=3">Watch or download the intro video with sound (MP4)</a> | <a href="https://github.com/awdemos/mas-steer/releases/download/intro-video/awdemos-mas-steer-poster.jpg?v=3">Poster image</a></p>
<!-- /product-intro-video -->


MAS-Steer is a Rust workspace that searches for small edits to the internal activations of a frozen language model, instead of retraining the model. Each candidate edit is scored against the behavior it is supposed to change and against how much it damages unrelated behavior.

This repository implements the system described in the paper at
[neuronengineering.dev/papers/mas-steer/](https://neuronengineering.dev/papers/mas-steer/).

## What it does

The workspace runs a loop with four parts:

1. **Task generation.** A challenger produces prompt families (for example sentiment, factual recall, refusals, tone).
2. **Candidate search.** A genetic algorithm, meaning a search that keeps the best candidates, mutates them, and repeats, explores combinations of layer, intervention site, mode, and strength.
3. **Scoring.** Each candidate is graded on the target behavior and on how much it degrades control prompts, with a damage budget that limits how far the model's output distribution may move (measured with Kullback-Leibler divergence, a measure of distance between two probability distributions).
4. **Checkpoints.** Surviving candidates are written out as JSON artifacts that can be replayed later.

## Background

Mechanistic interpretability is the study of what individual parts of a model compute. In practice it has found that concepts are often represented as directions in the residual stream (the running activation vector passed between transformer layers) and as individual neurons in the MLP (multilayer perceptron, the feed-forward block in each layer). Scaling a direction or a neuron's output changes behavior without any gradient updates. MAS-Steer automates the search over those sites and scales, and uses adversarial selection so the model stays useful while it is being steered.

## Crates

| Crate | Responsibility |
|-------|----------------|
| `steer-core` | `Backend` trait, interventions, hooks, real Candle model loader, mock backend |
| `arena` | Task families, challenger prompt generation, fitness scoring |
| `agent` | Genetic search loop, population variation, parallel evaluation |
| `mas-steer-cli` | Command-line interface (`mas_steer`) |

## Prerequisites

Rust 1.75 or newer, as pinned by `rust-version` in `Cargo.toml`. The audit checks below need `cargo-audit` and `cargo-deny` installed as well.

## Build

```bash
cargo build --workspace --release
```

The default build compiles the real Candle-backed model loader (Qwen2 family). A
fast mock backend is available for tests and offline development by building with
the `mock` feature:

```bash
cargo build --workspace --features mock
```

## Stage or download a model

Use the CLI to pull a Qwen2-compatible checkpoint from Hugging Face Hub:

```bash
cargo run --bin mas_steer -- pull Qwen/Qwen2.5-0.5B --output-dir ./models
```

Or point the tool at any local directory containing `config.json`,
`model.safetensors`, and `tokenizer.json`.

## Run a search

```bash
cargo run --bin mas_steer -- search \
  --model ./models/Qwen--Qwen2.5-0.5B \
  --generations 10 --population 20 \
  --checkpoint-dir checkpoints \
  --output champion.json
```

Use a config file to set search hyperparameters and the damage budget:

```bash
cargo run --bin mas_steer -- search \
  --model ./models/Qwen--Qwen2.5-0.5B \
  --config examples/config.toml
```

## Resume a search

```bash
cargo run --bin mas_steer -- resume \
  --model ./models/Qwen--Qwen2.5-0.5B \
  --checkpoint checkpoints/checkpoint-0008.json \
  --generations 10 --output champion.json
```

## Evaluate a saved champion

```bash
cargo run --bin mas_steer -- eval \
  --model ./models/Qwen--Qwen2.5-0.5B \
  --champion champion.json --prompts prompts.txt
```

## Mock-only smoke test

For CI or machines without a model checkpoint, use the mock backend:

```bash
cargo run --bin mas_steer --features mock -- search \
  --model mock --generations 3 --population 6
```

## Verification gates

```bash
cargo fmt --all -- --check
cargo clippy --workspace --all-targets --all-features
cargo test --workspace --all-features
cargo audit
cargo deny check
```

`cargo deny` reads its rules from `deny.toml`. `AGENTS.md` is a guidance file for contributors and coding agents working in this repository.

## Safety and security

See `SAFETY.md` for the safety discussion and `SECURITY.md` for how to report a vulnerability. The `reports/` directory holds adversarial review write-ups, including `reports/adversarial-mas-steer-2026-11-01.md`. Security issues can also be reported to hello@neuronengineering.dev.

## License

MIT. See `LICENSE`.
