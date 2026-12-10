# Changelog

## 0.2.0 - 2026-12

- The `env/` package was excluded from version control by a `.gitignore` rule, so a fresh clone
  could not run. It is now tracked, and the channel, mobility and environment models were rewritten
  against 3GPP TR 38.901 (UMa) and the EARTH energy model, with every constant in `config.py`.
- Reward redesigned (per-slice throughput and latency terms plus a small energy term) and the
  action space defined as PRB preferences per (slice, cell) plus transmit power per cell.
- Four baseline controllers (static equal split, proportional fair, max-SINR, demand-aware) share
  one interface with the PPO agent.
- `evaluate.py` produces `results/comparison.json` and `.png` from held-out seeds. Performance
  claims in the previous README that this benchmark does not reproduce were removed; the README
  table is now the benchmark output.
- Added a pytest suite, ruff configuration, GitHub Actions CI, Dependabot and an MIT licence.
- The dashboard accepts any controller and reads the saved benchmark.

## 0.1.0

- First version: PPO training script and Streamlit dashboard.
