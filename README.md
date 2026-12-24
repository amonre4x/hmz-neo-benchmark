# HMZ NEO - Open Reproducibility Benchmark (v2.0)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25566133.svg)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25566133.svg)(https://doi.org/10.5281/zenodo.25566133)
[![SSRN](https://img.shields.io/badge/SSRN-7858626-blue)](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7858626)

- **Archival Zenodo DOI (v2.0):** https://doi.org/10.5281/zenodo.25566133
- **SSRN Preprint (Abstract ID 7858626):** https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7858626

Companion open-source benchmark for the working paper:
> **HMZ NEO: Structured Inductive Biases, Sequential Safety Shields, and Intraday Human-in-the-Loop Learning in Non-Stationary Emerging Equity Markets**

> *Moustafa Zanaty - Working Paper v2.0 (December 2026)* — **DOI:** [10.5281/zenodo.25566133](https://doi.org/10.5281/zenodo.25566133)

## Verified Multi-Seed Results (5 Independent 10-Year Worlds, 12,500 OOS Sessions)

Executed strictly causally (`t-1` signals -> `t` execution) across 40 assets under realistic **0.550%** explicit round-trip execution friction and a **0.750%** stress test (`runtime: ~10s`, pure NumPy):

| Model Architecture | Mean CAGR | Mean MaxDD | Mean Sharpe (+/-Std) | Mean Calmar | Mean DSR(30) |
|---|---:|---:|---:|---:|---:|
| Synthetic EM Benchmark (0.00% fee) | +10.71% | -61.83% | +0.67 (+/-0.62) | 0.22 | 63.6% |
| Purged Walk-Forward MLP (0.55% fee) | -1.34% | -71.97% | +0.06 (+/-0.32) | -0.01 | 7.1% |
| **HMZ Gen-4 Surgical (0.55% fee)** | **+26.01%** | **-18.18%** | **+1.74 (+/-0.60)** | **1.51** | **87.7%** |
| **HMZ Gen-4 Stress Test (0.75% fee)** | **+25.14%** | **-18.62%** | **+1.68 (+/-0.59)** | **1.43** | **86.6%** |

*Key Robustness Highlight (`Seed 42` Severe Crisis World):* When the synthetic emerging market suffered an `-84.4%` crash (Sharpe `-0.54`) and the purged MLP fell `-90.3%` (Sharpe `-0.56`), the causal **Wald SPRT** shield activated on `50.0%` of sessions, preserving a **`+6.4%` CAGR** and capping maximum drawdown at **`-21.2%`** (Sharpe `+0.57`).

## Core Modules Included
1. **Synthetic Heavy-Tail Emerging Market Generator (`generate_synthetic_em_market`)**: 3-state Markov macro regimes (Calm Bull, Choppy, Fat-Tail Crisis with Student-t shocks and breadth collapses) plus noisy cross-sectional factor premia.
2. **Causal Wald SPRT Macro Shield (`run_causal_macro_shield`)**: Two-sided Page-Wald CUSUM switching strictly at `Lambda_0.963 = +/-3.2591`, paired with a 1-day lagged global volatility circuit breaker (`VIX`/`GSPC`) and rolling **POT-GPD Expected Shortfall (ES99)** exposure scaling via Probability-Weighted Moments.
3. **HMZ Gen-4 Surgical Allocator (`run_gen4_surgical`)**: Orthogonal cross-sectional Z-scores, 15-session **Rank-Buffer Hysteresis** (Buy Top-6 / Hold Top-14), inverse-volatility weighting, and isolated single-asset `-12%` trailing stops.
4. **Controlled Deep-Learning Ablation (`run_purged_mlp_baseline`)**: Expanding walk-forward `8 -> 12(tanh) -> 1` neural network with L2 regularization (`lambda=0.03`) and a strict **20-session purge/embargo gap**.
5. **Deflated Sharpe Ratio (`deflated_sharpe_ratio`)**: Bailey & Lopez de Prado (2014) correction for skewness, kurtosis, and `N=30` effective trials.
6. **Prospective Cryptographic Live Audit (`live_audit/`)**: Append-only `SHA-256` commitment ledger verifying macro shield states and leader digests independently.

## Quickstart (< 10 Seconds)

```bash
pip install -r requirements.txt
python run_benchmark.py
```

## Citation

```bibtex
@misc{zanaty2026hmzneo,
  title     = {HMZ NEO: Structured Inductive Biases, Sequential Safety Shields, and Intraday Human-in-the-Loop Learning in Non-Stationary Emerging Equity Markets},
  author    = {Zanaty, Moustafa},
  year      = {2026},
  month     = {dec},
  publisher = {Zenodo},
  version   = {2.0},
  doi       = {10.5281/zenodo.25566133},
  url       = {https://doi.org/10.5281/zenodo.25566133},
  note      = {SSRN Preprint Abstract ID: 7858626}
}
```
