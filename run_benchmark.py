# -*- coding: utf-8 -*-
"""
Runs the HMZ NEO v2.0 Open Multi-Seed Synthetic Heavy-Tail Benchmark & Ablation.
Evaluates 5 independent 10-year non-stationary emerging-market paths (12,500 OOS sessions)
under realistic 0.550% round-trip costs and a 0.750% stress test.
"""

import json
import os
import time
import numpy as np
from hmz_neo_benchmark import (
    compute_metrics,
    generate_synthetic_em_market,
    run_causal_macro_shield,
    run_gen4_surgical,
    run_purged_mlp_baseline,
)

SEEDS = [42, 101, 202, 303, 404]


def main():
    t0 = time.perf_counter()
    print("=" * 94)
    print("  HMZ NEO v2.0 - Open Multi-Seed Synthetic Heavy-Tail Emerging Market Benchmark")
    print("  Protocol: 5 Seeds x 2,500 OOS Sessions (12,500 total) | 40 Assets | Causal t-1 | 0.550% Fee")
    print("=" * 94)

    models = [
        "Synthetic EM Benchmark (0.00% fee)",
        "Purged Walk-Forward MLP (0.55% fee)",
        "HMZ Gen-4 Surgical (0.55% fee)",
        "HMZ Gen-4 Stress Test (0.75% fee)",
    ]
    agg = {m: {"cagr": [], "dd": [], "sh": [], "cal": [], "pf": [], "dsr": []} for m in models}
    per_seed = []

    print("\n--- Per-Seed Out-of-Sample Results (10-Year Non-Stationary Worlds) ---")
    for seed in SEEDS:
        data = generate_synthetic_em_market(n_sessions=3000, n_assets=40, seed=seed)
        shield = run_causal_macro_shield(
            data["prices"], data["returns"], data["vix"], data["gspc"], confidence=0.963
        )
        start_eval = 500
        bm = compute_metrics(shield["mkt_ret"][start_eval:], n_trials=30)
        g4_055_ret, reb = run_gen4_surgical(data, shield, fee_rt=0.0055, start_idx=start_eval)
        g4_075_ret, _   = run_gen4_surgical(data, shield, fee_rt=0.0075, start_idx=start_eval)
        mlp_ret         = run_purged_mlp_baseline(data, shield, fee_rt=0.0055, start_idx=start_eval, embargo=20)

        m_map = {
            models[0]: bm,
            models[1]: compute_metrics(mlp_ret, n_trials=30),
            models[2]: compute_metrics(g4_055_ret, n_trials=30),
            models[3]: compute_metrics(g4_075_ret, n_trials=30),
        }
        crisis_pct = float(np.mean(data["regimes"][start_eval:] == 2) * 100.0)
        cash_pct = float(np.mean(shield["wald_state"][start_eval:] == 0) * 100.0)

        print(
            f"  Seed {seed:3d} (Crisis {crisis_pct:4.1f}% | Shield {cash_pct:4.1f}%): "
            f"Bench Sh={m_map[models[0]]['sharpe']:+.2f} DD={m_map[models[0]]['max_dd_pct']:+6.1f}% | "
            f"MLP Sh={m_map[models[1]]['sharpe']:+.2f} DD={m_map[models[1]]['max_dd_pct']:+6.1f}% | "
            f"Gen4 Sh={m_map[models[2]]['sharpe']:+.2f} DD={m_map[models[2]]['max_dd_pct']:+6.1f}% "
            f"CAGR={m_map[models[2]]['cagr_pct']:+5.1f}%"
        )

        for name, res in m_map.items():
            agg[name]["cagr"].append(res["cagr_pct"])
            agg[name]["dd"].append(res["max_dd_pct"])
            agg[name]["sh"].append(res["sharpe"])
            agg[name]["cal"].append(res["calmar"])
            agg[name]["pf"].append(res["profit_factor"])
            agg[name]["dsr"].append(res["dsr_pct"])

        per_seed.append({"seed": seed, "crisis_pct": round(crisis_pct, 2), "rebalances": reb, "metrics": m_map})

    print("\n--- Aggregate Multi-Seed Summary (Mean +/- Std across 5 Independent 10-Year Worlds) ---")
    hdr = f"{'Model Architecture':<36} | {'Mean CAGR':>10} | {'Mean MaxDD':>10} | {'Mean Sharpe (+/-Std)':>20} | {'Mean Calmar':>11} | {'Mean DSR':>8}"
    print(hdr)
    print("-" * len(hdr))
    summary = {}
    for name in models:
        a = agg[name]
        s_row = {
            "mean_cagr_pct": round(float(np.mean(a["cagr"])), 2),
            "mean_max_dd_pct": round(float(np.mean(a["dd"])), 2),
            "mean_sharpe": round(float(np.mean(a["sh"])), 2),
            "std_sharpe": round(float(np.std(a["sh"])), 2),
            "mean_calmar": round(float(np.mean(a["cal"])), 2),
            "mean_dsr_pct": round(float(np.mean(a["dsr"])), 1),
        }
        summary[name] = s_row
        print(
            f"{name:<36} | {s_row['mean_cagr_pct']:+9.2f}% | {s_row['mean_max_dd_pct']:+9.2f}% | "
            f"{s_row['mean_sharpe']:+8.2f} (+/-{s_row['std_sharpe']:4.2f})   | "
            f"{s_row['mean_calmar']:11.2f} | {s_row['mean_dsr_pct']:7.1f}%"
        )

    elapsed = time.perf_counter() - t0
    print("-" * len(hdr))
    print(f"Total Runtime (5 seeds x 2,500 OOS sessions): {elapsed:.2f}s")

    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results_summary.json")
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(
            {
                "benchmark": "HMZ_NEO_v2.0_MultiSeed_Synthetic_EM",
                "seeds": SEEDS,
                "sessions_per_seed": 2500,
                "total_oos_sessions": 2500 * len(SEEDS),
                "summary": summary,
                "per_seed": per_seed,
            },
            fh,
            indent=2,
        )
    print(f"Saved multi-seed report to: {out_path}")


if __name__ == "__main__":
    main()