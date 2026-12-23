# -*- coding: utf-8 -*-
"""
HMZ NEO Open Reproducibility Benchmark (Companion to Working Paper v2.0)
Author: Moustafa Zanaty (Cairo, Egypt)

Implements the open mathematical core on a synthetic fat-tailed, regime-switching
emerging equity market with realistic explicit round-trip execution friction (0.550%):
  1. Synthetic Fat-Tailed Emerging Market Generator (regime switches + breadth collapse)
  2. Causal Wald SPRT Regime Detector (Lambda_0.963 = +/-3.2591)
  3. 1-Day Lagged Global Volatility Circuit Breaker & POT-GPD EVT Expected Shortfall (ES99)
  4. HMZ Gen-4 Surgical Allocator (Orthogonal Z-Scores + Rank-Buffer 6/14 + -12% Isolated Stop)
  5. Purged Walk-Forward Neural Network Baseline (8 -> 12(tanh) -> 1 MLP, 20-session embargo)
  6. Bailey & Lopez de Prado (2014) Deflated Sharpe Ratio (DSR)

Zero external dependencies beyond NumPy. Strictly causal (t-1 signals -> t execution).
"""

import math
from typing import Dict, Tuple
import numpy as np


# ==============================================================================
# Statistical Utilities (Pure NumPy / Math)
# ==============================================================================

def norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def norm_ppf(p: float) -> float:
    """Acklam's rational approximation to the inverse standard normal CDF."""
    p = min(max(float(p), 1e-12), 1.0 - 1e-12)
    a = [-3.969683028665376e01, 2.209460984245205e02, -2.759285104469687e02,
          1.383577518672690e02, -3.066479806614716e01, 2.506628277459239e00]
    b = [-5.447609879822406e01, 1.615858368580409e02, -1.556989798598866e02,
          6.680131188771972e01, -1.328068155288572e01]
    c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e00,
         -2.549732539343734e00, 4.374664141464968e00, 2.938163982698783e00]
    d = [ 7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e00,
          3.754408661907416e00]
    plow, phigh = 0.02425, 1.0 - 0.02425
    if p < plow:
        q = math.sqrt(-2.0 * math.log(p))
        return (((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / \
               ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1.0)
    if p > phigh:
        q = math.sqrt(-2.0 * math.log(1.0 - p))
        return -(((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / \
                ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1.0)
    q = p - 0.5
    r = q * q
    return (((((a[0]*r+a[1])*r+a[2])*r+a[3])*r+a[4])*r+a[5])*q / \
           (((((b[0]*r+b[1])*r+b[2])*r+b[3])*r+b[4])*r+1.0)


def deflated_sharpe_ratio(daily_returns: np.ndarray, n_trials: int = 30) -> float:
    """Bailey & Lopez de Prado (2014) Deflated Sharpe Ratio (DSR)."""
    r = np.asarray(daily_returns, dtype=float)
    r = r[np.isfinite(r)]
    T = len(r)
    if T < 30:
        return 0.0
    mu = float(np.mean(r))
    sd = float(np.std(r, ddof=1))
    if sd <= 1e-12:
        return 0.0
    sr_daily = mu / sd
    z = (r - mu) / sd
    gamma3 = float(np.mean(z ** 3))
    gamma4 = float(np.mean(z ** 4))

    # Expected maximum Sharpe across N independent trials (daily scale)
    euler = 0.5772156649015329
    sr_var = (1.0 - gamma3 * sr_daily + ((gamma4 - 1.0) / 4.0) * (sr_daily ** 2)) / max(T - 1, 1)
    sr_std = math.sqrt(max(sr_var, 1e-12))
    sr0 = sr_std * ((1.0 - euler) * norm_ppf(1.0 - 1.0 / n_trials) +
                    euler * norm_ppf(1.0 - 1.0 / (n_trials * math.e)))
    denom = math.sqrt(max(1.0 - gamma3 * sr_daily + ((gamma4 - 1.0) / 4.0) * (sr_daily ** 2), 1e-9))
    z_stat = (sr_daily - sr0) * math.sqrt(T - 1) / denom
    return float(norm_cdf(z_stat))


def compute_metrics(daily_returns: np.ndarray, n_trials: int = 30) -> Dict[str, float]:
    r = np.asarray(daily_returns, dtype=float)
    eq = np.cumprod(1.0 + r)
    years = len(r) / 250.0
    cagr = (eq[-1] ** (1.0 / max(years, 1e-6)) - 1.0) if eq[-1] > 0 else -1.0
    peak = np.maximum.accumulate(eq)
    dd = (eq / peak) - 1.0
    max_dd = float(np.min(dd))
    sd = float(np.std(r, ddof=1))
    sharpe = (float(np.mean(r)) / sd) * math.sqrt(250.0) if sd > 1e-12 else 0.0
    calmar = cagr / abs(max_dd) if abs(max_dd) > 1e-9 else 0.0
    gains = float(np.sum(r[r > 0]))
    losses = float(abs(np.sum(r[r < 0])))
    pf = gains / losses if losses > 1e-12 else 0.0
    dsr = deflated_sharpe_ratio(r, n_trials=n_trials)
    return {
        "cagr_pct": round(cagr * 100.0, 2),
        "max_dd_pct": round(max_dd * 100.0, 2),
        "sharpe": round(sharpe, 2),
        "calmar": round(calmar, 2),
        "profit_factor": round(pf, 2),
        "dsr_pct": round(dsr * 100.0, 1),
    }


# ==============================================================================
# 1. Synthetic Heavy-Tail Regime-Switching Emerging Market Generator
# ==============================================================================

def generate_synthetic_em_market(
    n_sessions: int = 3000,
    n_assets: int = 40,
    seed: int = 42,
) -> Dict[str, np.ndarray]:
    """
    Generates a realistic low-SNR, heavy-tailed emerging equity universe calibrated to
    emerging-market stylized facts (~+10-16% long-run CAGR, -45% to -84% episodic crashes):
      - 3 Markov macro regimes: 0=Calm Bull (~64%), 1=Choppy (~20%), 2=Fat-Tail Crisis (~16%)
      - Cross-asset correlation spikes and abrupt breadth collapses during crises
      - Persistent noisy cross-sectional quality/momentum premia (low SNR)
      - 1-day leading global volatility indicator (VIX / GSPC proxy)
    """
    rng = np.random.default_rng(seed)

    P = np.array([
        [0.992, 0.006, 0.002],  # Calm Bull (~125-session mean run)
        [0.020, 0.968, 0.012],  # Sideways / Choppy
        [0.010, 0.020, 0.970],  # Fat-Tail Crisis (~33-session mean run)
    ])
    regimes = np.zeros(n_sessions, dtype=int)
    for t in range(1, n_sessions):
        regimes[t] = rng.choice(3, p=P[regimes[t - 1]])

    base_vol = rng.uniform(0.011, 0.027, size=n_assets)
    beta_bull = rng.uniform(0.70, 1.30, size=n_assets)
    latent_alpha = rng.normal(0.0, 0.00055, size=n_assets)

    returns = np.zeros((n_sessions, n_assets), dtype=float)
    vix = np.full(n_sessions, 15.0, dtype=float)
    gspc = np.full(n_sessions, 100.0, dtype=float)

    for t in range(1, n_sessions):
        reg = regimes[t]
        if t % 90 == 0:
            latent_alpha = 0.78 * latent_alpha + rng.normal(0.0, 0.00035, size=n_assets)

        reg_next = regimes[min(t + 1, n_sessions - 1)]
        if reg_next == 2 or reg == 2:
            vix[t] = max(12.0, 0.85 * vix[t - 1] + 0.15 * 34.0 + rng.normal(0.0, 2.0))
            gspc_ret = rng.normal(-0.0020, 0.013)
        elif reg == 1:
            vix[t] = max(11.0, 0.90 * vix[t - 1] + 0.10 * 20.5 + rng.normal(0.0, 1.1))
            gspc_ret = rng.normal(0.0001, 0.0085)
        else:
            vix[t] = max(10.0, 0.92 * vix[t - 1] + 0.08 * 14.2 + rng.normal(0.0, 0.7))
            gspc_ret = rng.normal(0.0006, 0.0065)
        gspc[t] = gspc[t - 1] * (1.0 + gspc_ret)

        if reg == 0:
            mkt_shock = 0.00145 + 0.0082 * (rng.standard_t(df=7) / math.sqrt(7 / 5))
            idio = rng.normal(0.0, base_vol)
            alpha_scale = 1.0
            betas = beta_bull
        elif reg == 1:
            mkt_shock = 0.00005 + 0.0105 * (rng.standard_t(df=5) / math.sqrt(5 / 3))
            idio = rng.normal(0.0, base_vol * 1.10)
            alpha_scale = 0.40
            betas = beta_bull
        else:
            mkt_shock = -0.0038 + 0.0195 * (rng.standard_t(df=4.0) / math.sqrt(4.0 / 2.0))
            idio = rng.normal(0.0, base_vol * 1.25)
            alpha_scale = -0.10
            betas = 0.35 + 0.75 * beta_bull

        low_vol_edge = 0.00030 * ((np.mean(base_vol) - base_vol) / np.std(base_vol))
        r_t = betas * mkt_shock + alpha_scale * (latent_alpha + low_vol_edge) + idio
        returns[t] = np.clip(r_t, -0.18, 0.18)

    prices = 10.0 * np.cumprod(1.0 + returns, axis=0)
    return {
        "prices": prices,
        "returns": returns,
        "regimes": regimes,
        "vix": vix,
        "gspc": gspc,
    }


# ==============================================================================
# 2. Causal Indicators, Wald SPRT, and POT-GPD EVT Expected Shortfall (ES99)
# ==============================================================================

def compute_ema(arr: np.ndarray, span: int) -> np.ndarray:
    alpha = 2.0 / (span + 1.0)
    out = np.empty_like(arr, dtype=float)
    out[0] = arr[0]
    for t in range(1, len(arr)):
        out[t] = alpha * arr[t] + (1.0 - alpha) * out[t - 1]
    return out


def pot_es99_pwm(losses: np.ndarray, q_thresh: float = 0.90) -> float:
    """
    Peaks-Over-Threshold Generalized Pareto Distribution (GPD) Expected Shortfall
    at 99% confidence estimated via Probability-Weighted Moments (Hosking & Wallis, 1987).
    """
    x = np.asarray(losses, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) < 50:
        return 0.035
    u = float(np.quantile(x, q_thresh))
    exc = np.sort(x[x > u] - u)
    k = len(exc)
    if k < 8:
        return float(np.mean(np.sort(x)[-max(3, len(x) // 100):]))

    # PWM estimators alpha_0 and alpha_1
    j = np.arange(k, dtype=float)
    weights = 1.0 - (j + 0.35) / k
    a0 = float(np.mean(exc))
    a1 = float(np.mean(exc * weights))
    denom = a0 - 2.0 * a1
    if abs(denom) < 1e-9 or a0 <= 1e-9:
        return float(u + a0)

    xi = float(np.clip(2.0 - (a0 / denom), -0.35, 0.45))
    beta = max(1e-6, float((2.0 * a0 * a1) / denom))
    q_rate = k / float(len(x))
    ratio = max(q_rate / 0.01, 1.01)

    if abs(xi) < 1e-4:
        var99 = u + beta * math.log(ratio)
        es99 = var99 + beta
    else:
        var99 = u + (beta / xi) * (ratio ** xi - 1.0)
        es99 = (var99 + beta - xi * u) / (1.0 - xi)
    return float(np.clip(es99, 0.005, 0.25))


def run_causal_macro_shield(
    prices: np.ndarray,
    returns: np.ndarray,
    vix: np.ndarray,
    gspc: np.ndarray,
    confidence: float = 0.963,
) -> Dict[str, np.ndarray]:
    """
    Computes strictly causal (t) Macro Shield state:
      - Wald SPRT CUSUM with boundary +/- ln(alpha / (1 - alpha))
      - Global panic circuit breaker (VIX / GSPC)
      - Continuous EVT-ES99 exposure scaler psi_t
    """
    T = len(prices)
    mkt_ret = np.mean(returns, axis=1)
    mkt_px = np.cumprod(1.0 + mkt_ret)
    mkt_ema50 = compute_ema(mkt_px, 50)
    asset_ema50 = compute_ema(prices, 50)

    trend_gap = (mkt_px / np.maximum(mkt_ema50, 1e-9) - 1.0) * 100.0
    breadth = np.mean(prices > asset_ema50, axis=1) * 100.0

    # Global panic circuit breaker indicators
    gspc_ema50 = compute_ema(gspc, 50)
    vix_sma20 = np.array([np.mean(vix[max(0, t - 19):t + 1]) for t in range(T)])
    global_panic = (vix > 28.0) | ((vix > 1.25 * vix_sma20) & (gspc < gspc_ema50))

    # Fixed domain-prior Gaussian models for Bull (H1) vs Bear (H0) over (r_m, gap, breadth)
    mu1 = np.array([0.0010,  3.5, 62.0])
    sd1 = np.array([0.0110,  4.5, 18.0])
    mu0 = np.array([-0.0025, -4.5, 28.0])
    sd0 = np.array([0.0200,  6.0, 18.0])

    lam = math.log(confidence / (1.0 - confidence))  # 3.2591 for 0.963
    wald_state = np.ones(T, dtype=int)
    cusum = 0.0
    state = 1

    psi = np.ones(T, dtype=float)
    es99_series = np.full(T, 0.03, dtype=float)

    for t in range(T):
        x = np.array([mkt_ret[t], trend_gap[t], breadth[t]])
        lp1 = -0.5 * np.sum(((x - mu1) / sd1) ** 2 + 2.0 * np.log(sd1))
        lp0 = -0.5 * np.sum(((x - mu0) / sd0) ** 2 + 2.0 * np.log(sd0))
        llr = float(np.clip(0.35 * (lp1 - lp0), -1.5, 1.5))

        if state == 1:
            cusum = min(0.0, cusum + llr)
            if cusum <= -lam:
                state = 0
                cusum = 0.0
        else:
            cusum = max(0.0, cusum + llr)
            if cusum >= lam:
                state = 1
                cusum = 0.0
        wald_state[t] = state

        if t >= 250 and (t % 5 == 0):
            es = pot_es99_pwm(-mkt_ret[t - 250:t])
            es99_series[t] = es
            psi[t] = 1.0 if es <= 0.048 else float(np.clip(0.048 / es, 0.50, 1.0))
        elif t > 0:
            es99_series[t] = es99_series[t - 1]
            psi[t] = psi[t - 1]

    gross_exp = np.where(wald_state == 0, 0.0, np.where(global_panic, 0.40 * psi, 1.00 * psi))
    return {
        "wald_state": wald_state,
        "global_panic": global_panic,
        "psi": psi,
        "gross_exp": gross_exp,
        "asset_ema50": asset_ema50,
        "breadth": breadth,
        "trend_gap": trend_gap,
        "mkt_ret": mkt_ret,
    }


# ==============================================================================
# 3. HMZ Gen-4 Surgical Allocator (Rank-Buffer 6/14 + Isolated -12% Stop)
# ==============================================================================

def _zscore_clip(vec: np.ndarray, mask: np.ndarray) -> np.ndarray:
    out = np.zeros_like(vec, dtype=float)
    valid = vec[mask]
    if len(valid) < 3:
        return out
    mu, sd = float(np.mean(valid)), float(np.std(valid))
    if sd < 1e-12:
        return out
    out[mask] = np.clip((vec[mask] - mu) / sd, -3.0, 3.0)
    return out


def run_gen4_surgical(
    data: Dict[str, np.ndarray],
    shield: Dict[str, np.ndarray],
    fee_rt: float = 0.0055,
    start_idx: int = 250,
) -> Tuple[np.ndarray, int]:
    """Runs HMZ Gen-4 Surgical strictly causally (decisions at t-1 -> return at t)."""
    prices, returns = data["prices"], data["returns"]
    T, N = prices.shape
    ema50 = shield["asset_ema50"]
    gross_exp = shield["gross_exp"]
    panic = shield["global_panic"]
    one_way_fee = 0.5 * fee_rt

    weights = np.zeros(N, dtype=float)
    peak_px = np.zeros(N, dtype=float)
    port_ret = np.zeros(T - start_idx, dtype=float)
    rebalances = 0

    for t in range(start_idx, T):
        # 1) Realize day-t return on weights established at close t-1
        gross_r = float(np.dot(weights, returns[t]))

        # 2) Update trailing highs and apply isolated single-asset -12% trailing stop
        new_weights = weights.copy()
        for i in range(N):
            if new_weights[i] > 0:
                peak_px[i] = max(peak_px[i], prices[t, i])
                if prices[t, i] <= 0.88 * peak_px[i]:
                    new_weights[i] = 0.0
                    peak_px[i] = 0.0

        # 3) Check macro shield (causal t) or 15-session rebalance cycle
        target_exp = float(gross_exp[t])
        if target_exp <= 1e-9:
            new_weights[:] = 0.0
            peak_px[:] = 0.0
        elif (t - start_idx) % 15 == 0 or (np.sum(new_weights) < 1e-6 and target_exp > 0):
            rebalances += 1
            elig = prices[t] > ema50[t]
            if np.sum(elig) >= 4:
                win60 = returns[t - 60:t + 1]
                vol60 = np.std(win60, axis=0, ddof=1)
                mom60 = np.mean(win60, axis=0) / np.maximum(vol60, 1e-4)
                inv_vol = 1.0 / np.maximum(vol60, 0.012)
                diff120 = np.abs(np.diff(prices[t - 120:t + 1], axis=0))
                tr120 = (prices[t] - prices[t - 120]) / (np.sum(diff120, axis=0) + 1e-9)

                z_mom = _zscore_clip(mom60, elig)
                z_low = _zscore_clip(inv_vol, elig)
                z_tr = _zscore_clip(tr120, elig)
                score = (0.25 * z_mom + 0.55 * z_low + 0.20 * z_tr) if panic[t] else \
                        (0.55 * z_mom + 0.25 * z_low + 0.20 * z_tr)
                score = np.where(elig, score, -1e9)
                order = np.argsort(-score)

                # Rank-Buffer Hysteresis: Hold existing within Top-14, Buy Top-6
                top14 = set(order[:14].tolist())
                held = [i for i in range(N) if new_weights[i] > 0 and i in top14 and elig[i]]
                chosen = list(held)
                for idx in order:
                    if len(chosen) >= 6:
                        break
                    if idx not in chosen and elig[idx]:
                        chosen.append(int(idx))

                new_weights[:] = 0.0
                if chosen:
                    raw_w = np.array([1.0 / max(vol60[i], 0.012) for i in chosen])
                    raw_w = target_exp * (raw_w / np.sum(raw_w))
                    for idx, w in zip(chosen, raw_w):
                        new_weights[idx] = w
                        if weights[idx] <= 0:
                            peak_px[idx] = prices[t, idx]
            else:
                new_weights[:] = 0.0

        # 4) Apply explicit transaction cost on one-way turnover
        turnover = float(np.sum(np.abs(new_weights - weights)))
        port_ret[t - start_idx] = gross_r - turnover * one_way_fee
        weights = new_weights

    return port_ret, rebalances


# ==============================================================================
# 4. Purged Walk-Forward MLP Baseline (8 -> 12(tanh) -> 1, 20-Session Embargo)
# ==============================================================================

def _build_asset_features(data: Dict[str, np.ndarray], shield: Dict[str, np.ndarray], t: int) -> np.ndarray:
    """8 strictly causal features per asset at session t."""
    prices, returns = data["prices"], data["returns"]
    N = prices.shape[1]
    r5 = np.sum(returns[t - 5:t + 1], axis=0)
    r20 = np.sum(returns[t - 20:t + 1], axis=0)
    r60 = np.sum(returns[t - 60:t + 1], axis=0)
    v20 = np.std(returns[t - 20:t + 1], axis=0)
    v60 = np.std(returns[t - 60:t + 1], axis=0)
    ema_gap = (prices[t] / np.maximum(shield["asset_ema50"][t], 1e-9)) - 1.0
    br = np.full(N, (shield["breadth"][t] - 50.0) / 50.0)
    mg = np.full(N, shield["trend_gap"][t] / 10.0)
    X = np.column_stack([r5, r20, r60, v20, v60, ema_gap, br, mg])
    return np.clip(X, -5.0, 5.0)


def _train_mlp_numpy(X: np.ndarray, y: np.ndarray, seed: int = 7, l2: float = 0.03) -> Tuple[np.ndarray, ...]:
    rng = np.random.default_rng(seed)
    n, d = X.shape
    h = 12
    W1 = rng.normal(0.0, 0.25, size=(d, h))
    b1 = np.zeros(h)
    W2 = rng.normal(0.0, 0.25, size=(h, 1))
    b2 = np.zeros(1)
    y_col = y.reshape(-1, 1)
    lr = 0.03

    for _ in range(120):
        Z1 = X @ W1 + b1
        A1 = np.tanh(Z1)
        pred = A1 @ W2 + b2
        err = (pred - y_col) / n
        dW2 = A1.T @ err + l2 * W2
        db2 = np.sum(err, axis=0)
        dA1 = err @ W2.T
        dZ1 = dA1 * (1.0 - A1 ** 2)
        dW1 = X.T @ dZ1 + l2 * W1
        db1 = np.sum(dZ1, axis=0)
        W1 -= lr * dW1
        b1 -= lr * db1
        W2 -= lr * dW2
        b2 -= lr * db2
    return W1, b1, W2, b2


def run_purged_mlp_baseline(
    data: Dict[str, np.ndarray],
    shield: Dict[str, np.ndarray],
    fee_rt: float = 0.0055,
    start_idx: int = 500,
    embargo: int = 20,
) -> np.ndarray:
    """
    Standalone Purged Walk-Forward MLP retrained annually on expanding past data
    with a mandatory 20-session purge/embargo gap to prevent label leakage.
    """
    prices, returns = data["prices"], data["returns"]
    T, N = prices.shape
    one_way_fee = 0.5 * fee_rt
    weights = np.zeros(N, dtype=float)
    port_ret = np.zeros(T - start_idx, dtype=float)
    model = None

    for t in range(start_idx, T):
        gross_r = float(np.dot(weights, returns[t]))

        # Annual expanding walk-forward retrain with 20-session embargo
        if model is None or (t - start_idx) % 250 == 0:
            train_end = t - embargo - 15
            xs, ys = [], []
            for tau in range(125, train_end, 15):
                X_tau = _build_asset_features(data, shield, tau)
                fwd15 = (prices[tau + 15] / np.maximum(prices[tau], 1e-9)) - 1.0
                y_tau = fwd15 - float(np.mean(fwd15))
                xs.append(X_tau)
                ys.append(y_tau)
            X_tr = np.vstack(xs)
            y_tr = np.concatenate(ys)
            mu = np.mean(X_tr, axis=0)
            sd = np.std(X_tr, axis=0) + 1e-6
            W1, b1, W2, b2 = _train_mlp_numpy((X_tr - mu) / sd, y_tr, seed=100 + t)
            model = (W1, b1, W2, b2, mu, sd)

        new_weights = weights.copy()
        if (t - start_idx) % 15 == 0:
            W1, b1, W2, b2, mu, sd = model
            X_t = (_build_asset_features(data, shield, t) - mu) / sd
            pred = (np.tanh(X_t @ W1 + b1) @ W2 + b2).ravel()
            top6 = np.argsort(-pred)[:6]
            new_weights[:] = 0.0
            # Deploy only on positive predicted excess score
            pos = [i for i in top6 if pred[i] > 0]
            if pos:
                new_weights[pos] = 1.0 / len(pos)

        turnover = float(np.sum(np.abs(new_weights - weights)))
        port_ret[t - start_idx] = gross_r - turnover * one_way_fee
        weights = new_weights

    return port_ret