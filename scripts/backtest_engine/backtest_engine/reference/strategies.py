"""Kalman filter, pairs trading, momentum and combinatorial cross-validation in plain Python."""

from __future__ import annotations

import itertools
import math

import numpy as np


def kalman_regression(y, x, delta, obs_var, init_var=1e4) -> dict:
    """Regression of y on x with coefficients that are random walks."""
    y, x = np.asarray(y, dtype=float), np.asarray(x, dtype=float)
    q = delta / (1.0 - delta)
    theta = np.zeros(2)
    P = init_var * np.eye(2)
    names = ("alpha_pred", "beta_pred", "alpha_filt", "beta_filt", "error", "error_var")
    out = {name: np.full(y.size, np.nan) for name in names}
    loglik = 0.0
    for t in range(y.size):
        P = P + q * np.eye(2)
        out["alpha_pred"][t], out["beta_pred"][t] = theta
        if np.isfinite(y[t]) and np.isfinite(x[t]):
            h = np.array([1.0, x[t]])
            S = h @ P @ h + obs_var
            e = y[t] - h @ theta
            K = P @ h / S
            theta = theta + K * e
            P = P - np.outer(K, h @ P)
            out["error"][t], out["error_var"][t] = e, S
            loglik -= 0.5 * (math.log(2 * math.pi) + math.log(S) + e * e / S)
        out["alpha_filt"][t], out["beta_filt"][t] = theta
    out["loglik"] = loglik
    return out


def pairs_backtest(y, x, z, hedge, entry, exit, stop, cost_per_unit, lag, start) -> dict:
    """Profit and units of a spread traded on the signal z."""
    n = len(y)
    stop_level = stop if stop > 0 else math.inf
    want_y, want_x = np.zeros(n), np.zeros(n)
    side, blocked, units_x = 0, False, 0.0  # +1: long y, short x
    for t in range(n):
        if t >= start and np.isfinite(z[t]) and np.isfinite(hedge[t]):
            if blocked and abs(z[t]) < entry:
                blocked = False
            if side == 0:
                if not blocked and abs(z[t]) > entry:
                    side = -1 if z[t] > 0 else 1
                    units_x = -side * hedge[t]
            elif side * z[t] <= -stop_level:
                side, units_x, blocked = 0, 0.0, True
            elif side * z[t] >= -exit:
                side, units_x = 0, 0.0
        want_y[t], want_x[t] = side, units_x
    held_y, held_x = _lagged(want_y, lag), _lagged(want_x, lag)
    traded = np.abs(np.diff(held_y)) + np.abs(np.diff(held_x))
    pnl = np.zeros(n)
    pnl[1:] = held_y[:-1] * np.diff(y) + held_x[:-1] * np.diff(x) - cost_per_unit * traded
    return {"pnl": pnl, "units_y": held_y, "units_x": held_x}


def _lagged(want, lag: int) -> np.ndarray:
    """Positions held when the ones wanted are traded `lag` days later."""
    held = np.zeros_like(want)
    held[lag:] = want[: len(want) - lag]
    return held


def momentum_backtest(
    prices,
    lookbacks,
    com,
    target_vol,
    max_leverage,
    cost,
    lag,
    periods_per_year,
    portfolio_target_vol=0.0,
    portfolio_com=60.0,
    max_scale=3.0,
) -> dict:
    """Average momentum signal of several horizons, or of one, with volatility targeting."""
    P = np.asarray(prices, dtype=float)
    n, m = P.shape
    decay = com / (com + 1.0)
    longest = max(lookbacks)
    warmup = max(longest, math.ceil(2.0 * com))
    want, returns = np.zeros((n, m)), np.zeros((n, m))
    var, count = np.zeros(m), np.zeros(m, dtype=int)
    for t in range(1, n):
        signals = np.zeros(m)
        active = 0
        for i in range(m):
            before, now = P[t - 1, i], P[t, i]
            if not (_is_price(before) and _is_price(now)):
                continue
            r = returns[t, i] = now / before - 1.0
            var[i] = r * r if count[i] == 0 else decay * var[i] + (1 - decay) * r * r
            count[i] += 1
            if count[i] < warmup or t < longest or var[i] <= 0:
                continue
            past = [P[t - lookback, i] for lookback in lookbacks]
            if not all(_is_price(p) for p in past):
                continue
            leverage = min(target_vol / math.sqrt(var[i] * periods_per_year), max_leverage)
            signals[i] = np.mean([np.sign(now / p - 1.0) for p in past]) * leverage
            active += 1
        if active:
            want[t] = signals / active
    if portfolio_target_vol > 0:
        want *= _portfolio_scale(
            _lagged(want, lag),
            returns,
            portfolio_target_vol,
            portfolio_com,
            max_scale,
            periods_per_year,
        )[:, None]
    held = _lagged(want, lag)
    turnover, total = np.zeros(n), np.zeros(n)
    turnover[1:] = np.abs(np.diff(held, axis=0)).sum(axis=1)
    total[1:] = (held[:-1] * returns[1:]).sum(axis=1) - cost * turnover[1:]
    return {"returns": total, "turnover": turnover, "weights": held}


def _is_price(value: float) -> bool:
    return np.isfinite(value) and value > 0


def _portfolio_scale(held, returns, target_vol, com, max_scale, periods_per_year) -> np.ndarray:
    """Scale of the portfolio on each day, from the volatility of its past returns."""
    decay, warmup = com / (com + 1.0), math.ceil(2.0 * com)
    scale = np.ones(len(held))
    var, count = 0.0, 0
    for t in range(1, len(held)):
        if count or np.abs(held[t - 1]).sum() > 0:  # from the first day with a position
            r = float(held[t - 1] @ returns[t])
            var = r * r if count == 0 else decay * var + (1 - decay) * r * r
            count += 1
        if count >= warmup and var > 0:
            scale[t] = min(target_vol / math.sqrt(var * periods_per_year), max_scale)
    return scale


def cscv(returns, blocks: int) -> dict:
    """Combinatorially symmetric cross-validation: rank out of sample of the best in sample."""
    R = np.asarray(returns, dtype=float)
    n, k = R.shape
    parts = np.split(R[n % blocks :], blocks)
    logits = []
    for chosen in itertools.combinations(range(blocks), blocks // 2):
        inside = _sharpe(np.vstack([parts[s] for s in chosen]))
        outside = _sharpe(np.vstack([parts[s] for s in range(blocks) if s not in chosen]))
        best = outside[np.argmax(inside)]
        rank = np.sum(outside < best) + 0.5 * (np.sum(outside == best) - 1) + 1
        logits.append(math.log(rank / (k + 1 - rank)))
    return {"pbo": float(np.mean(np.array(logits) <= 0)), "logit": np.array(logits)}


def _sharpe(rows) -> np.ndarray:
    """Sharpe ratio per period of each column, 0 if it is constant."""
    sd = rows.std(axis=0, ddof=1)
    return np.divide(rows.mean(axis=0), sd, out=np.zeros(len(sd)), where=sd > 0)
