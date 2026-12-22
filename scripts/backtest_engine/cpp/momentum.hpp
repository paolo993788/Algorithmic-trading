// Time-series momentum with volatility targeting (Moskowitz, Ooi and Pedersen, 2012) on a panel of prices.
//
// For asset i at the close of day t:
//   r[t, i]      = P[t, i] / P[t-1, i] - 1 (0 when either price is missing or not positive, so that non-positive
//                  prices are treated as missing),
//   var[t, i]    = lambda var[t-1, i] + (1 - lambda) r[t, i]^2, lambda = com / (com + 1)
//                  (exponentially weighted, centre of mass `com` days, updated on days with a return),
//   signal[t, i] = average over the look-backs L of sign(P[t, i] / P[t-L, i] - 1),
//   w[t, i]      = signal * min(target_vol / sqrt(var * periods_per_year), max_leverage) / N_t,
// where N_t is the number of assets with a valid signal: a return at t, prices at t - L and at least
// max(L, 2 com) returns of history. Positions decided at the close of t are held from the close of t + lag; the
// portfolio return is
//   R[t] = sum_i h[t-1, i] r[t, i] - cost * sum_i |h[t, i] - h[t-1, i]|,
// with cost a proportional cost per unit of turnover.
//
// Every function below runs the same three steps: returns (once per panel), leverage (once per centre of mass), weights
// and P&L (once per configuration).
#pragma once

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

#include "parallel.hpp"

namespace bt {

struct MomentumResult {
    std::vector<double> returns;   // portfolio return per day
    std::vector<double> turnover;  // sum_i |h[t] - h[t-1]|
    std::vector<double> gross;     // sum_i |h[t]|
    std::vector<double> weights;   // held weights (time, asset), if requested
};

namespace detail {

inline void check_momentum_args(const std::vector<double>& prices, std::size_t n_obs, std::size_t n_assets,
                                const std::vector<int>& lookbacks, const std::vector<double>& coms, double target_vol,
                                double max_leverage, double cost, int lag) {
    if (prices.size() != n_obs * n_assets) throw std::invalid_argument("prices must have n_obs * n_assets values");
    if (!(target_vol > 0.0) || !(max_leverage > 0.0) || !(cost >= 0.0) || lag < 0)
        throw std::invalid_argument("invalid momentum parameters");
    if (lookbacks.empty() || *std::min_element(lookbacks.begin(), lookbacks.end()) < 1)
        throw std::invalid_argument("look-backs must be positive");
    for (double com : coms)
        if (!(com > 0.0)) throw std::invalid_argument("the centre of mass must be positive");
}

// Prices and returns, (time, asset) row-major.
struct ReturnPanel {
    std::size_t n_obs, n_assets;
    std::vector<double> price;                    // 0 when missing
    std::vector<double> r;                        // 0 without a return
    std::vector<std::vector<std::size_t>> days;   // per asset: the days with a return, in order

    ReturnPanel(const std::vector<double>& prices, std::size_t obs, std::size_t assets)
        : n_obs(obs), n_assets(assets), price(prices), r(prices.size(), 0.0), days(assets) {
        for (double& p : price)
            if (!(std::isfinite(p) && p > 0.0)) p = 0.0;
        for (std::size_t t = 1; t < n_obs; ++t)
            for (std::size_t i = 0; i < n_assets; ++i) {
                const double p0 = price[(t - 1) * n_assets + i], p1 = price[t * n_assets + i];
                if (!(p0 > 0.0 && p1 > 0.0)) continue;
                r[t * n_assets + i] = p1 / p0 - 1.0;
                days[i].push_back(t);
            }
    }
};

// Leverage that gives each asset the target volatility, capped at max_leverage, (time, asset) row-major; 0 on days
// without a return and before 2 com returns are available.
inline std::vector<double> target_leverage(const ReturnPanel& panel, double com, double target_vol, double max_leverage,
                                           double periods_per_year) {
    const double lambda = com / (com + 1.0);
    const std::size_t warmup = static_cast<std::size_t>(std::ceil(2.0 * com));
    std::vector<double> leverage(panel.r.size(), 0.0);
    for (std::size_t i = 0; i < panel.n_assets; ++i) {
        double var = 0.0;
        for (std::size_t k = 0; k < panel.days[i].size(); ++k) {
            const std::size_t cell = panel.days[i][k] * panel.n_assets + i;
            const double r = panel.r[cell];
            var = k == 0 ? r * r : lambda * var + (1.0 - lambda) * r * r;
            if (k + 1 >= warmup && var > 0.0)
                leverage[cell] = std::min(target_vol / std::sqrt(var * periods_per_year), max_leverage);
        }
    }
    return leverage;
}

// Weights decided at the close of a day: average over the look-backs of the sign of the trend, times the leverage,
// divided by the number of assets with a valid signal.
class TrendRule {
public:
    TrendRule(const ReturnPanel& panel, const std::vector<int>& lookbacks, const std::vector<double>& leverage)
        : panel_(panel), lookbacks_(lookbacks.begin(), lookbacks.end()), leverage_(leverage), start_(panel.n_assets, panel.n_obs) {
        const std::size_t longest = *std::max_element(lookbacks_.begin(), lookbacks_.end());
        for (std::size_t i = 0; i < panel.n_assets; ++i)
            if (panel.days[i].size() >= longest) start_[i] = panel.days[i][longest - 1];
    }

    void operator()(std::size_t t, double* w) const {
        const std::size_t n = panel_.n_assets;
        const double* now = panel_.price.data() + t * n;
        const double* leverage = leverage_.data() + t * n;
        std::size_t active = 0;
        for (std::size_t i = 0; i < n; ++i) {
            w[i] = 0.0;
            if (t < start_[i] || !(leverage[i] > 0.0)) continue;
            double signs = 0.0;
            bool complete = true;
            for (std::size_t L : lookbacks_) {
                const double past = *(now + i - L * n);
                complete = complete && past > 0.0;
                signs += (now[i] > past ? 1.0 : 0.0) - (now[i] < past ? 1.0 : 0.0);
            }
            if (!complete) continue;
            w[i] = signs * leverage[i];
            ++active;
        }
        if (active == 0) return;
        const double share = 1.0 / static_cast<double>(active * lookbacks_.size());
        for (std::size_t i = 0; i < n; ++i) w[i] *= share;
    }

private:
    const ReturnPanel& panel_;
    std::vector<std::size_t> lookbacks_;
    const std::vector<double>& leverage_;
    std::vector<std::size_t> start_;  // per asset: first day with as many returns as the longest look-back
};

// Runs a rule over the days begin, ..., end - 1 (begin >= 1), where rule(t, w) writes the weights decided at the close of
// t and the weights held after the close of t are those decided at t - lag. Calls record(t, return before costs,
// turnover, gross exposure, held weights) for each day.
template <class Rule, class Fn>
void hold(const ReturnPanel& panel, const Rule& rule, int lag, std::size_t begin, std::size_t end, Fn&& record) {
    const std::size_t n = panel.n_assets, delay = static_cast<std::size_t>(lag);
    std::vector<double> before(n, 0.0), now(n, 0.0);
    if (begin > delay) rule(begin - 1 - delay, before.data());
    for (std::size_t t = std::max(begin, delay); t < end; ++t) {
        rule(t - delay, now.data());
        const double* r = panel.r.data() + t * n;
        double gain = 0.0, turnover = 0.0, gross = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            gain += before[i] * r[i];
            turnover += std::abs(now[i] - before[i]);
            gross += std::abs(now[i]);
        }
        record(t, gain, turnover, gross, now);
        before.swap(now);
    }
}

template <class Rule>
MomentumResult backtest(const ReturnPanel& panel, const Rule& rule, int lag, double cost, bool keep_weights) {
    MomentumResult res;
    res.returns.assign(panel.n_obs, 0.0);
    res.turnover.assign(panel.n_obs, 0.0);
    res.gross.assign(panel.n_obs, 0.0);
    if (keep_weights) res.weights.assign(panel.r.size(), 0.0);
    hold(panel, rule, lag, 1, panel.n_obs,
         [&](std::size_t t, double gain, double turnover, double gross, const std::vector<double>& held) {
             res.returns[t] = gain - cost * turnover;
             res.turnover[t] = turnover;
             res.gross[t] = gross;
             if (keep_weights)
                 std::copy(held.begin(), held.end(), res.weights.begin() + static_cast<std::ptrdiff_t>(t * panel.n_assets));
         });
    return res;
}

}  // namespace detail

inline MomentumResult tsmom_backtest(const std::vector<double>& prices, std::size_t n_obs, std::size_t n_assets,
                                     int lookback, double com, double target_vol, double max_leverage, double cost,
                                     int lag, double periods_per_year, bool keep_weights = false) {
    detail::check_momentum_args(prices, n_obs, n_assets, {lookback}, {com}, target_vol, max_leverage, cost, lag);
    const detail::ReturnPanel panel(prices, n_obs, n_assets);
    const auto leverage = detail::target_leverage(panel, com, target_vol, max_leverage, periods_per_year);
    return detail::backtest(panel, detail::TrendRule(panel, {lookback}, leverage), lag, cost, keep_weights);
}

struct MomentumGrid {
    std::size_t n_obs = 0, n_configs = 0;
    std::vector<double> returns;  // (config, time), row-major: one contiguous series per configuration
    std::vector<double> config;   // (config, [lookback, com]), row-major
};

// Daily returns of every (look-back, centre of mass) configuration. The work is split along time: every task runs all
// the configurations over the same few months of data, which stay in the cache. A task can start on any day, because the
// weights are functions of the prices and not of the path of the portfolio.
inline MomentumGrid tsmom_grid(const std::vector<double>& prices, std::size_t n_obs, std::size_t n_assets,
                               const std::vector<int>& lookbacks, const std::vector<double>& coms, double target_vol,
                               double max_leverage, double cost, int lag, double periods_per_year, int n_threads = 0) {
    detail::check_momentum_args(prices, n_obs, n_assets, lookbacks, coms, target_vol, max_leverage, cost, lag);
    MomentumGrid grid;
    grid.n_obs = n_obs;
    grid.n_configs = lookbacks.size() * coms.size();
    grid.returns.resize(grid.n_configs * n_obs);
    for (int L : lookbacks)
        for (double c : coms) grid.config.insert(grid.config.end(), {static_cast<double>(L), c});
    const detail::ReturnPanel panel(prices, n_obs, n_assets);
    std::vector<std::vector<double>> leverage(coms.size());
    parallel_for(coms.size(), n_threads, [&](std::size_t c) {
        leverage[c] = detail::target_leverage(panel, coms[c], target_vol, max_leverage, periods_per_year);
    });
    std::vector<detail::TrendRule> rules;
    for (int L : lookbacks)
        for (std::size_t c = 0; c < coms.size(); ++c) rules.emplace_back(panel, std::vector<int>{L}, leverage[c]);
    const std::size_t span = 256;  // days per task
    parallel_for((n_obs + span - 1) / span, n_threads, [&](std::size_t task) {
        const std::size_t begin = std::max<std::size_t>(task * span, 1), end = std::min(n_obs, (task + 1) * span);
        for (std::size_t j = 0; j < rules.size(); ++j) {
            double* returns = grid.returns.data() + j * n_obs;
            detail::hold(panel, rules[j], lag, begin, end,
                         [&](std::size_t t, double gain, double turnover, double, const std::vector<double>&) {
                             returns[t] = gain - cost * turnover;
                         });
        }
    });
    return grid;
}

// Ensemble of look-back horizons with portfolio-level volatility targeting. With portfolio_target_vol > 0 the weights
// decided at t are multiplied by k_t = min(portfolio_target_vol / sigma_t, max_scale), where sigma_t is the annualised
// EWMA volatility (centre of mass portfolio_com) of the unscaled portfolio returns up to t, counted from the first
// position; k_t = 1 until 2 portfolio_com returns are available.
inline MomentumResult tsmom_ensemble_backtest(const std::vector<double>& prices, std::size_t n_obs, std::size_t n_assets,
                                              const std::vector<int>& lookbacks, double com, double target_vol,
                                              double max_leverage, double cost, int lag, double periods_per_year,
                                              double portfolio_target_vol, double portfolio_com, double max_scale,
                                              bool keep_weights = false) {
    detail::check_momentum_args(prices, n_obs, n_assets, lookbacks, {com}, target_vol, max_leverage, cost, lag);
    const detail::ReturnPanel panel(prices, n_obs, n_assets);
    const auto leverage = detail::target_leverage(panel, com, target_vol, max_leverage, periods_per_year);
    const detail::TrendRule rule(panel, lookbacks, leverage);
    if (!(portfolio_target_vol > 0.0)) return detail::backtest(panel, rule, lag, cost, keep_weights);

    if (!(portfolio_com > 0.0) || !(max_scale > 0.0)) throw std::invalid_argument("invalid portfolio volatility target");
    const MomentumResult unscaled = detail::backtest(panel, rule, lag, 0.0, false);
    const double lambda = portfolio_com / (portfolio_com + 1.0);
    const std::size_t warmup = static_cast<std::size_t>(std::ceil(2.0 * portfolio_com));
    std::vector<double> scale(n_obs, 1.0);
    double var = 0.0;
    std::size_t count = 0;  // portfolio returns since the first position
    for (std::size_t t = 1; t < n_obs; ++t) {
        if (count == 0 && !(unscaled.gross[t - 1] > 0.0)) continue;
        const double r = unscaled.returns[t];
        var = count == 0 ? r * r : lambda * var + (1.0 - lambda) * r * r;
        ++count;
        if (count >= warmup && var > 0.0)
            scale[t] = std::min(portfolio_target_vol / std::sqrt(var * periods_per_year), max_scale);
    }
    const auto scaled = [&](std::size_t t, double* w) {
        rule(t, w);
        for (std::size_t i = 0; i < n_assets; ++i) w[i] *= scale[t];
    };
    return detail::backtest(panel, scaled, lag, cost, keep_weights);
}

}  // namespace bt
