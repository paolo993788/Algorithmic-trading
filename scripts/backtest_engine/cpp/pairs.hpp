// Pairs-trading backtest on a z-score signal with a dynamic hedge ratio.
//
// Signal timing: z[t] and hedge[t] must be computable at the close of day t.
// Positions decided at the close of t are executed at the close of t + lag
// (lag = 0: same close). A long spread position holds +1 unit of y and
// -hedge units of x, with the hedge ratio frozen at entry. Rules:
//   flat  -> short spread if z > entry, long spread if z < -entry;
//   long  -> exit when z >= -exit, stop-loss when z <= -stop;
//   short -> exit when z <= exit,  stop-loss when z >= stop;
// after a stop-loss the strategy stays flat until |z| falls back below entry.
// Daily profit and loss in price units per unit of spread:
//   pnl[t] = u_y[t-1] (y[t] - y[t-1]) + u_x[t-1] (x[t] - x[t-1])
//            - cost_per_unit (|u_y[t] - u_y[t-1]| + |u_x[t] - u_x[t-1]|),
// where u are the positions held after the close of each day.
#pragma once

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

#include "kalman.hpp"
#include "parallel.hpp"

namespace bt {

struct PairsResult {
    std::vector<double> pnl;
    std::vector<double> units_y;  // held after the close
    std::vector<double> units_x;
    int n_trades = 0;             // number of entries
    int n_stops = 0;
};

// The trading rules above: `decide` is called at every close with a valid signal and updates the position.
class PairsRules {
public:
    double units_y = 0.0, units_x = 0.0;
    int n_trades = 0, n_stops = 0;

    PairsRules(double entry, double exit, double stop)
        : entry_(entry), exit_(exit), stop_(stop > 0.0 ? stop : std::numeric_limits<double>::infinity()) {
        if (!(entry > 0.0) || !(exit < entry)) throw std::invalid_argument("need entry > 0 and exit < entry");
        if (stop_ <= entry) throw std::invalid_argument("stop must exceed entry (or be <= 0 to disable it)");
    }

    void decide(double z, double hedge) {
        if (blocked_ && std::abs(z) < entry_) blocked_ = false;
        if (units_y == 0.0) {
            if (blocked_ || !(std::abs(z) > entry_)) return;
            units_y = z > 0.0 ? -1.0 : 1.0;
            units_x = -units_y * hedge;
            ++n_trades;
            return;
        }
        const double against = -units_y * z;  // z-score in the direction of a loss
        const bool stopped = against >= stop_;
        if (!stopped && against > exit_) return;
        units_y = units_x = 0.0;
        blocked_ = stopped;
        n_stops += stopped ? 1 : 0;
    }

private:
    double entry_, exit_, stop_;
    bool blocked_ = false;  // after a stop-loss, until |z| is back below the entry level
};

namespace detail {

inline void check_pairs_args(std::size_t n, std::size_t nx, double cost_per_unit, int lag) {
    if (nx != n) throw std::invalid_argument("inputs must have equal length");
    if (lag < 0 || !(cost_per_unit >= 0.0)) throw std::invalid_argument("need lag >= 0 and cost >= 0");
}

// One pass over the days: the position held after the close of t is the one decided at t - lag. Writes the P&L and
// calls held(t, rules) after each close.
template <class Fn>
void run_pairs(const std::vector<double>& y, const std::vector<double>& x, const std::vector<double>& z,
               const std::vector<double>& hedge, double cost_per_unit, int lag, std::size_t start, PairsRules& rules,
               double* pnl, Fn&& held) {
    const std::size_t n = y.size(), delay = static_cast<std::size_t>(lag);
    const auto decide = [&](std::size_t s) {
        if (s >= start && std::isfinite(z[s]) && std::isfinite(hedge[s])) rules.decide(z[s], hedge[s]);
    };
    for (std::size_t t = 0; t < n; ++t) {
        const double uy = rules.units_y, ux = rules.units_x;  // held since the previous close
        if (t >= delay) decide(t - delay);
        pnl[t] = 0.0;
        if (t > 0) {
            const double carry = uy * (y[t] - y[t - 1]) + ux * (x[t] - x[t - 1]);
            pnl[t] = carry - cost_per_unit * (std::abs(rules.units_y - uy) + std::abs(rules.units_x - ux));
        }
        held(t, rules);
    }
    for (std::size_t s = n - std::min(n, delay); s < n; ++s) decide(s);  // decided, not executed before the last day
}

}  // namespace detail

inline PairsResult pairs_backtest(const std::vector<double>& y, const std::vector<double>& x, const std::vector<double>& z,
                                  const std::vector<double>& hedge, double entry, double exit, double stop,
                                  double cost_per_unit, int lag, std::size_t start) {
    const std::size_t n = y.size();
    detail::check_pairs_args(n, x.size(), cost_per_unit, lag);
    if (z.size() != n || hedge.size() != n) throw std::invalid_argument("inputs must have equal length");
    PairsRules rules(entry, exit, stop);
    PairsResult res;
    res.pnl.resize(n);
    res.units_y.resize(n);
    res.units_x.resize(n);
    detail::run_pairs(y, x, z, hedge, cost_per_unit, lag, start, rules, res.pnl.data(),
                      [&](std::size_t t, const PairsRules& r) {
                          res.units_y[t] = r.units_y;
                          res.units_x[t] = r.units_x;
                      });
    res.n_trades = rules.n_trades;
    res.n_stops = rules.n_stops;
    return res;
}

// Standardised Kalman forecast error z_t = e_t / sqrt(S_t) and filtered hedge ratio.
inline void kalman_signal(const KalmanResult& k, std::vector<double>& z, std::vector<double>& hedge) {
    const std::size_t n = k.error.size();
    z.assign(n, std::numeric_limits<double>::quiet_NaN());
    hedge = k.beta_filt;
    for (std::size_t t = 0; t < n; ++t)
        if (std::isfinite(k.error[t])) z[t] = k.error[t] / std::sqrt(k.error_var[t]);
}

struct PairsGrid {
    std::size_t n_obs = 0, n_configs = 0;
    std::vector<double> pnl;     // (config, time), row-major: one contiguous series per configuration
    std::vector<double> config;  // (config, [delta, entry, exit]), row-major
    std::vector<int> n_trades;
};

// Every combination of delta x entry x exit (skipping exit >= entry), with the Kalman filter run once per delta.
// Configurations are evaluated in parallel.
inline PairsGrid pairs_grid(const std::vector<double>& y, const std::vector<double>& x, const std::vector<double>& deltas,
                            double obs_var, const std::vector<double>& entries, const std::vector<double>& exits,
                            double stop, double cost_per_unit, int lag, std::size_t start, int n_threads = 0) {
    const std::size_t n = y.size();
    detail::check_pairs_args(n, x.size(), cost_per_unit, lag);
    std::vector<std::vector<double>> zs(deltas.size()), hedges(deltas.size());
    parallel_for(deltas.size(), n_threads, [&](std::size_t d) {
        const KalmanResult k = kalman_regression(y, x, deltas[d], obs_var);
        kalman_signal(k, zs[d], hedges[d]);
    });
    PairsGrid grid;
    grid.n_obs = n;
    for (double delta : deltas)
        for (double entry : entries)
            for (double exit : exits)
                if (exit < entry) grid.config.insert(grid.config.end(), {delta, entry, exit});
    grid.n_configs = grid.config.size() / 3;
    grid.pnl.resize(grid.n_configs * n);
    grid.n_trades.resize(grid.n_configs);
    const std::size_t per_delta = deltas.empty() ? 0 : grid.n_configs / deltas.size();
    parallel_for(grid.n_configs, n_threads, [&](std::size_t j) {
        PairsRules rules(grid.config[3 * j + 1], grid.config[3 * j + 2], stop);
        detail::run_pairs(y, x, zs[j / per_delta], hedges[j / per_delta], cost_per_unit, lag, start, rules,
                          grid.pnl.data() + j * n, [](std::size_t, const PairsRules&) {});
        grid.n_trades[j] = rules.n_trades;
    });
    return grid;
}

}  // namespace bt
