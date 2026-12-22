// pybind11 bindings exposing the backtesting engines as backtest_engine._core.
// Long computations release the GIL and run in parallel.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

#include "bars.hpp"
#include "kalman.hpp"
#include "momentum.hpp"
#include "overfitting.hpp"
#include "pairs.hpp"

namespace py = pybind11;
using DoubleArray = py::array_t<double, py::array::c_style | py::array::forcecast>;
using Int64Array = py::array_t<std::int64_t, py::array::c_style | py::array::forcecast>;

namespace {

std::vector<double> to_vector(const DoubleArray& a) {
    const auto buf = a.request();
    const double* ptr = static_cast<const double*>(buf.ptr);
    return std::vector<double>(ptr, ptr + buf.size);
}

// Hands the memory of a vector over to a NumPy array.
template <class T>
py::array_t<T> hand_over(std::vector<T>&& v, std::vector<py::ssize_t> shape, std::vector<py::ssize_t> strides) {
    auto owned = std::make_unique<std::vector<T>>(std::move(v));
    const T* data = owned->data();
    py::capsule release(owned.get(), [](void* p) { delete static_cast<std::vector<T>*>(p); });
    owned.release();
    return py::array_t<T>(std::move(shape), std::move(strides), data, release);
}

template <class T>
py::array_t<T> to_array(std::vector<T> v) {
    const py::ssize_t item = sizeof(T), n = static_cast<py::ssize_t>(v.size());
    return hand_over(std::move(v), {n}, {item});
}

py::array_t<double> to_matrix(std::vector<double> v, std::size_t rows, std::size_t cols) {
    const py::ssize_t item = sizeof(double), n = static_cast<py::ssize_t>(rows), k = static_cast<py::ssize_t>(cols);
    return hand_over(std::move(v), {n, k}, {item * k, item});
}

// (time x series) array of series stored one after the other: column-major, the native layout of a DataFrame.
py::array_t<double> to_columns(std::vector<double> v, std::size_t rows, std::size_t cols) {
    const py::ssize_t item = sizeof(double), n = static_cast<py::ssize_t>(rows), k = static_cast<py::ssize_t>(cols);
    return hand_over(std::move(v), {n, k}, {item, item * n});
}

std::pair<std::size_t, std::size_t> matrix_shape(const DoubleArray& a) {
    if (a.ndim() != 2) throw py::value_error("expected a 2-D array (time x series)");
    return {static_cast<std::size_t>(a.shape(0)), static_cast<std::size_t>(a.shape(1))};
}

// View of a contiguous array: valid while the array lives.
template <class T, int Flags>
bt::Column<T> to_column(const py::array_t<T, Flags>& a) {
    return {a.data(), static_cast<std::size_t>(a.size())};
}

// Order plan given as a dictionary of arrays, which are read in place and kept alive with the plan.
class PlanArrays {
public:
    bt::BarOrders orders;

    explicit PlanArrays(const py::dict& plan) {
        orders.long_type = column<int>(plan["long_type"]);
        orders.short_type = column<int>(plan["short_type"]);
        orders.long_price = column<double>(plan["long_price"]);
        orders.short_price = column<double>(plan["short_price"]);
        orders.long_qty = column<int>(plan["long_qty"]);
        orders.short_qty = column<int>(plan["short_qty"]);
        orders.long_stop = column<double>(plan["long_stop"]);
        orders.long_target = column<double>(plan["long_target"]);
        orders.short_stop = column<double>(plan["short_stop"]);
        orders.short_target = column<double>(plan["short_target"]);
        orders.long_stop_offset = column<double>(plan["long_stop_offset"]);
        orders.short_stop_offset = column<double>(plan["short_stop_offset"]);
        orders.long_exit = column<unsigned char>(plan["long_exit"]);
        orders.short_exit = column<unsigned char>(plan["short_exit"]);
    }

private:
    std::vector<py::array> arrays_;

    template <class T>
    bt::Column<T> column(const py::object& values) {
        const auto a = values.cast<py::array_t<T, py::array::c_style | py::array::forcecast>>();
        arrays_.push_back(a);
        return to_column(a);
    }
};

bt::BarInstrument instrument_from_dict(const py::dict& inst) {
    bt::BarInstrument i;
    i.point_value = inst["point_value"].cast<double>();
    i.tick_size = inst["tick_size"].cast<double>();
    i.commission = inst["commission"].cast<double>();
    i.slippage_ticks = inst["slippage_ticks"].cast<double>();
    i.limit_on_touch = inst["limit_on_touch"].cast<bool>();
    i.exit_on_session_close = inst["exit_on_session_close"].cast<bool>();
    return i;
}

py::dict trades_to_dict(const std::vector<bt::BarTrade>& trades) {
    const py::ssize_t n = static_cast<py::ssize_t>(trades.size());
    py::array_t<std::int64_t> entry_bar(n), exit_bar(n), side(n), qty(n), reason(n);
    py::array_t<double> entry_price(n), exit_price(n), pnl(n), commission(n), mae(n), mfe(n);
    auto eb = entry_bar.mutable_unchecked<1>(), xb = exit_bar.mutable_unchecked<1>(), sd = side.mutable_unchecked<1>(),
         q = qty.mutable_unchecked<1>(), rs = reason.mutable_unchecked<1>();
    auto ep = entry_price.mutable_unchecked<1>(), xp = exit_price.mutable_unchecked<1>(), pl = pnl.mutable_unchecked<1>(),
         cm = commission.mutable_unchecked<1>(), ma = mae.mutable_unchecked<1>(), mf = mfe.mutable_unchecked<1>();
    for (py::ssize_t i = 0; i < n; ++i) {
        const bt::BarTrade& t = trades[static_cast<std::size_t>(i)];
        eb(i) = static_cast<std::int64_t>(t.entry_bar);
        xb(i) = static_cast<std::int64_t>(t.exit_bar);
        sd(i) = t.side;
        q(i) = t.qty;
        rs(i) = t.exit_reason;
        ep(i) = t.entry_price;
        xp(i) = t.exit_price;
        pl(i) = t.pnl;
        cm(i) = t.commission;
        ma(i) = t.mae;
        mf(i) = t.mfe;
    }
    py::dict d;
    d["entry_bar"] = entry_bar;
    d["exit_bar"] = exit_bar;
    d["side"] = side;
    d["qty"] = qty;
    d["entry_price"] = entry_price;
    d["exit_price"] = exit_price;
    d["pnl"] = pnl;
    d["commission"] = commission;
    d["mae"] = mae;
    d["mfe"] = mfe;
    d["exit_reason"] = reason;
    return d;
}

py::dict bar_result_to_dict(bt::BarResult&& r) {
    py::dict d;
    d["pnl"] = to_array(std::move(r.pnl));
    d["position"] = to_array(std::move(r.position));
    d["trades"] = trades_to_dict(r.trades);
    d["n_fills"] = r.n_fills;
    return d;
}

}  // namespace

PYBIND11_MODULE(_core, m) {
    m.doc() = "C++ backtesting engines for backtest_engine (Kalman filter, pairs trading, momentum, CSCV, bootstrap).";

    m.def(
        "kalman_regression",
        [](const DoubleArray& y, const DoubleArray& x, double delta, double obs_var, double init_var, std::size_t burn_in) {
            const auto yv = to_vector(y), xv = to_vector(x);
            bt::KalmanResult k;
            {
                py::gil_scoped_release release;
                k = bt::kalman_regression(yv, xv, delta, obs_var, init_var, burn_in);
            }
            py::dict d;
            d["alpha_pred"] = to_array(std::move(k.alpha_pred));
            d["beta_pred"] = to_array(std::move(k.beta_pred));
            d["alpha_filt"] = to_array(std::move(k.alpha_filt));
            d["beta_filt"] = to_array(std::move(k.beta_filt));
            d["error"] = to_array(std::move(k.error));
            d["error_var"] = to_array(std::move(k.error_var));
            d["loglik"] = k.loglik;
            return d;
        },
        py::arg("y"), py::arg("x"), py::arg("delta"), py::arg("obs_var"), py::arg("init_var") = 1e4,
        py::arg("burn_in") = 0, "Kalman filter for y_t = alpha_t + beta_t x_t + e_t with random-walk coefficients.");

    m.def(
        "kalman_likelihood",
        [](const DoubleArray& y, const DoubleArray& x, double log_q, double log_obs_var, double init_var, std::size_t burn_in) {
            const auto yv = to_vector(y), xv = to_vector(x);
            bt::KalmanLikelihood k;
            {
                py::gil_scoped_release release;
                k = bt::kalman_likelihood(yv, xv, log_q, log_obs_var, init_var, burn_in);
            }
            return py::make_tuple(k.loglik, to_array<double>({k.gradient[0], k.gradient[1]}),
                                  to_matrix({k.information[0], k.information[1], k.information[1], k.information[2]}, 2, 2));
        },
        py::arg("y"), py::arg("x"), py::arg("log_q"), py::arg("log_obs_var"), py::arg("init_var") = 1e4,
        py::arg("burn_in") = 0,
        "Log-likelihood of kalman_regression, its gradient and the expected information in (logit delta, ln obs_var).");

    m.def(
        "pairs_backtest",
        [](const DoubleArray& y, const DoubleArray& x, const DoubleArray& z, const DoubleArray& hedge, double entry,
           double exit, double stop, double cost_per_unit, int lag, std::size_t start) {
            const auto yv = to_vector(y), xv = to_vector(x), zv = to_vector(z), hv = to_vector(hedge);
            bt::PairsResult r = bt::pairs_backtest(yv, xv, zv, hv, entry, exit, stop, cost_per_unit, lag, start);
            py::dict d;
            d["pnl"] = to_array(std::move(r.pnl));
            d["units_y"] = to_array(std::move(r.units_y));
            d["units_x"] = to_array(std::move(r.units_x));
            d["n_trades"] = r.n_trades;
            d["n_stops"] = r.n_stops;
            return d;
        },
        py::arg("y"), py::arg("x"), py::arg("z"), py::arg("hedge"), py::arg("entry"), py::arg("exit"), py::arg("stop"),
        py::arg("cost_per_unit"), py::arg("lag") = 1, py::arg("start") = 0,
        "Pairs-trading backtest on a z-score with the hedge ratio frozen at entry.");

    m.def(
        "pairs_grid",
        [](const DoubleArray& y, const DoubleArray& x, const DoubleArray& deltas, double obs_var, const DoubleArray& entries,
           const DoubleArray& exits, double stop, double cost_per_unit, int lag, std::size_t start, int n_threads) {
            const auto yv = to_vector(y), xv = to_vector(x), dv = to_vector(deltas), ev = to_vector(entries), xv2 = to_vector(exits);
            bt::PairsGrid g;
            {
                py::gil_scoped_release release;
                g = bt::pairs_grid(yv, xv, dv, obs_var, ev, xv2, stop, cost_per_unit, lag, start, n_threads);
            }
            py::dict d;
            d["pnl"] = to_columns(std::move(g.pnl), g.n_obs, g.n_configs);
            d["config"] = to_matrix(std::move(g.config), g.n_configs, 3);
            d["n_trades"] = g.n_trades;
            return d;
        },
        py::arg("y"), py::arg("x"), py::arg("deltas"), py::arg("obs_var"), py::arg("entries"), py::arg("exits"),
        py::arg("stop"), py::arg("cost_per_unit"), py::arg("lag") = 1, py::arg("start") = 0, py::arg("n_threads") = 0,
        "Daily P&L of every (delta, entry, exit) configuration, computed in parallel.");

    m.def(
        "tsmom_backtest",
        [](const DoubleArray& prices, int lookback, double com, double target_vol, double max_leverage, double cost, int lag,
           double periods_per_year, bool keep_weights) {
            const auto [n_obs, n_assets] = matrix_shape(prices);
            const auto p = to_vector(prices);
            bt::MomentumResult r;
            {
                py::gil_scoped_release release;
                r = bt::tsmom_backtest(p, n_obs, n_assets, lookback, com, target_vol, max_leverage, cost, lag,
                                       periods_per_year, keep_weights);
            }
            py::dict d;
            d["returns"] = to_array(std::move(r.returns));
            d["turnover"] = to_array(std::move(r.turnover));
            d["gross"] = to_array(std::move(r.gross));
            if (keep_weights) d["weights"] = to_matrix(std::move(r.weights), n_obs, n_assets);
            return d;
        },
        py::arg("prices"), py::arg("lookback"), py::arg("com") = 60.0, py::arg("target_vol") = 0.4,
        py::arg("max_leverage") = 10.0, py::arg("cost") = 0.0, py::arg("lag") = 1, py::arg("periods_per_year") = 252.0,
        py::arg("keep_weights") = false, "Time-series momentum with volatility targeting.");

    m.def(
        "tsmom_ensemble_backtest",
        [](const DoubleArray& prices, const std::vector<int>& lookbacks, double com, double target_vol, double max_leverage,
           double cost, int lag, double periods_per_year, double portfolio_target_vol, double portfolio_com, double max_scale,
           bool keep_weights) {
            const auto [n_obs, n_assets] = matrix_shape(prices);
            const auto p = to_vector(prices);
            bt::MomentumResult r;
            {
                py::gil_scoped_release release;
                r = bt::tsmom_ensemble_backtest(p, n_obs, n_assets, lookbacks, com, target_vol, max_leverage, cost, lag,
                                                periods_per_year, portfolio_target_vol, portfolio_com, max_scale, keep_weights);
            }
            py::dict d;
            d["returns"] = to_array(std::move(r.returns));
            d["turnover"] = to_array(std::move(r.turnover));
            d["gross"] = to_array(std::move(r.gross));
            if (keep_weights) d["weights"] = to_matrix(std::move(r.weights), n_obs, n_assets);
            return d;
        },
        py::arg("prices"), py::arg("lookbacks"), py::arg("com") = 60.0, py::arg("target_vol") = 0.4,
        py::arg("max_leverage") = 5.0, py::arg("cost") = 0.0, py::arg("lag") = 1, py::arg("periods_per_year") = 252.0,
        py::arg("portfolio_target_vol") = 0.0, py::arg("portfolio_com") = 60.0, py::arg("max_scale") = 3.0,
        py::arg("keep_weights") = false,
        "Momentum averaged over several look-backs, with optional portfolio-level volatility targeting.");

    m.def(
        "tsmom_grid",
        [](const DoubleArray& prices, const std::vector<int>& lookbacks, const DoubleArray& coms, double target_vol,
           double max_leverage, double cost, int lag, double periods_per_year, int n_threads) {
            const auto [n_obs, n_assets] = matrix_shape(prices);
            const auto p = to_vector(prices);
            const auto c = to_vector(coms);
            bt::MomentumGrid g;
            {
                py::gil_scoped_release release;
                g = bt::tsmom_grid(p, n_obs, n_assets, lookbacks, c, target_vol, max_leverage, cost, lag, periods_per_year,
                                   n_threads);
            }
            py::dict d;
            d["returns"] = to_columns(std::move(g.returns), g.n_obs, g.n_configs);
            d["config"] = to_matrix(std::move(g.config), g.n_configs, 2);
            return d;
        },
        py::arg("prices"), py::arg("lookbacks"), py::arg("coms"), py::arg("target_vol") = 0.4, py::arg("max_leverage") = 10.0,
        py::arg("cost") = 0.0, py::arg("lag") = 1, py::arg("periods_per_year") = 252.0, py::arg("n_threads") = 0,
        "Daily returns of every (lookback, com) momentum configuration, computed in parallel.");

    m.def(
        "bar_backtest",
        [](const DoubleArray& open, const DoubleArray& high, const DoubleArray& low, const DoubleArray& close,
           const Int64Array& session, const py::dict& plan, const py::dict& instrument) {
            const PlanArrays arrays(plan);
            const bt::BarInstrument inst = instrument_from_dict(instrument);
            const auto o = to_column(open), h = to_column(high), l = to_column(low), c = to_column(close);
            const auto s = to_column(session);
            bt::BarResult r;
            {
                py::gil_scoped_release release;
                r = bt::bar_backtest(o, h, l, c, s, arrays.orders, inst);
            }
            return bar_result_to_dict(std::move(r));
        },
        py::arg("open"), py::arg("high"), py::arg("low"), py::arg("close"), py::arg("session"), py::arg("plan"),
        py::arg("instrument"),
        "Bar-by-bar simulation of an order plan with NinjaTrader-style fills; returns P&L, positions and trades.");

    m.def(
        "bar_backtest_many",
        [](const DoubleArray& open, const DoubleArray& high, const DoubleArray& low, const DoubleArray& close,
           const Int64Array& session, const std::vector<py::dict>& plans, const py::dict& instrument, int n_threads) {
            const std::vector<PlanArrays> arrays(plans.begin(), plans.end());
            std::vector<bt::BarOrders> orders;
            for (const PlanArrays& a : arrays) orders.push_back(a.orders);
            const bt::BarInstrument inst = instrument_from_dict(instrument);
            const auto o = to_column(open), h = to_column(high), l = to_column(low), c = to_column(close);
            const auto s = to_column(session);
            bt::BarGrid g;
            {
                py::gil_scoped_release release;
                g = bt::bar_backtest_many(o, h, l, c, s, orders, inst, n_threads);
            }
            py::dict d;
            d["pnl"] = to_columns(std::move(g.pnl), g.n_bars, g.n_plans);
            d["n_trades"] = g.n_trades;
            return d;
        },
        py::arg("open"), py::arg("high"), py::arg("low"), py::arg("close"), py::arg("session"), py::arg("plans"),
        py::arg("instrument"), py::arg("n_threads") = 0,
        "P&L per bar of several order plans on the same bars (time x plan), computed in parallel.");

    m.def(
        "cscv",
        [](const DoubleArray& returns, int S, int n_threads) {
            const auto [n_obs, n_strategies] = matrix_shape(returns);
            const auto r = to_vector(returns);
            bt::CscvResult res;
            {
                py::gil_scoped_release release;
                res = bt::cscv(r, n_obs, n_strategies, S, n_threads);
            }
            py::dict d;
            d["pbo"] = res.pbo;
            d["n_combinations"] = res.n_combinations;
            d["logit"] = to_array(std::move(res.logit));
            d["is_sharpe"] = to_array(std::move(res.is_sharpe));
            d["oos_sharpe"] = to_array(std::move(res.oos_sharpe));
            d["best"] = res.best;
            return d;
        },
        py::arg("returns"), py::arg("S") = 16, py::arg("n_threads") = 0,
        "Combinatorially symmetric cross-validation and probability of backtest overfitting.");

    m.def(
        "stationary_bootstrap_sharpe",
        [](const DoubleArray& returns, double mean_block, int n_boot, std::uint64_t seed, double periods_per_year,
           int n_threads) {
            const auto r = to_vector(returns);
            std::vector<double> out;
            {
                py::gil_scoped_release release;
                out = bt::stationary_bootstrap_sharpe(r, mean_block, n_boot, seed, periods_per_year, n_threads);
            }
            return to_array(std::move(out));
        },
        py::arg("returns"), py::arg("mean_block") = 20.0, py::arg("n_boot") = 10000, py::arg("seed") = 12345,
        py::arg("periods_per_year") = 252.0, py::arg("n_threads") = 0,
        "Annualised Sharpe ratios of stationary-bootstrap resamples.");

    m.def(
        "stationary_bootstrap_means",
        [](const DoubleArray& x, double mean_block, int n_boot, std::uint64_t seed, int n_threads) {
            const auto [n_obs, n_series] = matrix_shape(x);
            const auto v = to_vector(x);
            std::vector<double> out;
            {
                py::gil_scoped_release release;
                out = bt::stationary_bootstrap_means(v, n_obs, n_series, mean_block, n_boot, seed, n_threads);
            }
            return to_matrix(std::move(out), static_cast<std::size_t>(n_boot), n_series);
        },
        py::arg("x"), py::arg("mean_block"), py::arg("n_boot"), py::arg("seed"), py::arg("n_threads") = 0,
        "Means of the columns of x over stationary-bootstrap resamples of its rows (n_boot x n_series).");

    m.def(
        "stationary_bootstrap_indices",
        [](std::size_t n, double mean_block, std::uint64_t seed, std::uint64_t stream, std::size_t length) {
            const auto idx = bt::stationary_bootstrap_indices(n, mean_block, seed, stream, length);
            py::array_t<std::int64_t> out(static_cast<py::ssize_t>(idx.size()));
            auto buf = out.mutable_unchecked<1>();
            for (std::size_t i = 0; i < idx.size(); ++i) buf(static_cast<py::ssize_t>(i)) = static_cast<std::int64_t>(idx[i]);
            return out;
        },
        py::arg("n"), py::arg("mean_block"), py::arg("seed"), py::arg("stream"), py::arg("length"),
        "First `length` indices of the stationary-bootstrap stream (seed, stream).");
}
