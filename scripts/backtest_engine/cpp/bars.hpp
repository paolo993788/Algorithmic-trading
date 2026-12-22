// Bar-by-bar strategy simulation with the execution semantics of a retail trading platform (NinjaTrader 8 with
// Calculate.OnBarClose and the Standard order fill resolution), so that a strategy validated here can be deployed
// on the platform with the same rules and its trade list reconciled bar by bar.
//
// Timing. The strategy looks at bar t after its close and submits orders that work during bar t + 1 only (the
// platform's basic entry overloads expire at the end of the next bar). Protective stops and profit targets are
// attached to the position: they are submitted when the entry fills and can fill in the same bar as the entry.
// A protective stop is given either as a distance from the fill price (NinjaTrader's SetStopLoss in ticks, fixed
// at entry) or as a price decided at the close of each bar (SetStopLoss with a price, which can trail). On the
// entry bar the platform attaches one setting, so the distance applies when given and the price otherwise; from
// the next bar on the tighter of the two applies, as a NinjaScript that re-submits the stop each bar would do.
//
// Fills against a bar with prices O, H, L, C (NinjaTrader's Standard fill resolution):
// * market orders fill at the open;
// * a stop order fills at the open when the bar opens beyond the stop price, otherwise at the stop price when the
//   bar's range reaches it;
// * a limit order (profit targets are limit orders) fills at the open when the bar opens beyond the limit price,
//   otherwise at the limit price when the bar's range trades through it (strictly beyond); with `limit_on_touch`
//   (NinjaTrader's IsFillLimitOnTouch) reaching the price is enough;
// * within the bar, prices are assumed to move along three segments: O -> H -> L -> C when the open is closer to the
//   high than to the low, O -> L -> H -> C otherwise. Orders are filled in the sequence their prices are met along
//   this path, which decides between a stop and a target hit in the same bar.
// * slippage (in ticks, adverse) applies to market and stop fills, not to limit fills;
// * with `exit_on_session_close` an open position is closed at the close of the last bar of each session;
// * at most one entry per direction: an entry order in the direction of the open position is ignored; one in the
//   opposite direction reverses it (the platform closes the position and opens the new one at the same fill).
//
// Accounting (currency): pnl[t] = point_value (pos_t C_t - pos_{t-1} C_{t-1} - sum over fills of q p) - commissions,
// with q the signed contracts bought at price p. The identity holds for any number of fills within the bar.
// A position still open on the last bar is closed at its close and reported with exit reason `kExitEndOfData`.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

#include "parallel.hpp"

namespace bt {

enum BarOrderType : int { kNone = 0, kMarket = 1, kStop = 2, kLimit = 3 };
enum BarExitReason : int {
    kExitStop = 1,
    kExitTarget = 2,
    kExitMarket = 3,
    kExitSessionClose = 4,
    kExitReversal = 5,
    kExitEndOfData = 6
};

struct BarInstrument {
    double point_value = 1.0;     // currency per point and contract
    double tick_size = 0.0;       // price increment (used with slippage_ticks only; levels are not rounded here)
    double commission = 0.0;      // currency per contract and side
    double slippage_ticks = 0.0;  // adverse slippage on market and stop fills
    bool limit_on_touch = false;  // limit orders fill when reached rather than traded through
    bool exit_on_session_close = false;
};

// One value per bar, owned by the caller: a plan on 5-minute bars takes 80 bytes per bar, too much to copy it for
// every configuration of a grid.
template <class T>
class Column {
public:
    Column() = default;
    Column(const T* data, std::size_t size) : data_(data), size_(size) {}
    Column(const std::vector<T>& v) : data_(v.data()), size_(v.size()) {}
    std::size_t size() const { return size_; }
    const T& operator[](std::size_t t) const { return data_[t]; }

private:
    const T* data_ = nullptr;
    std::size_t size_ = 0;
};

// Orders decided at the close of bar t (index t), working during bar t + 1. Stops and targets are absolute prices
// (NaN: none); `long_stop_offset` / `short_stop_offset` give a protective stop as a distance from the fill price,
// fixed at entry (see the timing note above). `long_exit` / `short_exit` close a position of that side at the open.
struct BarOrders {
    Column<int> long_type, short_type;
    Column<double> long_price, short_price;
    Column<int> long_qty, short_qty;
    Column<double> long_stop, long_target, short_stop, short_target;
    Column<double> long_stop_offset, short_stop_offset;
    Column<unsigned char> long_exit, short_exit;
};

// Orders with their own storage, for callers without arrays of their own. A new plan holds no orders and no protective
// levels, with one contract per entry; it converts to the views that the engine reads.
struct BarPlan {
    std::vector<int> long_type, short_type;
    std::vector<double> long_price, short_price;
    std::vector<int> long_qty, short_qty;
    std::vector<double> long_stop, long_target, short_stop, short_target;
    std::vector<double> long_stop_offset, short_stop_offset;
    std::vector<unsigned char> long_exit, short_exit;

    explicit BarPlan(std::size_t n, double none = std::numeric_limits<double>::quiet_NaN())
        : long_type(n, kNone), short_type(n, kNone), long_price(n, none), short_price(n, none), long_qty(n, 1), short_qty(n, 1),
          long_stop(n, none), long_target(n, none), short_stop(n, none), short_target(n, none), long_stop_offset(n, none),
          short_stop_offset(n, none), long_exit(n, 0), short_exit(n, 0) {}

    operator BarOrders() const {
        return {long_type, short_type, long_price, short_price, long_qty, short_qty, long_stop, long_target, short_stop,
                short_target, long_stop_offset, short_stop_offset, long_exit, short_exit};
    }
};

struct BarTrade {
    std::size_t entry_bar = 0, exit_bar = 0;
    int side = 0;  // +1 long, -1 short
    int qty = 0;
    double entry_price = 0.0, exit_price = 0.0;
    double pnl = 0.0;  // currency, net of commissions
    double commission = 0.0;
    double mae = 0.0, mfe = 0.0;  // adverse and favourable excursions in points, along the assumed intrabar path
    int exit_reason = 0;
};

struct BarResult {
    std::vector<double> pnl;   // per bar, currency, net of commissions
    std::vector<int> position; // contracts held at the close of each bar
    std::vector<BarTrade> trades;
    int n_fills = 0;
};

// P&L of several plans on the same bars: the plans one after the other, each in time order.
struct BarGrid {
    std::vector<double> pnl;
    std::vector<int> n_trades;
    std::size_t n_bars = 0, n_plans = 0;
};

namespace detail {

inline bool has(double v) { return std::isfinite(v); }

struct Bars {
    Column<double> open, high, low, close;
    Column<std::int64_t> session;
};

inline void validate_bars(const Bars& bars) {
    const auto& [open, high, low, close, session] = bars;
    const std::size_t n = open.size();
    if (high.size() != n || low.size() != n || close.size() != n || session.size() != n)
        throw std::invalid_argument("open, high, low, close and session must have the same length");
    for (std::size_t t = 0; t < n; ++t) {
        if (!(std::isfinite(open[t]) && std::isfinite(high[t]) && std::isfinite(low[t]) && std::isfinite(close[t])))
            throw std::invalid_argument("bar prices must be finite");
        if (low[t] > std::min(open[t], close[t]) || high[t] < std::max(open[t], close[t]))
            throw std::invalid_argument("each bar needs low <= min(open, close) and high >= max(open, close)");
        if (t > 0 && session[t] < session[t - 1]) throw std::invalid_argument("session identifiers must be non-decreasing");
    }
}

inline void validate_orders(const BarOrders& o, std::size_t n) {
    const auto size_ok = [n](const auto& v) { return v.size() == n; };
    if (!(size_ok(o.long_type) && size_ok(o.short_type) && size_ok(o.long_price) && size_ok(o.short_price) &&
          size_ok(o.long_qty) && size_ok(o.short_qty) && size_ok(o.long_stop) && size_ok(o.long_target) &&
          size_ok(o.short_stop) && size_ok(o.short_target) && size_ok(o.long_stop_offset) &&
          size_ok(o.short_stop_offset) && size_ok(o.long_exit) && size_ok(o.short_exit)))
        throw std::invalid_argument("every order array must have one value per bar");
    for (std::size_t t = 0; t < n; ++t) {
        for (int side = 0; side < 2; ++side) {
            const int type = side == 0 ? o.long_type[t] : o.short_type[t];
            const double price = side == 0 ? o.long_price[t] : o.short_price[t];
            const int qty = side == 0 ? o.long_qty[t] : o.short_qty[t];
            if (type < kNone || type > kLimit) throw std::invalid_argument("order type must be 0 (none), 1 (market), 2 (stop) or 3 (limit)");
            if (type != kNone && qty < 1) throw std::invalid_argument("entry quantities must be positive integers");
            if ((type == kStop || type == kLimit) && !std::isfinite(price)) throw std::invalid_argument("stop and limit entries need a finite price");
        }
    }
}

inline void validate_instrument(const BarInstrument& inst) {
    if (!(inst.point_value > 0.0) || !(inst.tick_size >= 0.0) || !(inst.commission >= 0.0) || !(inst.slippage_ticks >= 0.0))
        throw std::invalid_argument("invalid instrument: point_value > 0, tick_size, commission and slippage_ticks >= 0");
    if (inst.slippage_ticks > 0.0 && !(inst.tick_size > 0.0)) throw std::invalid_argument("slippage in ticks needs a positive tick_size");
}

// One plan on one series of bars. The state carried from bar to bar is the open position.
class BarSimulator {
public:
    std::vector<BarTrade> trades;
    int n_fills = 0;

    BarSimulator(const Bars& bars, const BarOrders& orders, const BarInstrument& inst)
        : bars_(bars), orders_(orders), inst_(inst), slip_(inst.slippage_ticks * inst.tick_size) {}

    // Calls record(t, pnl, contracts held at the close) for every bar after the first.
    template <class Fn>
    void run(Fn&& record) {
        for (std::size_t t = 1; t < bars_.close.size(); ++t) {
            const int held = pos_;
            cash_ = commission_ = 0.0;
            if (!quiet(t)) {
                trade(t);
            } else if (pos_ != 0) {
                touch(bars_.high[t]);
                touch(bars_.low[t]);
            }
            record(t, inst_.point_value * (pos_ * bars_.close[t] - held * bars_.close[t - 1] + cash_) - commission_, pos_);
        }
    }

private:
    static constexpr double none = std::numeric_limits<double>::quiet_NaN();
    enum Fill { kNothing, kProtectiveStop, kTarget, kBuy, kSell };

    const Bars& bars_;
    const BarOrders& orders_;
    const BarInstrument& inst_;
    const double slip_;
    // Open position.
    int pos_ = 0;
    std::size_t entry_bar_ = 0;
    double entry_price_ = 0.0, offset_ = none, mae_ = 0.0, mfe_ = 0.0;
    double stop_ = none, target_ = none;  // protective levels during the current bar
    // Cash flow and commissions of the current bar.
    double cash_ = 0.0, commission_ = 0.0;

    int side() const { return pos_ > 0 ? 1 : (pos_ < 0 ? -1 : 0); }

    // Whether an entry order may fill in a bar with this range. Buy stops and sell limits wait above the market, buy
    // limits and sell stops below it.
    static bool in_reach(int type, double price, bool buy, double low, double high) {
        if (type == kNone) return false;
        if (type == kMarket) return true;
        return buy == (type == kStop) ? high >= price : low <= price;
    }

    // True for the bars, most of them in practice, in which nothing can be filled: the position is then only marked to
    // market. The test may let a bar through to the full simulation without need, never the opposite.
    bool quiet(std::size_t t) const {
        const std::size_t d = t - 1;
        const double high = bars_.high[t], low = bars_.low[t];
        if (pos_ <= 0 && in_reach(orders_.long_type[d], orders_.long_price[d], true, low, high)) return false;
        if (pos_ >= 0 && in_reach(orders_.short_type[d], orders_.short_price[d], false, low, high)) return false;
        if (pos_ == 0) return true;
        if (t + 1 == bars_.close.size() || (inst_.exit_on_session_close && bars_.session[t + 1] != bars_.session[t])) return false;
        if (pos_ > 0)
            return !(orders_.long_exit[d] || low <= orders_.long_stop[d] || low <= entry_price_ - offset_ ||
                     high >= orders_.long_target[d]);
        return !(orders_.short_exit[d] || high >= orders_.short_stop[d] || high >= entry_price_ + offset_ ||
                 low <= orders_.short_target[d]);
    }

    void touch(double price) {  // record the excursion of the open position at a visited price
        if (pos_ == 0) return;
        const int s = side();
        mfe_ = std::max(mfe_, s * (price - entry_price_));
        mae_ = std::max(mae_, s * (entry_price_ - price));
    }

    void close_trade(std::size_t t, double price, int reason) {
        const int s = side(), qty = std::abs(pos_);
        touch(price);
        BarTrade tr;
        tr.entry_bar = entry_bar_;
        tr.exit_bar = t;
        tr.side = s;
        tr.qty = qty;
        tr.entry_price = entry_price_;
        tr.exit_price = price;
        tr.commission = 2.0 * qty * inst_.commission;
        tr.pnl = s * qty * (price - entry_price_) * inst_.point_value - tr.commission;
        tr.mae = mae_;
        tr.mfe = mfe_;
        tr.exit_reason = reason;
        trades.push_back(tr);
        cash_ += pos_ * price;  // the closing fill trades -pos contracts at `price`
        commission_ += qty * inst_.commission;
        ++n_fills;
        pos_ = 0;
        stop_ = target_ = none;
    }

    // Entry fill of the order decided at bar t - 1; an open position on the other side is closed at the same price.
    void enter(std::size_t t, double price, int new_side) {
        const std::size_t d = t - 1;
        if (pos_ != 0 && side() != new_side) close_trade(t, price, kExitReversal);
        if (pos_ == 0) {
            const int qty = new_side > 0 ? orders_.long_qty[d] : orders_.short_qty[d];
            pos_ = new_side * qty;
            entry_price_ = price;
            entry_bar_ = t;
            offset_ = new_side > 0 ? orders_.long_stop_offset[d] : orders_.short_stop_offset[d];
            mae_ = mfe_ = 0.0;
            cash_ -= pos_ * price;
            commission_ += qty * inst_.commission;
            ++n_fills;
        }
        arm(t);
    }

    // Protective levels of the position during bar t: on its entry bar the offset stop when given, else the price stop;
    // afterwards the tighter of the two.
    void arm(std::size_t t) {
        stop_ = target_ = none;
        if (pos_ == 0) return;
        const std::size_t d = t - 1;
        const double price_stop = pos_ > 0 ? orders_.long_stop[d] : orders_.short_stop[d];
        const double offset_stop = pos_ > 0 ? entry_price_ - offset_ : entry_price_ + offset_;
        if (!has(offset_)) stop_ = price_stop;
        else if (entry_bar_ == t || !has(price_stop)) stop_ = offset_stop;
        else stop_ = pos_ > 0 ? std::max(price_stop, offset_stop) : std::min(price_stop, offset_stop);
        target_ = pos_ > 0 ? orders_.long_target[d] : orders_.short_target[d];
    }

    // A limit order to sell (buy) at `limit` fills when the market trades above (below) it, or at it when a touch is enough.
    bool sells_at(double limit, double price) const { return inst_.limit_on_touch ? price >= limit : price > limit; }
    bool buys_at(double limit, double price) const { return inst_.limit_on_touch ? price <= limit : price < limit; }

    // A held or just-opened position whose stop or target the bar opens beyond is closed at the open.
    void gap_check(std::size_t t, double open) {
        if (pos_ > 0) {
            if (has(stop_) && open <= stop_) close_trade(t, open - slip_, kExitStop);
            else if (has(target_) && sells_at(target_, open)) close_trade(t, open, kExitTarget);
        } else if (pos_ < 0) {
            if (has(stop_) && open >= stop_) close_trade(t, open + slip_, kExitStop);
            else if (has(target_) && buys_at(target_, open)) close_trade(t, open, kExitTarget);
        }
    }

    void trade(std::size_t t) {
        const std::size_t d = t - 1;  // decision bar of the orders working during bar t
        const double O = bars_.open[t], H = bars_.high[t], L = bars_.low[t], C = bars_.close[t];
        int buy = pos_ > 0 ? kNone : orders_.long_type[d], sell = pos_ < 0 ? kNone : orders_.short_type[d];  // one entry per direction
        const double buy_price = orders_.long_price[d], sell_price = orders_.short_price[d];

        // 1. At the open: market exits, gaps through protective levels, market entries and gapped entry orders.
        arm(t);
        if ((pos_ > 0 && orders_.long_exit[d]) || (pos_ < 0 && orders_.short_exit[d])) close_trade(t, O - side() * slip_, kExitMarket);
        gap_check(t, O);
        touch(O);
        if (buy == kMarket || (buy == kStop && O >= buy_price) || (buy == kLimit && buys_at(buy_price, O))) {
            enter(t, buy == kLimit ? O : O + slip_, +1);
            buy = kNone;
            gap_check(t, O);
        }
        if (sell == kMarket || (sell == kStop && O <= sell_price) || (sell == kLimit && sells_at(sell_price, O))) {
            enter(t, sell == kLimit ? O : O - slip_, -1);
            sell = kNone;
            gap_check(t, O);
        }

        // 2. Along the intrabar path: the nearest order price ahead is filled first.
        const bool high_first = (H - O) < (O - L);
        const double pivots[4] = {O, high_first ? H : L, high_first ? L : H, C};
        for (int seg = 0; seg < 3; ++seg) {
            const double a = pivots[seg], b = pivots[seg + 1];
            if (a == b) continue;
            const bool up = b > a;
            double now = a;
            for (;;) {
                Fill next = kNothing;
                double level = none, distance = 0.0;
                const auto consider = [&](double price, Fill kind) {
                    const double ahead = up ? price - now : now - price;
                    if (ahead >= 0.0 && (next == kNothing || ahead < distance)) {
                        next = kind;
                        level = price;
                        distance = ahead;
                    }
                };
                if (pos_ > 0) {
                    if (!up && has(stop_) && stop_ >= b) consider(stop_, kProtectiveStop);
                    if (up && has(target_) && sells_at(target_, b)) consider(target_, kTarget);
                } else if (pos_ < 0) {
                    if (up && has(stop_) && stop_ <= b) consider(stop_, kProtectiveStop);
                    if (!up && has(target_) && buys_at(target_, b)) consider(target_, kTarget);
                }
                if (buy == kStop && up && buy_price <= b) consider(buy_price, kBuy);
                if (buy == kLimit && !up && buys_at(buy_price, b)) consider(buy_price, kBuy);
                if (sell == kStop && !up && sell_price >= b) consider(sell_price, kSell);
                if (sell == kLimit && up && sells_at(sell_price, b)) consider(sell_price, kSell);
                if (next == kNothing) break;
                if (next == kProtectiveStop) {
                    close_trade(t, level - side() * slip_, kExitStop);
                } else if (next == kTarget) {
                    close_trade(t, level, kExitTarget);
                } else if (next == kBuy) {
                    enter(t, buy == kStop ? level + slip_ : level, +1);
                    buy = kNone;
                } else {
                    enter(t, sell == kStop ? level - slip_ : level, -1);
                    sell = kNone;
                }
                now = level;
                touch(now);
            }
            touch(b);
        }

        // 3. At the close: end of data and session end.
        if (pos_ == 0) return;
        if (t + 1 == bars_.close.size()) close_trade(t, C, kExitEndOfData);
        else if (inst_.exit_on_session_close && bars_.session[t + 1] != bars_.session[t]) close_trade(t, C - side() * slip_, kExitSessionClose);
    }
};

}  // namespace detail

inline BarResult bar_backtest(Column<double> open, Column<double> high, Column<double> low, Column<double> close,
                              Column<std::int64_t> session, const BarOrders& orders, const BarInstrument& inst) {
    const detail::Bars bars{open, high, low, close, session};
    detail::validate_bars(bars);
    detail::validate_orders(orders, open.size());
    detail::validate_instrument(inst);
    BarResult res;
    res.pnl.assign(open.size(), 0.0);
    res.position.assign(open.size(), 0);
    detail::BarSimulator simulator(bars, orders, inst);
    simulator.run([&](std::size_t t, double pnl, int position) {
        res.pnl[t] = pnl;
        res.position[t] = position;
    });
    res.trades = std::move(simulator.trades);
    res.n_fills = simulator.n_fills;
    return res;
}

// Several order plans on the same bars, evaluated in parallel (for parameter grids).
inline BarGrid bar_backtest_many(Column<double> open, Column<double> high, Column<double> low, Column<double> close,
                                 Column<std::int64_t> session, const std::vector<BarOrders>& plans, const BarInstrument& inst,
                                 int n_threads = 0) {
    const detail::Bars bars{open, high, low, close, session};
    detail::validate_bars(bars);
    detail::validate_instrument(inst);
    BarGrid grid;
    grid.n_bars = open.size();
    grid.n_plans = plans.size();
    grid.pnl.assign(grid.n_bars * grid.n_plans, 0.0);
    grid.n_trades.assign(grid.n_plans, 0);
    parallel_for(grid.n_plans, n_threads, [&](std::size_t j) {
        detail::validate_orders(plans[j], grid.n_bars);
        detail::BarSimulator simulator(bars, plans[j], inst);
        double* out = grid.pnl.data() + j * grid.n_bars;
        simulator.run([&](std::size_t t, double pnl, int) { out[t] = pnl; });
        grid.n_trades[j] = static_cast<int>(simulator.trades.size());
    });
    return grid;
}

}  // namespace bt
