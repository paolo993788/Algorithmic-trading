// Statistics for backtest evaluation:
// * combinatorially symmetric cross-validation (CSCV) and the probability of
//   backtest overfitting (Bailey, Borwein, Lopez de Prado and Zhu, 2017);
// * stationary bootstrap (Politis and Romano, 1994) of the Sharpe ratio and of
//   the means of many series resampled jointly (the engine behind White's
//   Reality Check, Hansen's SPA test and the Romano-Wolf stepdown procedure).
#pragma once

#include <algorithm>
#include <bitset>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include "parallel.hpp"
#include "random.hpp"

namespace bt {

struct CscvResult {
    std::size_t n_combinations = 0;
    std::vector<double> logit;            // lambda_c = ln(w / (1 - w)), w = relative OOS rank of the IS winner
    std::vector<double> is_sharpe;        // in-sample Sharpe ratio of the IS winner (per period)
    std::vector<double> oos_sharpe;       // out-of-sample Sharpe ratio of the same configuration
    std::vector<int> best;                // index of the IS winner
    double pbo = 0.0;                     // share of combinations with lambda_c <= 0
};

inline double sharpe_from_moments(double sum, double sum_sq, double n) {
    const double mean = sum / n;
    const double var = (sum_sq - n * mean * mean) / (n - 1.0);
    return var > 1e-300 ? mean / std::sqrt(var) : 0.0;
}

namespace detail {

// Sums of the rows of a (n_blocks x width) matrix over every subset of its rows: row m of the result adds the blocks
// whose bits are set in m. Each block doubles the table: the subsets that contain it are the previous ones plus itself.
inline std::vector<double> subset_sums(const double* blocks, int n_blocks, std::size_t width) {
    std::vector<double> table((std::size_t{1} << n_blocks) * width, 0.0);
    for (int i = 0; i < n_blocks; ++i) {
        const double* block = blocks + static_cast<std::size_t>(i) * width;
        const double* without = table.data();
        double* with = table.data() + (std::size_t{1} << i) * width;
        for (std::size_t m = 0; m < std::size_t{1} << i; ++m, without += width, with += width)
            for (std::size_t j = 0; j < width; ++j) with[j] = without[j] + block[j];
    }
    return table;
}

}  // namespace detail

// returns: (time, strategy) row-major matrix. The time axis is split into S contiguous blocks of equal length (the
// oldest observations that do not fill a block are dropped); every choice of S/2 blocks forms the in-sample set and the
// complement the out-of-sample set.
//
// Cost: the moments over a set of blocks are the sum of two rows of tables that hold every subset of the first and of
// the last S/2 blocks: one addition per moment and strategy instead of S/2. The complement is looked up as well rather
// than obtained by subtraction, which would leave rounding noise in the variance of a strategy that did not trade out
// of sample. Strategies are ranked by s |s| / q (s: sum of the returns, q: sum of their squares; zero without trades),
// an increasing function of the Sharpe ratio that needs neither the variance nor a square root.
inline CscvResult cscv(const std::vector<double>& returns, std::size_t n_obs, std::size_t n_strategies, int S,
                       int n_threads = 0) {
    if (returns.size() != n_obs * n_strategies) throw std::invalid_argument("returns must have n_obs * n_strategies values");
    if (S < 2 || S % 2 != 0 || S > 24) throw std::invalid_argument("S must be even and between 2 and 24");
    if (n_strategies < 2) throw std::invalid_argument("need at least two strategies");
    const std::size_t block = n_obs / static_cast<std::size_t>(S);
    if (block < 2) throw std::invalid_argument("too few observations for the number of blocks");
    const std::size_t offset = n_obs - block * S;

    const std::size_t width = 2 * n_strategies;  // sums of the returns, then sums of their squares
    std::vector<double> blocks(static_cast<std::size_t>(S) * width, 0.0);
    for (std::size_t s = 0; s < static_cast<std::size_t>(S); ++s)
        for (std::size_t t = offset + s * block; t < offset + (s + 1) * block; ++t)
            for (std::size_t j = 0; j < n_strategies; ++j) {
                const double r = returns[t * n_strategies + j];
                blocks[s * width + j] += r;
                blocks[s * width + n_strategies + j] += r * r;
            }
    const int h = S / 2;
    const std::vector<double> first = detail::subset_sums(blocks.data(), h, width);
    const std::vector<double> last = detail::subset_sums(blocks.data() + static_cast<std::size_t>(h) * width, h, width);

    std::vector<std::uint32_t> masks;
    for (std::uint32_t m = 0; m < 1u << S; ++m)
        if (std::bitset<32>(m).count() == static_cast<std::size_t>(h)) masks.push_back(m);
    CscvResult res;
    res.n_combinations = masks.size();
    res.logit.resize(masks.size());
    res.is_sharpe.resize(masks.size());
    res.oos_sharpe.resize(masks.size());
    res.best.resize(masks.size());
    const double half = static_cast<double>(block) * h;
    const std::uint32_t all = (1u << h) - 1u;
    const std::size_t chunk = 64;  // combinations per task: one pair of work arrays serves all of them
    parallel_for((masks.size() + chunk - 1) / chunk, n_threads, [&](std::size_t task) {
        std::vector<double> is(n_strategies), oos(n_strategies);
        for (std::size_t c = task * chunk; c < std::min(masks.size(), (task + 1) * chunk); ++c) {
            const std::uint32_t low = masks[c] & all, high = masks[c] >> h;
            const double* is_a = first.data() + low * width;
            const double* is_b = last.data() + high * width;
            const double* oos_a = first.data() + (all ^ low) * width;
            const double* oos_b = last.data() + (all ^ high) * width;
            const auto score = [&](const double* a, const double* b, std::size_t j) {
                const double s = a[j] + b[j], q = a[n_strategies + j] + b[n_strategies + j];
                return q > 0.0 ? s * std::abs(s) / q : 0.0;
            };
            for (std::size_t j = 0; j < n_strategies; ++j) is[j] = score(is_a, is_b, j);
            for (std::size_t j = 0; j < n_strategies; ++j) oos[j] = score(oos_a, oos_b, j);
            const std::size_t star = static_cast<std::size_t>(std::max_element(is.begin(), is.end()) - is.begin());
            // Relative rank of the IS winner out of sample (1 = worst), ties averaged.
            const double reference = oos[star];
            std::size_t less = 0, equal = 0;
            for (double v : oos) {
                less += v < reference ? 1 : 0;
                equal += v == reference ? 1 : 0;
            }
            const double rank = static_cast<double>(less) + 0.5 * (static_cast<double>(equal) - 1.0) + 1.0;
            const double w = rank / (static_cast<double>(n_strategies) + 1.0);
            res.logit[c] = std::log(w / (1.0 - w));
            const auto sharpe = [&](const double* a, const double* b) {
                return sharpe_from_moments(a[star] + b[star], a[n_strategies + star] + b[n_strategies + star], half);
            };
            res.is_sharpe[c] = sharpe(is_a, is_b);
            res.oos_sharpe[c] = sharpe(oos_a, oos_b);
            res.best[c] = static_cast<int>(star);
        }
    });
    std::size_t overfit = 0;
    for (double l : res.logit) overfit += l <= 0.0 ? 1 : 0;
    res.pbo = static_cast<double>(overfit) / static_cast<double>(masks.size());
    return res;
}

// Blocks of the stationary bootstrap: the first index is uniform on {0, ..., n-1}; each following index starts a new
// block at a uniform position with probability 1 / mean_block and otherwise continues the current block (i + 1,
// wrapping around at n). Block lengths are therefore geometric with mean `mean_block`. Stream `stream` of seed `seed`
// is the same whatever thread draws it, so results do not depend on the thread count.
class StationaryBlocks {
public:
    StationaryBlocks(std::size_t n, double mean_block, std::uint64_t seed, std::uint64_t stream)
        : n_(n), p_new_(1.0 / mean_block), rng_(seed, stream) {}

    // Calls fn(first, count) for the runs of consecutive observations first, ..., first + count - 1 (never past
    // n - 1: a block that wraps around is split) that make up a resample of `length` observations, in drawing order.
    template <class Fn>
    void resample(std::size_t length, Fn&& fn) {
        if (length == 0) return;
        const auto emit = [&](std::size_t first, std::size_t count) {
            for (; first + count > n_; first = 0) {
                fn(first, n_ - first);
                count -= n_ - first;
            }
            fn(first, count);
        };
        std::size_t first = random_index(), count = 1;
        for (std::size_t k = 1; k < length; ++k) {
            if (rng_.uniform() < p_new_) {
                emit(first, count);
                first = random_index();
                count = 1;
            } else {
                ++count;
            }
        }
        emit(first, count);
    }

private:
    std::size_t random_index() {
        return std::min(static_cast<std::size_t>(rng_.uniform() * static_cast<double>(n_)), n_ - 1);
    }

    std::size_t n_;
    double p_new_;
    Xoshiro256 rng_;
};

inline void check_bootstrap_args(std::size_t n, double mean_block, int n_boot) {
    if (n < 2 || !(mean_block >= 1.0) || n_boot < 1) throw std::invalid_argument("invalid bootstrap parameters");
}

// Means of `n_series` series resampled jointly: x is an (n_obs x n_series) row-major matrix of finite values and every
// replicate draws whole rows, preserving the dependence across series. Returns an (n_boot x n_series) row-major
// matrix; replicate b uses stream (seed, b), so results are bitwise identical for any number of threads.
//
// Cost: the sum of a block is the difference of two cumulative sums, whatever its length, so that a replicate takes
// about n_obs / mean_block x n_series subtractions (and n_obs random numbers) instead of n_obs x n_series additions.
// The cumulative sums are taken of the deviations from the sample means: they stay of the order of sqrt(n_obs)
// standard deviations, and the differences lose no accuracy to a common level of the series. Blocks land on random
// rows, so memory access dominates: the series are stored and processed eight at a time (a row is one cache line and
// the table in use fits in the L2 cache), with the blocks of a batch of replicates drawn once for all of them.
inline std::vector<double> stationary_bootstrap_means(const std::vector<double>& x, std::size_t n_obs,
                                                      std::size_t n_series, double mean_block, int n_boot,
                                                      std::uint64_t seed, int n_threads = 0) {
    if (x.size() != n_obs * n_series) throw std::invalid_argument("x must have n_obs * n_series values");
    if (n_series < 1) throw std::invalid_argument("need at least one series");
    check_bootstrap_args(n_obs, mean_block, n_boot);
    const double n = static_cast<double>(n_obs);
    std::vector<double> mean(n_series, 0.0);
    for (std::size_t t = 0; t < n_obs; ++t)
        for (std::size_t j = 0; j < n_series; ++j) mean[j] += x[t * n_series + j];
    for (double& m : mean) {
        m /= n;
        if (!std::isfinite(m)) throw std::invalid_argument("x must contain finite values only");
    }
    constexpr std::size_t group = 8, batch = 32;
    std::vector<double> cumulative((n_obs + 1) * n_series, 0.0);  // per group, row t: sums of the first t deviations
    for (std::size_t j0 = 0; j0 < n_series; j0 += group) {
        const std::size_t width = std::min(group, n_series - j0);
        double* row = cumulative.data() + (n_obs + 1) * j0;
        for (std::size_t t = 0; t < n_obs; ++t, row += width)
            for (std::size_t j = 0; j < width; ++j) row[width + j] = row[j] + (x[t * n_series + j0 + j] - mean[j0 + j]);
    }

    struct Run {
        std::size_t first, count;
    };
    const std::size_t replicates = static_cast<std::size_t>(n_boot);
    std::vector<double> out(replicates * n_series);
    parallel_for((replicates + batch - 1) / batch, n_threads, [&](std::size_t task) {
        const std::size_t b0 = task * batch, b1 = std::min(replicates, b0 + batch);
        std::vector<Run> runs;
        runs.reserve(static_cast<std::size_t>(1.1 * static_cast<double>((b1 - b0) * n_obs) / mean_block));
        std::size_t end[batch];  // runs of replicate b0 + i: end[i - 1] to end[i]
        for (std::size_t b = b0; b < b1; ++b) {
            StationaryBlocks(n_obs, mean_block, seed, b).resample(n_obs, [&](std::size_t first, std::size_t count) {
                runs.push_back({first, count});
            });
            end[b - b0] = runs.size();
        }
        for (std::size_t j0 = 0; j0 < n_series; j0 += group) {
            const std::size_t width = std::min(group, n_series - j0);
            const double* table = cumulative.data() + (n_obs + 1) * j0;
            std::size_t r = 0;
            for (std::size_t b = b0; b < b1; ++b) {
                double sum[group] = {};
                for (; r < end[b - b0]; ++r) {
                    const double* before = table + runs[r].first * width;
                    const double* after = before + runs[r].count * width;
                    for (std::size_t j = 0; j < width; ++j) sum[j] += after[j] - before[j];
                }
                for (std::size_t j = 0; j < width; ++j) out[b * n_series + j0 + j] = mean[j0 + j] + sum[j] / n;
            }
        }
    });
    return out;
}

// Annualised Sharpe ratios of `n_boot` stationary-bootstrap resamples (replicate b uses stream (seed, b)): the first two
// moments of a resample are the resampled means of r and r^2.
inline std::vector<double> stationary_bootstrap_sharpe(const std::vector<double>& r, double mean_block, int n_boot,
                                                       std::uint64_t seed, double periods_per_year, int n_threads = 0) {
    std::vector<double> powers(2 * r.size());
    for (std::size_t t = 0; t < r.size(); ++t) {
        powers[2 * t] = r[t];
        powers[2 * t + 1] = r[t] * r[t];
    }
    const std::vector<double> m = stationary_bootstrap_means(powers, r.size(), 2, mean_block, n_boot, seed, n_threads);
    const double n = static_cast<double>(r.size());
    std::vector<double> out(static_cast<std::size_t>(n_boot));
    for (std::size_t b = 0; b < out.size(); ++b)
        out[b] = sharpe_from_moments(n * m[2 * b], n * m[2 * b + 1], n) * std::sqrt(periods_per_year);
    return out;
}

// The first `length` indices of stream (seed, stream), for tests and reference implementations.
inline std::vector<std::size_t> stationary_bootstrap_indices(std::size_t n, double mean_block, std::uint64_t seed,
                                                             std::uint64_t stream, std::size_t length) {
    check_bootstrap_args(n, mean_block, 1);
    std::vector<std::size_t> out;
    out.reserve(length);
    StationaryBlocks(n, mean_block, seed, stream).resample(length, [&](std::size_t first, std::size_t count) {
        for (std::size_t t = first; t < first + count; ++t) out.push_back(t);
    });
    return out;
}

}  // namespace bt
