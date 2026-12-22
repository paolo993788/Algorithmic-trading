// Kalman filter for a time-varying linear regression y_t = alpha_t + beta_t x_t + e_t.
//
// State theta_t = (alpha_t, beta_t)' follows a random walk,
//     theta_t = theta_{t-1} + w_t,  w_t ~ N(0, delta / (1 - delta) I),
// and the observation noise is e_t ~ N(0, obs_var). This parametrisation of
// the state noise follows Chan (2013), Algorithmic Trading, chapter 3.
// The filter is started from theta_0 = 0 with a diffuse covariance
// init_var * I. For each date it returns the one-step-ahead prediction of the
// state (information up to t - 1), the forecast error of y_t and its
// variance, and the filtered state (information up to t).
#pragma once

#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

namespace bt {

struct KalmanResult {
    std::vector<double> alpha_pred, beta_pred;  // theta_{t|t-1}
    std::vector<double> alpha_filt, beta_filt;  // theta_{t|t}
    std::vector<double> error;                  // y_t - (alpha_{t|t-1} + beta_{t|t-1} x_t)
    std::vector<double> error_var;              // forecast variance of y_t
    double loglik = 0.0;                        // Gaussian log-likelihood from index `burn_in`
};

inline KalmanResult kalman_regression(const std::vector<double>& y, const std::vector<double>& x, double delta,
                                      double obs_var, double init_var = 1e4, std::size_t burn_in = 0) {
    if (y.size() != x.size()) throw std::invalid_argument("y and x must have the same length");
    if (!(delta > 0.0 && delta < 1.0) || !(obs_var > 0.0) || !(init_var > 0.0))
        throw std::invalid_argument("need 0 < delta < 1, obs_var > 0 and init_var > 0");
    const std::size_t n = y.size();
    const double q = delta / (1.0 - delta);
    const double nan = std::numeric_limits<double>::quiet_NaN();
    KalmanResult res;
    res.alpha_pred.assign(n, nan);
    res.beta_pred.assign(n, nan);
    res.alpha_filt.assign(n, nan);
    res.beta_filt.assign(n, nan);
    res.error.assign(n, nan);
    res.error_var.assign(n, nan);

    double a = 0.0, b = 0.0;                         // state estimate
    double p11 = init_var, p12 = 0.0, p22 = init_var;  // state covariance
    const double log_2pi = 1.83787706640934548356;
    for (std::size_t t = 0; t < n; ++t) {
        // Prediction step: random-walk state.
        p11 += q;
        p22 += q;
        res.alpha_pred[t] = a;
        res.beta_pred[t] = b;
        if (std::isfinite(y[t]) && std::isfinite(x[t])) {
            const double xt = x[t];
            const double hp1 = p11 + p12 * xt;  // (h P)_1 with h = (1, x_t)
            const double hp2 = p12 + p22 * xt;  // (h P)_2
            const double S = hp1 + hp2 * xt + obs_var;
            const double e = y[t] - (a + b * xt);
            const double k1 = hp1 / S, k2 = hp2 / S;
            a += k1 * e;
            b += k2 * e;
            p11 -= k1 * hp1;
            p12 -= k1 * hp2;
            p22 -= k2 * hp2;
            res.error[t] = e;
            res.error_var[t] = S;
            if (t >= burn_in) res.loglik -= 0.5 * (log_2pi + std::log(S) + e * e / S);
        }
        res.alpha_filt[t] = a;
        res.beta_filt[t] = b;
    }
    return res;
}

// Gaussian log-likelihood of the regression with its derivatives with respect to the unconstrained parameters
// (ln q, ln obs_var), q = delta / (1 - delta), that is (logit delta, ln obs_var).
struct KalmanLikelihood {
    double loglik = 0.0;
    double gradient[2] = {0.0, 0.0};
    double information[3] = {0.0, 0.0, 0.0};  // expected information: (1, 1), (1, 2) and (2, 2)
};

// Prediction-error decomposition (Harvey, 1989, section 3.4), differentiated along the recursion of the filter (as in
// Kitagawa, 2020, arXiv:2011.09638), so that one pass gives the exact gradient. With S the variance and e the error of
// the one-step forecast of a day, and subscripts for derivatives, the terms of the sums over the days are
//   log-likelihood     -(ln 2 pi + ln S + e^2 / S) / 2,
//   gradient i         -(S_i / S + 2 e e_i / S - e^2 S_i / S^2) / 2,
//   information i, j   S_i S_j / (2 S^2) + e_i e_j / S.
// The last line is the conditional expectation of minus the second derivative: it needs first derivatives only and is
// positive semi-definite, which makes its inverse a good first metric for the maximisation.
inline KalmanLikelihood kalman_likelihood(const std::vector<double>& y, const std::vector<double>& x, double log_q,
                                          double log_obs_var, double init_var = 1e4, std::size_t burn_in = 0) {
    if (y.size() != x.size()) throw std::invalid_argument("y and x must have the same length");
    if (!std::isfinite(log_q) || !std::isfinite(log_obs_var) || !(init_var > 0.0))
        throw std::invalid_argument("need finite log-parameters and init_var > 0");
    const double q = std::exp(log_q), obs_var = std::exp(log_obs_var);
    const double log_2pi = 1.83787706640934548356;
    KalmanLikelihood out;
    double a = 0.0, b = 0.0, p11 = init_var, p12 = 0.0, p22 = init_var;
    double da[2] = {}, db[2] = {}, d11[2] = {}, d12[2] = {}, d22[2] = {};
    for (std::size_t t = 0; t < y.size(); ++t) {
        p11 += q;
        p22 += q;
        d11[0] += q;
        d22[0] += q;
        const double xt = x[t];
        if (!std::isfinite(y[t]) || !std::isfinite(xt)) continue;
        const double hp1 = p11 + p12 * xt, hp2 = p12 + p22 * xt;
        const double S = hp1 + hp2 * xt + obs_var, inv = 1.0 / S;
        const double e = y[t] - (a + b * xt);
        const double k1 = hp1 * inv, k2 = hp2 * inv;
        double dS[2], de[2];
        for (int i = 0; i < 2; ++i) {
            const double dhp1 = d11[i] + d12[i] * xt, dhp2 = d12[i] + d22[i] * xt;
            dS[i] = dhp1 + dhp2 * xt + (i == 1 ? obs_var : 0.0);
            de[i] = -(da[i] + db[i] * xt);
            const double dk1 = (dhp1 - k1 * dS[i]) * inv, dk2 = (dhp2 - k2 * dS[i]) * inv;
            da[i] += dk1 * e + k1 * de[i];
            db[i] += dk2 * e + k2 * de[i];
            d11[i] -= dk1 * hp1 + k1 * dhp1;
            d12[i] -= dk1 * hp2 + k1 * dhp2;
            d22[i] -= dk2 * hp2 + k2 * dhp2;
        }
        a += k1 * e;
        b += k2 * e;
        p11 -= k1 * hp1;
        p12 -= k1 * hp2;
        p22 -= k2 * hp2;
        if (t < burn_in) continue;
        const double z2 = e * e * inv;
        out.loglik -= 0.5 * (log_2pi + std::log(S) + z2);
        for (int i = 0; i < 2; ++i) out.gradient[i] -= 0.5 * inv * (dS[i] * (1.0 - z2) + 2.0 * e * de[i]);
        out.information[0] += inv * (0.5 * dS[0] * dS[0] * inv + de[0] * de[0]);
        out.information[1] += inv * (0.5 * dS[0] * dS[1] * inv + de[0] * de[1]);
        out.information[2] += inv * (0.5 * dS[1] * dS[1] * inv + de[1] * de[1]);
    }
    return out;
}

}  // namespace bt
