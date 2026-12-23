# Data, tests and figure of wti_brent_cointegration_r.ipynb.

# ------------------------------------------------------------------------------------ data

# A series of FRED, with the date and the value; the days without a value are NA.
fred <- function(id) {
  url <- paste0("https://fred.stlouisfed.org/graph/fredgraph.csv?id=", id)
  series <- read.csv(cached_download(url, paste0(id, ".csv")), na.strings = ".")
  names(series) <- c("date", id)
  series$date <- as.Date(series$date)
  series
}

# Rows of a table from the first to the last year of a sample.
years <- function(table, sample) {
  year <- as.integer(format(table$date, "%Y"))
  table[year >= sample[1] & year <= sample[2], ]
}

# ------------------------------------------------------------------------------------ tests

# ADF statistic of the residuals, without intercept: the lags are those given or chosen by AIC.
adf_statistic <- function(residuals, lags, selection = "Fixed") {
  ur.df(residuals, type = "none", lags = lags, selectlags = selection)@teststat[1]
}

# Largest number of lags, as in Schwert (1989).
longest_lag <- function(n) min(ceiling(12 * (n / 100)^0.25), n %/% 2 - 1)

# Days in which a deviation halves, from the regression of the changes on the level before.
half_life <- function(residuals) {
  slope <- coef(lm(diff(residuals) ~ head(residuals, -1)))[[2]]
  -log(2) / log1p(slope)
}

# Phillips and Ouliaris (1990); the warning says that the p-value is outside the printed table.
phillips_ouliaris <- function(prices) suppressWarnings(po.test(as.matrix(prices)))

# Johansen (1991) trace test, with a constant in the relation, and the long-run hedge ratio.
johansen <- function(prices) {
  test <- ca.jo(prices, type = "trace", ecdet = "const", K = 2, spec = "transitory")
  trace <- rev(test@teststat)  # no relation first, then at most one
  critical <- rev(test@cval[, "5pct"])
  data.frame(
    `trace r = 0` = trace[1],
    `5% c.v. r = 0` = critical[1],
    `trace r <= 1` = trace[2],
    `5% c.v. r <= 1` = critical[2],
    `relations at 5%` = sum(trace > critical),
    `long-run hedge ratio` = -test@V[2, 1] / test@V[1, 1],
    check.names = FALSE,
    row.names = NULL
  )
}

# ------------------------------------------------------------------------------------ figure

# Spread between the two prices, in dollars, with the band of two standard deviations.
plot_spread <- function(date, spread) {
  band <- 2 * sd(spread)
  inside <- mean(abs(spread) <= band)
  ggplot(data.frame(date, spread), aes(date, spread)) +
    annotate(
      "rect", xmin = min(date), xmax = max(date), ymin = -band, ymax = band,
      fill = COLORS[1], alpha = 0.10
    ) +
    geom_hline(yintercept = 0, colour = INK[["axis"]], linewidth = 0.4) +
    geom_line(colour = COLORS[1], linewidth = 0.35) +
    annotate(
      "text", x = min(date), y = band, hjust = 0, vjust = -0.6, size = 3, colour = INK[["text"]],
      label = sprintf("within 2 standard deviations (%.1f dollars)", band)
    ) +
    scale_x_date(
      expand = expansion(mult = 0), breaks = as.Date(sprintf("%d-01-01", seq(1990, 2025, 5))),
      date_labels = "%Y"
    ) +
    scale_y_continuous(labels = function(v) minus(format(v, trim = TRUE))) +
    labs(
      title = sprintf(
        "The spread stays within 2 standard deviations on %.0f%% of days", 100 * inside
      ),
      subtitle = paste(
        "WTI minus the full-sample hedge of Brent, USD per barrel, 1988\u20132025;",
        sprintf("it ranges from \u2212%.0f to +%.0f", -min(spread), max(spread))
      ),
      x = NULL, y = NULL
    )
}
