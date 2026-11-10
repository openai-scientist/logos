# Reference values for the tables families of the runner registry.
#
# Run from services/runner:
#   Rscript tests/fixtures/tables_reference.R
# then record the hash of this file in the JSON (R has no sha256 in base):
#   uv run python -c "import hashlib, json, pathlib as p; f = p.Path('tests/fixtures/tables_reference.json'); d = json.loads(f.read_text()); d['provenance']['generator_sha256'] = hashlib.sha256(p.Path('tests/fixtures/tables_reference.R').read_bytes()).hexdigest(); f.write_text(json.dumps(d, indent=1) + '\n')"
#
# It writes tables_reference.csv (seeded data, one block per scenario) and
# tables_reference.json (expected values). Base R functions give every value except the
# Newcombe hybrid score interval, the McNemar Wald interval and the exact conditional
# interval of the odds ratio, which are written out by hand.

library(jsonlite)

set.seed(20261025)
conf <- 0.95
conf90 <- 0.90

draw <- function(scenario, x, y) data.frame(scenario = scenario, x = x, y = y)

# chi_square: 3 x 3 (exposure group by outcome category) and 2 x 2.
g3 <- sample(c("a", "b", "c"), 240, replace = TRUE, prob = c(0.4, 0.35, 0.25))
o3 <- ifelse(g3 == "a", sample(c("low", "mid", "high"), 240, TRUE, c(0.5, 0.3, 0.2)),
  ifelse(g3 == "b", sample(c("low", "mid", "high"), 240, TRUE, c(0.3, 0.4, 0.3)),
    sample(c("low", "mid", "high"), 240, TRUE, c(0.2, 0.3, 0.5))))
g2 <- sample(c("ctl", "trt"), 180, replace = TRUE)
o2 <- ifelse(g2 == "trt", sample(c("no", "yes"), 180, TRUE, c(0.6, 0.4)),
  sample(c("no", "yes"), 180, TRUE, c(0.75, 0.25)))

# fisher_exact: a small table with sparse cells.
gf <- sample(c("ctl", "trt"), 40, replace = TRUE)
of <- ifelse(gf == "trt", sample(c("no", "yes"), 40, TRUE, c(0.55, 0.45)),
  sample(c("no", "yes"), 40, TRUE, c(0.9, 0.1)))

# two_proportion: unequal group sizes, one group with few events.
gp <- sample(c("ctl", "trt"), 300, replace = TRUE, prob = c(0.65, 0.35))
op <- ifelse(gp == "trt", sample(c("no", "yes"), 300, TRUE, c(0.8, 0.2)),
  sample(c("no", "yes"), 300, TRUE, c(0.95, 0.05)))

# mcnemar: paired outcomes, then a pair table where one discordant count is 0.
m1 <- sample(c("no", "yes"), 150, replace = TRUE)
m2 <- ifelse(m1 == "no", sample(c("no", "yes"), 150, TRUE, c(0.7, 0.3)),
  sample(c("no", "yes"), 150, TRUE, c(0.9, 0.1)))
z1 <- sample(c("no", "yes"), 60, replace = TRUE)
z2 <- ifelse(z1 == "no", sample(c("no", "yes"), 60, TRUE, c(0.8, 0.2)), "yes")

data <- rbind(
  draw("chi_3x3", g3, o3), draw("chi_2x2", g2, o2), draw("fisher", gf, of),
  draw("two_proportion", gp, op), draw("mcnemar", m1, m2), draw("mcnemar_zero", z1, z2)
)
write.csv(data, "tests/fixtures/tables_reference.csv", row.names = FALSE, quote = FALSE)

noncentral_bounds <- function(stat, df, level) {
  alpha <- 1 - level
  upper_cdf <- function(lambda) pchisq(stat, df, ncp = lambda) - alpha / 2
  lower_cdf <- function(lambda) pchisq(stat, df, ncp = lambda) - (1 - alpha / 2)
  low <- if (lower_cdf(0) < 0) 0 else uniroot(lower_cdf, c(0, stat + 10), tol = 1e-12,
    extendInt = "downX")$root
  high <- if (upper_cdf(0) < 0) 0 else uniroot(upper_cdf, c(0, stat + 10), tol = 1e-12,
    extendInt = "downX")$root
  c(low, high)
}

chi_square <- function(d) {
  tab <- table(d$x, d$y)
  test <- chisq.test(tab, correct = FALSE)
  n <- sum(tab)
  k <- min(dim(tab)) - 1
  stat <- unname(test$statistic)
  df <- unname(test$parameter)
  v <- function(lambda) min(1, sqrt(lambda / (n * k)))
  b95 <- noncentral_bounds(stat, df, conf)
  b90 <- noncentral_bounds(stat, df, conf90)
  list(estimate = v(stat), ci_low = v(b95[1]), ci_high = v(b95[2]),
    ci90_low = v(b90[1]), ci90_high = v(b90[2]), p_value = test$p.value,
    n_used = n, min_cell = min(tab), min_expected = min(test$expected))
}

# fisher.test finds its estimate and interval with a coarse root tolerance (about 1e-4), so
# both are solved here with a tight one: the estimate is the odds ratio at which the mean of
# the noncentral hypergeometric distribution is the observed count, the interval limits are the
# odds ratios that put the observed count at the alpha / 2 tail. The p value is fisher.test's.
fisher_interval <- function(tab, level) {
  m <- sum(tab[, 1])
  n <- sum(tab[, 2])
  k <- sum(tab[2, ])
  x <- tab[2, 2]
  support <- max(0, k - m):min(k, n)
  tail_prob <- function(odds, keep) {
    w <- dhyper(support, n, m, k) * exp(log(odds) * support)
    sum((w / sum(w))[keep(support)])
  }
  alpha <- 1 - level
  low <- uniroot(function(t) tail_prob(t, function(s) s >= x) - alpha / 2, c(1e-8, 1e3),
    tol = 1e-14)$root
  high <- uniroot(function(t) tail_prob(t, function(s) s <= x) - alpha / 2, c(1e-8, 1e6),
    tol = 1e-14)$root
  log(c(low, high))
}

fisher_estimate <- function(tab) {
  m <- sum(tab[, 1])
  n <- sum(tab[, 2])
  k <- sum(tab[2, ])
  x <- tab[2, 2]
  support <- max(0, k - m):min(k, n)
  mean_count <- function(odds) {
    w <- dhyper(support, n, m, k) * exp(log(odds) * support)
    sum(support * w) / sum(w)
  }
  log(uniroot(function(t) mean_count(t) - x, c(1e-8, 1e6), tol = 1e-14)$root)
}

fisher <- function(d) {
  tab <- table(factor(d$x, c("ctl", "trt")), factor(d$y, c("no", "yes")))
  test <- fisher.test(tab, conf.level = conf)
  i95 <- fisher_interval(tab, conf)
  i90 <- fisher_interval(tab, conf90)
  list(estimate = fisher_estimate(tab), ci_low = i95[1], ci_high = i95[2],
    ci90_low = i90[1], ci90_high = i90[2], p_value = test$p.value, n_used = sum(tab),
    min_cell = min(tab))
}

wilson <- function(x, n, level) {
  z <- qnorm(1 - (1 - level) / 2)
  p <- x / n
  centre <- (p + z^2 / (2 * n)) / (1 + z^2 / n)
  half <- z * sqrt(p * (1 - p) / n + z^2 / (4 * n^2)) / (1 + z^2 / n)
  c(centre - half, centre + half)
}

newcombe <- function(x1, n1, x2, n2, level) {
  p1 <- x1 / n1
  p2 <- x2 / n2
  w1 <- wilson(x1, n1, level)
  w2 <- wilson(x2, n2, level)
  d <- p1 - p2
  c(d - sqrt((p1 - w1[1])^2 + (w2[2] - p2)^2), d + sqrt((w1[2] - p1)^2 + (p2 - w2[1])^2))
}

two_proportion <- function(d) {
  tab <- table(factor(d$x, c("ctl", "trt")), factor(d$y, c("no", "yes")))
  x_ref <- tab["ctl", "yes"]
  n_ref <- sum(tab["ctl", ])
  x_other <- tab["trt", "yes"]
  n_other <- sum(tab["trt", ])
  n95 <- newcombe(x_other, n_other, x_ref, n_ref, conf)
  n90 <- newcombe(x_other, n_other, x_ref, n_ref, conf90)
  test <- prop.test(c(x_other, x_ref), c(n_other, n_ref), correct = FALSE)
  list(estimate = x_other / n_other - x_ref / n_ref, ci_low = n95[1], ci_high = n95[2],
    ci90_low = n90[1], ci90_high = n90[2], p_value = test$p.value, n_used = sum(tab),
    min_cell = min(tab), min_expected = min(chisq.test(tab, correct = FALSE)$expected))
}

mcnemar <- function(d) {
  disc_b <- sum(d$x == "no" & d$y == "yes")
  disc_c <- sum(d$x == "yes" & d$y == "no")
  n_both <- sum(d$x == "yes" & d$y == "yes")
  n_none <- sum(d$x == "no" & d$y == "no")
  adj <- if (disc_b == 0 || disc_c == 0) 0.5 else 0
  est <- log((disc_b + adj) / (disc_c + adj))
  se <- sqrt(1 / (disc_b + adj) + 1 / (disc_c + adj))
  z95 <- qnorm(1 - (1 - conf) / 2)
  z90 <- qnorm(1 - (1 - conf90) / 2)
  list(estimate = est, ci_low = est - z95 * se, ci_high = est + z95 * se,
    ci90_low = est - z90 * se, ci90_high = est + z90 * se,
    p_value = binom.test(disc_b, disc_b + disc_c, 0.5)$p.value, n_used = nrow(d),
    min_cell = min(disc_b, disc_c, n_both, n_none), min_expected = (disc_b + disc_c) / 2)
}

by_scenario <- function(name) data[data$scenario == name, ]
expected <- list(
  chi_3x3 = chi_square(by_scenario("chi_3x3")),
  chi_2x2 = chi_square(by_scenario("chi_2x2")),
  fisher = fisher(by_scenario("fisher")),
  two_proportion = two_proportion(by_scenario("two_proportion")),
  mcnemar = mcnemar(by_scenario("mcnemar")),
  mcnemar_zero = mcnemar(by_scenario("mcnemar_zero"))
)
out <- list(
  provenance = list(r_version = R.version.string, generator_sha256 = ""),
  expected = expected
)
write(toJSON(out, auto_unbox = TRUE, digits = NA, pretty = TRUE), "tests/fixtures/tables_reference.json")
