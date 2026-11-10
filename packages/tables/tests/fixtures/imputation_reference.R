# Reference values for the missing-data sensitivity analysis of logos_tables.imputation.
#
# Generated with R 4.6.1, `mice` 3.19.0 (multiple imputation, delta adjustment through `post`,
# pooling with `pool.scalar`) and `sandwich` (HC3 covariance). Run from packages/tables:
#   Rscript tests/fixtures/imputation_reference.R
# then record the hash of this file in the JSON (R has no sha256 in base):
#   uv run python -c "import hashlib, json, pathlib as p; f = p.Path('tests/fixtures/imputation_reference.json'); d = json.loads(f.read_text()); d['provenance']['generator_sha256'] = hashlib.sha256(p.Path('tests/fixtures/imputation_reference.R').read_bytes()).hexdigest(); f.write_text(json.dumps(d, indent=1) + '\n')"
#
# It writes three files.
#   imputation_data.csv       one seeded table (300 rows): a binary exposure e, a numeric covariate
#                             x1 (10% missing completely at random) and an outcome y that is
#                             missing at random given e and x1 (about 25% missing).
#   imputation_completed.csv  five tables completed by mice::mice (pmm), as `imp` 1..5, with
#                             `y_missing` marking the rows whose outcome was imputed.
#   imputation_reference.json
#     exact:  for each delta (a multiple of the standard deviation of the observed outcome) the
#             outcome of the imputed rows of the five completed tables is shifted, lm(y ~ e + x1)
#             is fitted on each with the HC3 covariance, and the coefficient of e is pooled with
#             mice::pool.scalar. These numbers depend only on the completed tables, so the Python
#             shift and pooling must reproduce them to rounding.
#     monte_carlo: for each delta, mice with m = 200 imputations (maxit = 10, method pmm) where the
#             imputed values of y are shifted by delta * sd(observed y) through `post`, fitted and
#             pooled the same way. The pooled value, total variance, between-imputation variance,
#             degrees of freedom and number of imputations are kept: two imputation
#             implementations differ by Monte Carlo error, which the between-imputation variance
#             measures.

library(jsonlite)
library(mice)
library(sandwich)

set.seed(20261102)
n <- 300
e <- rbinom(n, 1, 0.5)
x1 <- rnorm(n)
y <- 1 + 0.5 * e + 0.4 * x1 + rnorm(n)
y[runif(n) < plogis(-1.5 + 0.8 * x1 + 0.8 * e)] <- NA
x1[runif(n) < 0.10] <- NA
data <- data.frame(y = y, e = e, x1 = x1)
write.csv(data, "tests/fixtures/imputation_data.csv", row.names = FALSE, na = "")

y_missing <- is.na(data$y)
sd_obs <- sd(data$y, na.rm = TRUE)
deltas <- c(0, -0.5, 0.5, 1)

pooled <- function(fits) {
  q <- sapply(fits, function(f) coef(f)["e"])
  u <- sapply(fits, function(f) vcovHC(f, type = "HC3")["e", "e"])
  p <- pool.scalar(q, u, n = nobs(fits[[1]]), k = length(coef(fits[[1]])))
  list(
    value = unname(p$qbar), variance = unname(p$t), between = unname(p$b),
    df = unname(p$df), fmi = unname(p$fmi), m = length(fits)
  )
}

# Exact part: five completed tables.
imp5 <- mice(data, m = 5, maxit = 5, method = "pmm", seed = 20261103, printFlag = FALSE)
completed <- complete(imp5, "long")
completed$y_missing <- rep(y_missing, 5)
write.csv(completed[, c(".imp", "y", "e", "x1", "y_missing")], "tests/fixtures/imputation_completed.csv", row.names = FALSE)
exact <- lapply(deltas, function(d) {
  fits <- lapply(1:5, function(i) {
    table <- completed[completed$.imp == i, ]
    table$y[table$y_missing] <- table$y[table$y_missing] + d * sd_obs
    lm(y ~ e + x1, data = table)
  })
  c(list(delta = d), pooled(fits))
})

# Monte Carlo part: mice with the shift applied to the imputed outcome through `post`.
monte_carlo <- lapply(deltas, function(d) {
  post <- make.post(data)
  post["y"] <- sprintf("imp[[j]][, i] <- imp[[j]][, i] + %.17g", d * sd_obs)
  imp <- mice(data, m = 200, maxit = 10, method = "pmm", post = post, seed = 20261104, printFlag = FALSE)
  fits <- lapply(1:200, function(i) lm(y ~ e + x1, data = complete(imp, i)))
  c(list(delta = d), pooled(fits))
})

complete_case <- {
  fit <- lm(y ~ e + x1, data = data)
  list(
    value = unname(coef(fit)["e"]), variance = unname(vcovHC(fit, type = "HC3")["e", "e"]),
    df = fit$df.residual
  )
}

out <- list(
  provenance = list(
    r_version = R.version.string,
    mice_version = as.character(packageVersion("mice")),
    sandwich_version = as.character(packageVersion("sandwich"))
  ),
  sd_observed = sd_obs,
  deltas = deltas,
  exact = exact,
  monte_carlo = monte_carlo,
  complete_case = complete_case
)
write(toJSON(out, auto_unbox = TRUE, digits = NA, pretty = TRUE), "tests/fixtures/imputation_reference.json")
