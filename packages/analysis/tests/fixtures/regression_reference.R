# Reference values for the regression families of the runner registry.
#
# Run from services/runner:
#   Rscript tests/fixtures/regression_reference.R
# then record the hash of this file in the JSON (R has no sha256 in base):
#   uv run python -c "import hashlib, json, pathlib as p; f = p.Path('tests/fixtures/regression_reference.json'); d = json.loads(f.read_text()); d['provenance']['generator_sha256'] = hashlib.sha256(p.Path('tests/fixtures/regression_reference.R').read_bytes()).hexdigest(); f.write_text(json.dumps(d, indent=1) + '\n')"
#
# It writes regression_reference.csv (seeded data, one block per scenario) and
# regression_reference.json (the spec of each scenario and the expected values). Every value
# comes from an R function: lm with sandwich HC3 and lmtest (linear), glm (logistic), MASS::polr
# (ordinal), nnet::multinom (multinomial), lmtest::bptest (heteroscedasticity). The variance
# inflation factor is written out by hand (1 / (1 - R^2) of each predictor on the others).

library(jsonlite)
library(sandwich)
library(lmtest)
library(MASS)
library(nnet)

`%||%` <- function(a, b) if (is.null(a)) b else a

set.seed(20261025)
conf <- 0.95
conf90 <- 0.90

columns <- c("y", "x", "c1", "c2", "c3")
block <- function(scenario, ...) {
  d <- data.frame(...)
  for (absent in setdiff(columns, names(d))) d[[absent]] <- NA
  cbind(scenario = scenario, d[columns])
}

pick <- function(n, levels, prob = NULL) sample(levels, n, replace = TRUE, prob = prob)

# linear: a numeric exposure with noise that grows with it, a binary exposure, a near-duplicate
# covariate.
n <- 220
x <- rnorm(n); c1 <- rnorm(n); c2 <- pick(n, c("u", "v", "w"))
y <- 1 + 0.5 * x + 0.3 * c1 + 0.4 * (c2 == "w") + rnorm(n, sd = 0.4 + abs(x))
linear_numeric <- block("linear_numeric", y = y, x = x, c1 = c1, c2 = c2)

x <- pick(150, c("ctl", "trt"))
y <- 2 + 0.8 * (x == "trt") + rnorm(150)
linear_binary <- block("linear_binary", y = y, x = x)

x <- rnorm(120); c1 <- x + rnorm(120, sd = 0.05)
y <- 0.7 * x + rnorm(120)
linear_collinear <- block("linear_collinear", y = y, x = x, c1 = c1)

# logistic: numeric exposure with covariates, binary exposure, and a perfectly separated outcome.
n <- 300
x <- rnorm(n); c1 <- rnorm(n); c2 <- pick(n, c("u", "v", "w"))
p <- plogis(-0.4 + 0.9 * x + 0.5 * c1 + 0.6 * (c2 == "v"))
y <- ifelse(runif(n) < p, "yes", "no")
logistic_numeric <- block("logistic_numeric", y = y, x = x, c1 = c1, c2 = c2)

x <- pick(240, c("ctl", "trt"))
y <- ifelse(runif(240) < ifelse(x == "trt", 0.45, 0.25), "yes", "no")
logistic_binary <- block("logistic_binary", y = y, x = x)

x <- rnorm(60)
logistic_separation <- block("logistic_separation", y = ifelse(x > 0, "yes", "no"), x = x)

# ordinal: four ordered levels whose card order differs from the alphabetical order.
ordinal_levels <- c("low", "mid", "high", "top")
latent_to_level <- function(latent) {
  as.character(cut(latent, c(-Inf, -0.8, 0.4, 1.4, Inf), labels = ordinal_levels))
}
n <- 280
x <- rnorm(n); c1 <- rnorm(n); c2 <- pick(n, c("u", "v", "w"))
latent <- 0.8 * x + 0.4 * c1 + 0.5 * (c2 == "w") + rlogis(n)
ordinal_numeric <- block("ordinal_numeric", y = latent_to_level(latent), x = x, c1 = c1, c2 = c2)

x <- pick(200, c("ctl", "trt"))
latent <- 0.9 * (x == "trt") + rlogis(200)
ordinal_binary <- block("ordinal_binary", y = latent_to_level(latent), x = x)

# multinomial: an unordered outcome with three categories.
draw3 <- function(score_b, score_c) {
  prob <- cbind(1, exp(score_b), exp(score_c))
  prob <- prob / rowSums(prob)
  c("a", "b", "c")[apply(prob, 1, function(r) sample(3, 1, prob = r))]
}
n <- 300
x <- rnorm(n); c1 <- rnorm(n)
multinomial_numeric <- block("multinomial_numeric",
  y = draw3(0.8 * x + 0.2 * c1, -0.5 * x + 0.4 * c1), x = x, c1 = c1)

x <- pick(270, c("g1", "g2", "g3"))
multinomial_categorical <- block("multinomial_categorical",
  y = draw3(0.9 * (x == "g2"), -0.7 * (x == "g3")), x = x)

data <- rbind(linear_numeric, linear_binary, linear_collinear, logistic_numeric, logistic_binary,
  logistic_separation, ordinal_numeric, ordinal_binary, multinomial_numeric,
  multinomial_categorical)
write.csv(data, "tests/fixtures/regression_reference.csv", row.names = FALSE, quote = FALSE,
  na = "")

# The scenarios as the registry sees them: variables, numeric columns and the card's level order.
specs <- list(
  linear_numeric = list(family = "linear_regression", exposure = "x", outcome = "y",
    covariates = c("c1", "c2"), numeric = c("y", "x", "c1"), levels = list(c2 = c("u", "v", "w"))),
  linear_binary = list(family = "linear_regression", exposure = "x", outcome = "y",
    covariates = character(0), numeric = I("y"), reference_level = "ctl"),
  linear_collinear = list(family = "linear_regression", exposure = "x", outcome = "y",
    covariates = I("c1"), numeric = c("y", "x", "c1")),
  logistic_numeric = list(family = "logistic_regression", exposure = "x", outcome = "y",
    covariates = c("c1", "c2"), numeric = c("x", "c1"), event_level = "yes",
    levels = list(c2 = c("u", "v", "w"))),
  logistic_binary = list(family = "logistic_regression", exposure = "x", outcome = "y",
    covariates = character(0), numeric = character(0), reference_level = "ctl",
    event_level = "yes"),
  logistic_separation = list(family = "logistic_regression", exposure = "x", outcome = "y",
    covariates = character(0), numeric = I("x"), event_level = "yes"),
  ordinal_numeric = list(family = "ordinal_regression", exposure = "x", outcome = "y",
    covariates = c("c1", "c2"), numeric = c("x", "c1"),
    levels = list(y = ordinal_levels, c2 = c("u", "v", "w"))),
  ordinal_binary = list(family = "ordinal_regression", exposure = "x", outcome = "y",
    covariates = character(0), numeric = character(0), reference_level = "ctl",
    levels = list(y = ordinal_levels)),
  multinomial_numeric = list(family = "multinomial_regression", exposure = "x", outcome = "y",
    covariates = I("c1"), numeric = c("x", "c1")),
  multinomial_categorical = list(family = "multinomial_regression", exposure = "x",
    outcome = "y", covariates = character(0), numeric = character(0),
    levels = list(x = c("g1", "g2", "g3")))
)

# The complete-case frame of a scenario, categorical columns as factors in card order.
used <- function(name) {
  spec <- specs[[name]]
  d <- data[data$scenario == name, c(spec$outcome, spec$exposure, spec$covariates), drop = FALSE]
  for (column in colnames(d)) {
    if (column %in% spec$numeric) {
      d[[column]] <- as.numeric(d[[column]])
      next
    }
    d[[column]] <- factor(d[[column]], levels = spec$levels[[column]] %||% sort(unique(d[[column]])))
  }
  d
}

# Put the reference level first, so the coefficient is "other minus reference".
with_reference <- function(d, spec) {
  if (!is.null(spec$reference_level)) {
    other <- setdiff(levels(d$x), spec$reference_level)
    d$x <- factor(as.character(d$x), levels = c(spec$reference_level, other))
  }
  d
}

# The largest variance inflation factor over the predictors, or NULL with a single predictor.
max_vif <- function(model) {
  m <- model.matrix(model)[, -1, drop = FALSE]
  if (ncol(m) < 2) return(NULL)
  max(sapply(seq_len(ncol(m)), function(j) {
    1 / (1 - summary(lm(m[, j] ~ m[, -j, drop = FALSE]))$r.squared)
  }))
}

intervals <- function(estimate, se, df = NULL) {
  q <- function(level) if (is.null(df)) qnorm(1 - (1 - level) / 2) else qt(1 - (1 - level) / 2, df)
  list(estimate = estimate, ci_low = estimate - q(conf) * se, ci_high = estimate + q(conf) * se,
    ci90_low = estimate - q(conf90) * se, ci90_high = estimate + q(conf90) * se)
}

exposure_term <- function(term_names) term_names[startsWith(term_names, "x")][1]

linear <- function(name) {
  d <- with_reference(used(name), specs[[name]])
  fit <- lm(y ~ ., data = d)
  robust <- vcovHC(fit, type = "HC3")
  term <- exposure_term(names(coef(fit)))
  diagnostics <- list(heteroscedasticity = unname(bptest(fit)$p.value))
  diagnostics$vif <- max_vif(fit)
  c(intervals(coef(fit)[[term]], sqrt(diag(robust))[[term]], fit$df.residual),
    list(p_value = coeftest(fit, vcov. = robust)[term, 4], n_used = nrow(d),
      residual_df = fit$df.residual, diagnostics = diagnostics))
}

logistic <- function(name) {
  spec <- specs[[name]]
  d <- with_reference(used(name), spec)
  d$y <- as.integer(d$y == spec$event_level)
  fit <- suppressWarnings(glm(y ~ ., data = d, family = binomial))
  table <- summary(fit)$coefficients
  diagnostics <- list(max_se = max(table[, 2]))
  diagnostics$vif <- max_vif(fit)
  if (name == "logistic_separation") {
    # No finite estimate exists: only the diagnostic and the row count are recorded.
    return(list(n_used = nrow(d), diagnostics = diagnostics))
  }
  term <- exposure_term(rownames(table))
  c(intervals(table[term, 1], table[term, 2]),
    list(p_value = table[term, 4], n_used = nrow(d), diagnostics = diagnostics))
}

ordinal <- function(name) {
  spec <- specs[[name]]
  d <- with_reference(used(name), spec)
  d$y <- factor(as.character(d$y), levels = spec$levels$y, ordered = TRUE)
  fit <- polr(y ~ ., data = d, Hess = TRUE, method = "logistic",
    control = list(maxit = 1000, reltol = 1e-14))
  table <- summary(fit)$coefficients
  term <- exposure_term(rownames(table))
  diagnostics <- list()
  diagnostics$vif <- max_vif(lm(as.integer(y) ~ ., data = d))
  c(intervals(table[term, 1], table[term, 2]),
    list(p_value = 2 * pnorm(-abs(table[term, 3])), n_used = nrow(d), diagnostics = diagnostics))
}

multinomial <- function(name) {
  spec <- specs[[name]]
  d <- used(name)
  fit <- function(formula) {
    multinom(formula, data = d, trace = FALSE, maxit = 5000, reltol = 1e-14)
  }
  full <- fit(y ~ .)
  rest <- if (length(spec$covariates) > 0) fit(reformulate(spec$covariates, "y")) else fit(y ~ 1)
  statistic <- rest$deviance - full$deviance
  list(estimate = statistic, ci_low = statistic, ci_high = statistic, ci90_low = statistic,
    ci90_high = statistic,
    p_value = pchisq(statistic, full$edf - rest$edf, lower.tail = FALSE),
    n_used = nrow(d), diagnostics = list(vif = max_vif(lm(as.integer(y) ~ ., data = d))))
}

runners <- list(linear_regression = linear, logistic_regression = logistic,
  ordinal_regression = ordinal, multinomial_regression = multinomial)
expected <- list()
for (name in names(specs)) expected[[name]] <- runners[[specs[[name]]$family]](name)

out <- list(
  provenance = list(r_version = R.version.string, generator_sha256 = ""),
  specs = specs,
  expected = expected
)
write(toJSON(out, auto_unbox = TRUE, digits = NA, pretty = TRUE),
  "tests/fixtures/regression_reference.json")
