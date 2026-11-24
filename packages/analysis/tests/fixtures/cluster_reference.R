# Independent reference for the regression families when the rows repeat a unit. Run from this
# directory:
#   Rscript cluster_reference.R
# It writes cluster_reference.csv (seeded data, one block per scenario) and cluster_reference.json
# (the spec of each scenario and the expected values, with the hash of this file). It never uses the
# Python code. Every value comes from an R function: lm and glm, the covariance
# sandwich::vcovCL(fit, cluster, type = "HC1") (the CR1 factor G / (G - 1) * (n - 1) / (n - k)) and
# lmtest::coeftest with df = G - 1 for the linear model and the normal reference for the logistic.

library(jsonlite)
library(sandwich)
library(lmtest)

args <- commandArgs(trailingOnly = FALSE)
script <- sub("^--file=", "", args[grepl("^--file=", args)])
here <- dirname(normalizePath(script))
seed <- 20261103L
set.seed(seed)

columns <- c("unit", "y", "x", "c1", "c2")

# Units of unequal size, each with its own level of the outcome and of the exposure.
units_of <- function(groups) {
  sizes <- sample(2:9, groups, replace = TRUE)
  rep(sprintf("u%03d", seq_len(groups)), sizes)
}

linear_block <- function(scenario, groups) {
  unit <- units_of(groups)
  n <- length(unit)
  shared <- rnorm(groups)[match(unit, unique(unit))]
  x <- 0.8 * shared + rnorm(n)
  c1 <- rnorm(n)
  c2 <- sample(c("u", "v", "w"), n, replace = TRUE)
  y <- 1 + 0.5 * x + 0.3 * c1 + 0.4 * (c2 == "w") + 1.2 * shared + rnorm(n)
  data.frame(scenario = scenario, unit = unit, y = y, x = x, c1 = c1, c2 = c2)
}

logistic_block <- function(scenario, groups) {
  unit <- units_of(groups)
  n <- length(unit)
  shared <- rnorm(groups)[match(unit, unique(unit))]
  x <- 0.8 * shared + rnorm(n)
  c1 <- rnorm(n)
  c2 <- sample(c("u", "v", "w"), n, replace = TRUE)
  p <- plogis(-0.3 + 0.6 * x + 0.4 * c1 + 0.5 * (c2 == "v") + 1.0 * shared)
  y <- ifelse(runif(n) < p, "yes", "no")
  data.frame(scenario = scenario, unit = unit, y = y, x = x, c1 = c1, c2 = c2)
}

data <- rbind(
  linear_block("linear_clustered", 45),
  linear_block("linear_few_clusters", 12),
  logistic_block("logistic_clustered", 60),
  logistic_block("logistic_few_clusters", 15)
)
write.csv(data[c("scenario", columns)], file.path(here, "cluster_reference.csv"),
          row.names = FALSE, quote = FALSE)

record <- function(fit, cluster, df) {
  vc <- vcovCL(fit, cluster = cluster, type = "HC1")
  ct <- if (is.null(df)) coeftest(fit, vcov. = vc) else coeftest(fit, vcov. = vc, df = df)
  est <- ct["x", 1]
  se <- ct["x", 2]
  quantile <- function(level) {
    if (is.null(df)) qnorm(1 - (1 - level) / 2) else qt(1 - (1 - level) / 2, df)
  }
  list(
    estimate = est, se = se, p = ct["x", 4],
    ci_low = est - quantile(0.95) * se, ci_high = est + quantile(0.95) * se,
    ci90_low = est - quantile(0.90) * se, ci90_high = est + quantile(0.90) * se,
    n = nobs(fit), clusters = length(unique(cluster)), residual_df = df
  )
}

expected <- list()
specs <- list()
for (scenario in unique(data$scenario)) {
  d <- data[data$scenario == scenario, ]
  clusters <- length(unique(d$unit))
  if (startsWith(scenario, "linear")) {
    fit <- lm(y ~ x + c1 + c2, data = d)
    expected[[scenario]] <- record(fit, d$unit, clusters - 1)
    specs[[scenario]] <- list(family = "linear_regression", outcome = "y", exposure = "x",
                              covariates = c("c1", "c2"), numeric = c("y", "x", "c1"))
  } else {
    d$event <- as.numeric(d$y == "yes")
    fit <- glm(event ~ x + c1 + c2, data = d, family = binomial())
    expected[[scenario]] <- record(fit, d$unit, NULL)
    specs[[scenario]] <- list(family = "logistic_regression", outcome = "y", exposure = "x",
                              covariates = c("c1", "c2"), numeric = c("x", "c1"),
                              event_level = "yes")
  }
}

sha <- function(path) {
  out <- tryCatch(system2("sha256sum", shQuote(path), stdout = TRUE), error = function(e) NULL)
  if (!is.null(out)) return(sub("^\\\\", "", strsplit(out, " ")[[1]][1]))
  out <- system2("certutil", c("-hashfile", shQuote(path), "SHA256"), stdout = TRUE)
  gsub(" ", "", out[2])
}

result <- list(
  provenance = list(
    generator_sha256 = sha(normalizePath(script)),
    r_version = R.version.string,
    seed = seed
  ),
  specs = specs,
  expected = expected
)
write_json(result, file.path(here, "cluster_reference.json"), auto_unbox = TRUE, digits = NA,
           pretty = TRUE)
