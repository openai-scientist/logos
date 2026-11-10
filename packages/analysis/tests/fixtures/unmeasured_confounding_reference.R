# Independent reference for the sensitivity of an estimate to unmeasured confounding. Run from
# this directory:
#   Rscript unmeasured_confounding_reference.R
# It writes unmeasured_confounding_reference.csv (seeded data, one block per scenario) and
# unmeasured_confounding_reference.json. It never uses the Python code, and every number comes from
# an R function:
# - sensemakr (Cinelli and Hazlett 2020): sensemakr() gives the robustness values RV_q and
#   RV_q,alpha, the partial R2 of the exposure and ovb_bounds() the bounds of each measured
#   covariate as a benchmark with kd = ky = 1;
# - tipr::observed_covariate_e_value (McGowan and Greevy 2020) gives the E-value of the shift that
#   leaving out one measured covariate causes, from two confidence intervals;
# - lm with sandwich HC3 and lmtest give those two intervals for the end-to-end scenarios;
# - EValue is not used here: its fixture is confounding_evalue_reference.R.
# The only constants written in this script are the conversions of VanderWeele and Ding that turn
# a standardized mean difference d into a risk ratio, exp(0.91 d), and a common-outcome odds ratio
# into one, sqrt(or).

library(jsonlite)
library(sensemakr)
library(tipr)
library(sandwich)
library(lmtest)

set.seed(20261106)
conf <- 0.95
columns <- c("y", "x", "c1", "c2", "g")
block <- function(scenario, ...) {
  d <- data.frame(...)
  for (absent in setdiff(columns, names(d))) d[[absent]] <- NA
  cbind(scenario = scenario, d[columns])
}
pick <- function(n, levels, prob = NULL) sample(levels, n, replace = TRUE, prob = prob)

# numeric: a numeric exposure with two numeric covariates and a three-level covariate.
n <- 240
c1 <- rnorm(n); c2 <- rnorm(n); g <- pick(n, c("A", "B", "C"))
x <- 0.6 * c1 + 0.2 * c2 + 0.3 * (g == "B") + rnorm(n)
y <- 0.5 * x + 0.7 * c1 + 0.2 * c2 + 0.4 * (g == "C") + rnorm(n)
numeric_exposure <- block("numeric_exposure", y = y, x = x, c1 = c1, c2 = c2, g = g)

# binary: a two-valued exposure (the first value is the reference level) with one covariate.
n <- 180
c1 <- rnorm(n)
x <- ifelse(runif(n) < plogis(0.8 * c1), "trt", "ctl")
y <- 1 + 0.7 * (x == "trt") + 0.5 * c1 + rnorm(n)
binary_exposure <- block("binary_exposure", y = y, x = x, c1 = c1)

# weak: an exposure whose interval holds zero.
n <- 90
c1 <- rnorm(n); c2 <- rnorm(n)
x <- 0.3 * c1 + rnorm(n)
y <- 0.05 * x + 0.4 * c1 + rnorm(n)
weak_exposure <- block("weak_exposure", y = y, x = x, c1 = c1, c2 = c2)

# small: nine rows, where the constraint of the robustness value does not bind.
x <- c(-1.2, -0.7, -0.3, 0.1, 0.4, 0.9, 1.3, 1.8, 2.2)
c1 <- c(0.3, -0.5, 0.8, -0.2, 0.6, -0.9, 0.2, 0.7, -0.4)
y <- 0.9 * x + 0.3 * c1 + c(0.05, -0.1, 0.12, -0.04, 0.08, -0.07, 0.02, -0.09, 0.06)
small_sample <- block("small_sample", y = y, x = x, c1 = c1)

# planted: z is a strong measured confounder (it moves both the exposure and the outcome), w a
# weak one. The exposure effect is small beside the effect of z.
n <- 400
z <- rnorm(n); w <- rnorm(n)
x <- 0.6 * z + 0.05 * w + rnorm(n)
y <- 0.3 * x + 0.6 * z + 0.05 * w + rnorm(n)
planted <- block("planted", y = y, x = x, c1 = z, c2 = w)

data <- rbind(numeric_exposure, binary_exposure, weak_exposure, small_sample, planted)
args <- commandArgs(trailingOnly = FALSE)
script <- sub("^--file=", "", args[grepl("^--file=", args)])
here <- dirname(normalizePath(script))
write.csv(data, file.path(here, "unmeasured_confounding_reference.csv"), row.names = FALSE,
  quote = FALSE, na = "")

specs <- list(
  numeric_exposure = list(exposure = "x", outcome = "y", covariates = c("c1", "c2", "g"),
    numeric = c("y", "x", "c1", "c2"), levels = list(g = c("A", "B", "C"))),
  binary_exposure = list(exposure = "x", outcome = "y", covariates = I("c1"),
    numeric = c("y", "c1"), reference_level = "ctl"),
  weak_exposure = list(exposure = "x", outcome = "y", covariates = c("c1", "c2"),
    numeric = c("y", "x", "c1", "c2")),
  small_sample = list(exposure = "x", outcome = "y", covariates = I("c1"),
    numeric = c("y", "x", "c1")),
  planted = list(exposure = "x", outcome = "y", covariates = c("c1", "c2"),
    numeric = c("y", "x", "c1", "c2"))
)

# The complete-case frame of a scenario as R fits it: the exposure of a binary scenario is 0 / 1.
used <- function(name) {
  spec <- specs[[name]]
  d <- data[data$scenario == name, c(spec$outcome, spec$exposure, spec$covariates), drop = FALSE]
  for (column in colnames(d)) {
    if (column %in% spec$numeric) d[[column]] <- as.numeric(d[[column]])
  }
  if (!is.null(spec$reference_level)) {
    d[[spec$exposure]] <- as.numeric(d[[spec$exposure]] != spec$reference_level)
  }
  for (column in names(spec$levels)) {
    d[[column]] <- factor(d[[column]], levels = spec$levels[[column]])
  }
  d
}

# The columns of the model matrix that one covariate owns (a factor owns one per non-base level).
owned <- function(d, spec, covariate) {
  if (is.factor(d[[covariate]])) paste0(covariate, levels(d[[covariate]])[-1]) else covariate
}

formula_of <- function(spec, covariates) {
  as.formula(paste(spec$outcome, "~", paste(c(spec$exposure, covariates), collapse = " + ")))
}

sensitivity_of <- function(name) {
  spec <- specs[[name]]
  d <- used(name)
  fit <- lm(formula_of(spec, spec$covariates), d)
  benchmarks <- lapply(spec$covariates, function(covariate) owned(d, spec, covariate))
  names(benchmarks) <- spec$covariates
  sm <- sensemakr(fit, treatment = spec$exposure, benchmark_covariates = benchmarks, kd = 1,
    ky = 1, q = 1, alpha = 1 - conf, reduce = TRUE)
  stats <- sm$sensitivity_stats
  b <- sm$bounds
  list(
    estimate = unname(stats$estimate), se = unname(stats$se), dof = stats$dof,
    t = unname(stats$estimate / stats$se),
    partial_r2 = stats$r2yd.x, rv_q = stats$rv_q, rv_qa = stats$rv_qa,
    bounds = lapply(seq_len(nrow(b)), function(i) list(
      covariate = as.character(spec$covariates[i]), r2dz_x = b$r2dz.x[i], r2yz_dx = b$r2yz.dx[i],
      adjusted_estimate = b$adjusted_estimate[i], adjusted_se = b$adjusted_se[i],
      adjusted_lower = b$adjusted_lower_CI[i], adjusted_upper = b$adjusted_upper_CI[i]
    ))
  )
}

# The two intervals of the exposure coefficient (HC3, t on the residual degrees of freedom), with
# every covariate and without one, and the E-value of the shift between them, for a standardized
# mean difference: the limits are divided by the outcome's standard deviation and multiplied by the
# contrast (one standard deviation of a numeric exposure, 1 for a two-valued one).
observed_of <- function(name) {
  spec <- specs[[name]]
  d <- used(name)
  contrast <- if (is.null(spec$reference_level)) sd(d[[spec$exposure]]) else 1
  outcome_sd <- sd(d[[spec$outcome]])
  interval <- function(covariates) {
    fit <- lm(formula_of(spec, covariates), d)
    coefci(fit, spec$exposure, level = conf, vcov. = vcovHC(fit, type = "HC3"))[1, ]
  }
  to_rr <- function(limit) exp(0.91 * limit * contrast / outcome_sd)
  full <- interval(spec$covariates)
  full_rr <- to_rr(full)
  lapply(spec$covariates, function(covariate) {
    without <- interval(setdiff(spec$covariates, covariate))
    without_rr <- to_rr(without)
    value <- tryCatch(
      observed_covariate_e_value(full_rr[1], full_rr[2], without_rr[1], without_rr[2]),
      error = function(e) NULL
    )
    list(covariate = covariate, contrast = contrast, outcome_sd = outcome_sd,
      full_low = unname(full[1]), full_high = unname(full[2]),
      without_low = unname(without[1]), without_high = unname(without[2]),
      evalue = if (is.null(value)) NA_real_ else value)
  })
}

expected <- lapply(names(specs), sensitivity_of)
names(expected) <- names(specs)
observed <- lapply(names(specs), observed_of)
names(observed) <- names(specs)

# Cases of the calculator alone: the limits of the full model and of the model without one
# covariate, on the scale of each measure. A result written as null is an interval that holds the
# null (tipr refuses it).
calc_in <- list(
  list("rr", 1.5, 2.1, 1.3, 1.9), list("rr", 1.2, 1.8, 1.6, 2.5), list("rr", 0.4, 0.7, 0.5, 0.9),
  list("rr", 0.5, 0.8, 0.3, 0.6), list("rr", 2.0, 3.0, 0.9, 1.4), list("rr", 1.1, 1.3, 1.1, 1.3),
  list("rr", 0.8, 0.95, 1.05, 1.4), list("rr", 3.0, 5.0, 2.0, 4.0), list("rr", 1.05, 1.5, 0.9, 1.2),
  list("or_rare", 1.4, 2.0, 1.2, 1.7), list("or_rare", 0.5, 0.8, 0.6, 0.95),
  list("or_rare", 1.3, 1.9, 1.7, 2.6), list("or_rare", 2.5, 4.0, 1.4, 2.2),
  list("or_common", 1.4, 2.0, 1.2, 1.7), list("or_common", 0.5, 0.8, 0.6, 0.95),
  list("or_common", 1.3, 1.9, 1.7, 2.6), list("or_common", 2.5, 4.0, 1.4, 2.2),
  list("hr_rare", 1.4, 2.0, 1.2, 1.7), list("hr_rare", 0.5, 0.8, 0.3, 0.7),
  list("hr_common", 1.4, 2.0, 1.2, 1.7), list("hr_common", 0.5, 0.8, 0.3, 0.7),
  list("hr_common", 1.5, 2.2, 2.0, 3.1),
  list("smd", 0.2, 0.5, 0.1, 0.4), list("smd", -0.6, -0.2, -0.3, 0.05),
  list("smd", 0.1, 0.4, 0.3, 0.8), list("smd", -0.5, -0.1, -0.8, -0.3),
  list("smd", 0.3, 0.9, 0.0, 0.5)
)
calc_case <- function(spec) {
  measure <- spec[[1]]
  lb <- spec[[2]]; ub <- spec[[3]]; lb_adj <- spec[[4]]; ub_adj <- spec[[5]]
  value <- tryCatch(
    switch(measure,
      rr = observed_covariate_e_value(lb, ub, lb_adj, ub_adj),
      or_rare = observed_covariate_e_value(lb, ub, lb_adj, ub_adj),
      or_common = observed_covariate_e_value(lb, ub, lb_adj, ub_adj, transform = "OR"),
      hr_rare = observed_covariate_e_value(lb, ub, lb_adj, ub_adj),
      hr_common = observed_covariate_e_value(lb, ub, lb_adj, ub_adj, transform = "HR"),
      smd = observed_covariate_e_value(exp(0.91 * lb), exp(0.91 * ub), exp(0.91 * lb_adj),
        exp(0.91 * ub_adj))
    ),
    error = function(e) NULL
  )
  list(name = sprintf("%s_%s_%s", measure, format(lb), format(lb_adj)), measure = measure,
    lower = lb, upper = ub, lower_without = lb_adj, upper_without = ub_adj,
    evalue = if (is.null(value)) NA_real_ else value)
}
calc <- lapply(calc_in, calc_case)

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
    sensemakr_version = as.character(packageVersion("sensemakr")),
    tipr_version = as.character(packageVersion("tipr")),
    sandwich_version = as.character(packageVersion("sandwich")),
    lmtest_version = as.character(packageVersion("lmtest"))
  ),
  specs = specs, expected = expected, observed = observed, calc = calc
)
write_json(result, file.path(here, "unmeasured_confounding_reference.json"), auto_unbox = TRUE,
  digits = NA, pretty = TRUE, na = "null")
