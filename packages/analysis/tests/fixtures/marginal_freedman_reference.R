# Independent reference for the average marginal effect of a logistic regression and for the
# Freedman-Lane permutation test of a linear regression. Run from this directory:
#   Rscript marginal_freedman_reference.R
# It writes marginal_freedman_reference.csv (seeded data, one block per scenario) and
# marginal_freedman_reference.json (the spec of each scenario and the expected values, with the hash
# of this file). It never uses the Python code, and it uses base R only: the packages
# marginaleffects and permuco are not installed here, so the average over the rows and its
# delta-method gradient (central differences) are written out, and the Freedman-Lane statistics come
# from lm() refitted on the permuted outcome of the reduced model for fixed permutation orders.

library(jsonlite)

args <- commandArgs(trailingOnly = FALSE)
script <- sub("^--file=", "", args[grepl("^--file=", args)])
here <- dirname(normalizePath(script))
seed <- 20261106L
set.seed(seed)

columns <- c("y", "x", "g", "c1", "c2")

logistic_block <- function(scenario, n) {
  x <- rnorm(n)
  g <- sample(c("a", "b"), n, replace = TRUE)
  c1 <- rnorm(n)
  c2 <- sample(c("u", "v", "w"), n, replace = TRUE)
  p <- plogis(-0.4 + 0.7 * x + 0.9 * (g == "b") + 0.5 * c1 + 0.6 * (c2 == "v"))
  y <- ifelse(runif(n) < p, "yes", "no")
  data.frame(scenario = scenario, y = y, x = x, g = g, c1 = c1, c2 = c2)
}

linear_block <- function(scenario, n) {
  c1 <- rnorm(n)
  c2 <- sample(c("u", "v", "w"), n, replace = TRUE)
  x <- 0.5 * c1 + rnorm(n)
  y <- 1 + 0.3 * x + 0.8 * c1 + 0.4 * (c2 == "w") + rexp(n) - 1
  data.frame(scenario = scenario, y = as.character(y), x = x, g = "a", c1 = c1, c2 = c2)
}

data <- rbind(
  logistic_block("ame_numeric", 400),
  logistic_block("ame_factor", 400),
  logistic_block("ame_zero_one", 300),
  linear_block("freedman_lane", 60)
)
data$x[data$scenario == "ame_zero_one"] <- as.numeric(
  data$g[data$scenario == "ame_zero_one"] == "b"
)
write.csv(data[c("scenario", columns)], file.path(here, "marginal_freedman_reference.csv"),
          row.names = FALSE, quote = FALSE)

# The average marginal effect and its delta-method standard error. ``contrast`` gives, for a
# coefficient vector, the model matrix at the exposure's two values (difference) or the matrix itself.
ame <- function(fit, d, term, kind) {
  mm <- function(data) model.matrix(delete.response(terms(fit)), data)
  beta0 <- coef(fit)
  value <- function(beta) {
    if (kind == "difference") {
      hi <- mm(transform_exposure(d, 1)); lo <- mm(transform_exposure(d, 0))
      mean(plogis(hi %*% beta) - plogis(lo %*% beta))
    } else {
      p <- plogis(mm(d) %*% beta)
      beta[term] * mean(p * (1 - p))
    }
  }
  est <- value(beta0)
  step <- 1e-6
  grad <- sapply(seq_along(beta0), function(j) {
    up <- beta0; down <- beta0
    up[j] <- up[j] + step; down[j] <- down[j] - step
    (value(up) - value(down)) / (2 * step)
  })
  se <- sqrt(as.numeric(t(grad) %*% vcov(fit) %*% grad))
  q <- qnorm(0.975)
  list(estimate = est, se = se, p = 2 * pnorm(-abs(est / se)),
       ci_low = est - q * se, ci_high = est + q * se, n = nobs(fit))
}

expected <- list()
specs <- list()
transform_exposure <- NULL
for (scenario in c("ame_numeric", "ame_factor", "ame_zero_one")) {
  d <- data[data$scenario == scenario, ]
  d$event <- as.numeric(d$y == "yes")
  if (scenario == "ame_factor") {
    d$g <- factor(d$g, levels = c("a", "b"))
    transform_exposure <- function(data, value) { data$g <- factor(c("a", "b")[value + 1],
      levels = c("a", "b"))[rep(1, nrow(data))]; data }
    fit <- glm(event ~ g + c1 + c2, data = d, family = binomial())
    expected[[scenario]] <- ame(fit, d, "gb", "difference")
    specs[[scenario]] <- list(family = "logistic_regression", outcome = "y", exposure = "g",
                              reference_level = "a", covariates = c("c1", "c2"),
                              numeric = c("c1"), event_level = "yes", kind = "difference")
  } else if (scenario == "ame_zero_one") {
    transform_exposure <- function(data, value) { data$x <- value; data }
    fit <- glm(event ~ x + c1 + c2, data = d, family = binomial())
    expected[[scenario]] <- ame(fit, d, "x", "difference")
    specs[[scenario]] <- list(family = "logistic_regression", outcome = "y", exposure = "x",
                              covariates = c("c1", "c2"), numeric = c("x", "c1"),
                              event_level = "yes", kind = "difference")
  } else {
    fit <- glm(event ~ x + c1 + c2, data = d, family = binomial())
    expected[[scenario]] <- ame(fit, d, "x", "derivative")
    specs[[scenario]] <- list(family = "logistic_regression", outcome = "y", exposure = "x",
                              covariates = c("c1", "c2"), numeric = c("x", "c1"),
                              event_level = "yes", kind = "derivative")
  }
}

# Freedman-Lane: fixed permutation orders (0-based) of the residuals of the reduced model.
d <- data[data$scenario == "freedman_lane", ]
d$y <- as.numeric(d$y)
k <- 199
orders <- t(replicate(k, sample.int(nrow(d)) - 1L))
reduced <- lm(y ~ c1 + c2, data = d)
t_of <- function(y) {
  d$ystar <- y
  summary(lm(ystar ~ x + c1 + c2, data = d))$coefficients["x", "t value"]
}
t_observed <- t_of(d$y)
t_permuted <- apply(orders, 1, function(o) t_of(fitted(reduced) + resid(reduced)[o + 1L]))
all_t <- c(t_observed, t_permuted)
expected[["freedman_lane"]] <- list(
  t = t_observed, t_permuted = t_permuted,
  p = sum(abs(all_t) >= abs(t_observed) * (1 - 1e-12)) / length(all_t),
  orders = orders, n = nrow(d)
)
specs[["freedman_lane"]] <- list(family = "linear_regression", outcome = "y", exposure = "x",
                                 covariates = c("c1", "c2"), numeric = c("y", "x", "c1"))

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
write_json(result, file.path(here, "marginal_freedman_reference.json"), auto_unbox = TRUE,
           digits = NA, pretty = TRUE, matrix = "rowmajor")
