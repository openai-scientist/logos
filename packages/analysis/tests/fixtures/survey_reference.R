# Reference values for the survey estimator of the runner registry.
#
# Generated with R 4.6.1 and the `survey` package 4.5. Run from services/runner:
#   Rscript tests/fixtures/survey_reference.R
# then record the hash of this file in the JSON (R has no sha256 in base):
#   uv run python -c "import hashlib, json, pathlib as p; f = p.Path('tests/fixtures/survey_reference.json'); d = json.loads(f.read_text()); d['provenance']['generator_sha256'] = hashlib.sha256(p.Path('tests/fixtures/survey_reference.R').read_bytes()).hexdigest(); f.write_text(json.dumps(d, indent=1) + '\n')"
#
# It writes survey_reference.csv (one seeded table: about 2000 rows, 6 strata, 10 clusters in each
# stratum with cluster numbers repeated across strata, unequal weights) and survey_reference.json
# (the spec of each scenario and the expected values). Every value comes from svyglm on
# svydesign() (and from subset() of it for domain_expected, the rows with dom = 1): the estimate, the standard error, the residual degrees of freedom, the 95% and 90%
# intervals (Student t with those degrees of freedom) and the p-value.

library(jsonlite)
library(survey)

set.seed(20261026)
conf <- 0.95
conf90 <- 0.90

n_strata <- 6
n_psu <- 10
per_cluster <- sample(20:46, n_strata * n_psu, replace = TRUE)
stratum <- rep(rep(seq_len(n_strata), each = n_psu), per_cluster)
psu <- rep(rep(seq_len(n_psu), times = n_strata), per_cluster)
cluster_id <- rep(seq_len(n_strata * n_psu), per_cluster)
n <- length(stratum)

cluster_effect <- rnorm(n_strata * n_psu, sd = 0.6)[cluster_id]
w <- round(exp(rnorm(n, mean = 0.2 * stratum, sd = 0.5)), 4)
g <- ifelse(runif(n) < 0.45, "trt", "ctl")
x <- rnorm(n) + 0.3 * cluster_effect
c1 <- rnorm(n)
c2 <- sample(c("u", "v", "w"), n, replace = TRUE)
y <- round(1 + 0.8 * (g == "trt") + 0.5 * x + 0.3 * c1 + 0.4 * (c2 == "w") + cluster_effect +
  rnorm(n, sd = 1 + 0.2 * stratum), 6)
p <- plogis(-0.6 + 0.5 * (g == "trt") + 0.4 * x + 0.3 * c1 + cluster_effect)
b <- ifelse(runif(n) < p, "yes", "no")

# A domain of about half the rows, with a quarter of the clusters holding no domain row at all. It
# is drawn after every other column, so the columns above do not change.
empty <- sample(seq_len(n_strata * n_psu), (n_strata * n_psu) %/% 4)
dom <- as.integer(runif(n) < 0.5 & !(cluster_id %in% empty))

data <- data.frame(w = w, psu = psu, stratum = stratum, g = g, x = round(x, 6), c1 = round(c1, 6),
  c2 = c2, y = y, b = b, dom = dom)
write.csv(data, "tests/fixtures/survey_reference.csv", row.names = FALSE, quote = FALSE)
data <- read.csv("tests/fixtures/survey_reference.csv", stringsAsFactors = FALSE)

specs <- list(
  mean_difference = list(family = "mean_difference", exposure = "g", outcome = "y",
    covariates = I("c1"), reference_level = "ctl", numeric = c("y", "c1")),
  two_proportion = list(family = "two_proportion", exposure = "g", outcome = "b",
    covariates = character(0), reference_level = "ctl", event_level = "yes",
    numeric = character(0)),
  linear_regression = list(family = "linear_regression", exposure = "x", outcome = "y",
    covariates = c("c1", "c2"), numeric = c("y", "x", "c1"),
    levels = list(c2 = c("u", "v", "w"))),
  logistic_regression = list(family = "logistic_regression", exposure = "x", outcome = "b",
    covariates = c("c1", "c2"), event_level = "yes", numeric = c("x", "c1"),
    levels = list(c2 = c("u", "v", "w")))
)

designs <- list(
  weight = function(d) svydesign(ids = ~1, weights = ~w, data = d),
  weight_cluster = function(d) svydesign(ids = ~psu, weights = ~w, data = d),
  weight_cluster_strata = function(d) {
    svydesign(ids = ~psu, strata = ~stratum, weights = ~w, nest = TRUE, data = d)
  }
)

# domain = TRUE fits the model on the rows of the domain with survey::subset, which keeps every
# row of the design and gives the rows outside the domain a zero score.
fit_one <- function(spec, design_name, domain = FALSE) {
  d <- data
  d$g <- factor(d$g, levels = c("ctl", "trt"))
  d$c2 <- factor(d$c2, levels = c("u", "v", "w"))
  d$b <- as.numeric(d$b == "yes")
  design <- designs[[design_name]](d)
  if (domain) design <- subset(design, dom == 1)
  rhs <- paste(c(spec$exposure, spec$covariates), collapse = " + ")
  formula <- as.formula(paste(spec$outcome, "~", rhs))
  family <- if (spec$family == "logistic_regression") quasibinomial() else gaussian()
  # A tight convergence limit, so the reference is the fitted optimum and not a stopping point.
  fit <- svyglm(formula, design = design, family = family,
    control = glm.control(epsilon = 1e-14, maxit = 100))
  table <- summary(fit)$coefficients
  term <- if (spec$exposure == "g") "gtrt" else "x"
  est <- table[term, 1]
  se <- table[term, 2]
  df <- fit$df.residual
  q <- function(level) qt(1 - (1 - level) / 2, df)
  list(estimate = est, se = se, df = df, ci_low = est - q(conf) * se, ci_high = est + q(conf) * se,
    ci90_low = est - q(conf90) * se, ci90_high = est + q(conf90) * se,
    p_value = table[term, 4], n_used = if (domain) sum(d$dom) else nrow(d))
}

expected <- list()
domain_expected <- list()
for (name in names(specs)) {
  expected[[name]] <- list()
  domain_expected[[name]] <- list()
  for (design_name in names(designs)) {
    expected[[name]][[design_name]] <- fit_one(specs[[name]], design_name)
    domain_expected[[name]][[design_name]] <- fit_one(specs[[name]], design_name, domain = TRUE)
  }
}

out <- list(
  provenance = list(r_version = R.version.string,
    survey_version = as.character(packageVersion("survey")), generator_sha256 = ""),
  specs = specs,
  expected = expected,
  domain_expected = domain_expected
)
write(toJSON(out, auto_unbox = TRUE, digits = NA, pretty = TRUE),
  "tests/fixtures/survey_reference.json")
