# Independent reference for the screening checks. Run from this directory:
#   Rscript screening_reference.R
# It writes screening_reference.json (the airquality table of base R and expected values). It never
# uses the Python code.

library(jsonlite)

args <- commandArgs(trailingOnly = FALSE)
script <- sub("^--file=", "", args[grepl("^--file=", args)])
here <- dirname(normalizePath(script))

air <- datasets::airquality

# the mask of one column depends on a number and a category; a third column is noise
set.seed(20261108L)
n <- 600
model <- data.frame(
  x = round(rnorm(n), 4),
  g = sample(c("a", "b", "c"), n, replace = TRUE),
  noise = round(rnorm(n), 4),
  y = round(rnorm(n), 4)
)
miss <- rbinom(n, 1, plogis(-1 + 1.2 * model$x + 0.9 * (model$g == "b") - 0.9 * (model$g == "c")))
model$y[miss == 1] <- NA
null <- glm(miss ~ 1, family = binomial)
joint <- glm(miss ~ x + g, data = model, family = binomial)
lr <- joint$null.deviance - joint$deviance
ranks <- rank(fitted(joint))
ones <- sum(miss)
zeros <- length(miss) - ones
rao <- function(term) {
  anova(glm(as.formula(paste("miss ~", term)), data = model, family = binomial),
        test = "Rao")[term, "Rao"]
}

# the shapes and defects of single columns
n_shape <- 2000
counts <- rnbinom(n_shape, mu = 3, size = 1.5)
inflated <- counts
inflated[runif(n_shape) < 0.3] <- 0L
latent <- rnorm(n_shape, 60, 20)
heaped <- round(rnorm(n_shape, 300, 60))
snap <- runif(n_shape) < 0.5
heaped[snap] <- 5 * round(heaped[snap] / 5)
shape <- data.frame(
  inflated = inflated,
  overdispersed = counts,
  capped = round(pmin(latent, 80), 2),
  heaped = heaped,
  plain = round(rnorm(n_shape, 300, 60)),
  event = ifelse(runif(n_shape) < 0.03, "yes", "no"),
  level = c(rep("rare", 6), sample(c("a", "b", "c"), n_shape - 6, replace = TRUE)),
  likert = sample(1:5, n_shape, replace = TRUE)
)

zero_truncated_fit <- function(x) {
  positive <- x[x > 0]
  loss <- function(theta) {
    mu <- exp(theta[1])
    size <- exp(theta[2])
    -sum(dnbinom(positive, size = size, mu = mu, log = TRUE) -
           log1p(-dnbinom(0, size = size, mu = mu)))
  }
  fit <- optim(c(log(mean(positive)), 0), loss, method = "BFGS",
               control = list(reltol = 1e-12, maxit = 2000))
  dnbinom(0, size = exp(fit$par[2]), mu = exp(fit$par[1]))
}
whipple_of <- function(x) {
  x <- x[x != 0 & x != min(x) & x != max(x)]
  5 * mean(x %% 5 == 0)
}

# columns that depend on a unit, on their place, on each other, and exposures a covariate decides
unit <- rep(sprintf("u%03d", 1:80), each = 5)
cluster <- data.frame(
  unit = unit,
  clustered = round(rep(rnorm(80), each = 5) + rnorm(400), 4),
  free = round(rnorm(400), 4),
  attribute = round(rep(rnorm(80), each = 5), 4)
)
squares <- anova(lm(clustered ~ unit, data = cluster))
msb <- squares["unit", "Mean Sq"]
msw <- squares["Residuals", "Mean Sq"]
n0 <- (400 - sum(table(unit)^2) / 400) / (80 - 1)

n_drift <- 900
size <- 300
day <- sample(0:(n_drift - 1))
drift <- data.frame(
  stable = round(rnorm(n_drift), 4),
  shifted = round(rnorm(n_drift) + c(rep(0, 450), rep(1, 450)), 4),
  sorted = round(sort(rnorm(n_drift)), 4),
  by_date = round(rnorm(n_drift) + (day >= 450), 4),
  date = format(as.Date("2020-01-01") + day)
)
ks <- suppressWarnings(ks.test(drift$shifted[1:size], drift$shifted[(n_drift - size + 1):n_drift],
                               exact = FALSE))

linear <- data.frame(a = round(rnorm(300), 4), b = round(rnorm(300), 4))
linear$near <- round(linear$a + linear$b + rnorm(300, 0, 0.05), 4)
near_r2 <- summary(lm(near ~ a + b, data = linear))$r.squared

x <- round(rnorm(800), 4)
positivity <- data.frame(
  x = x,
  strong = rbinom(800, 1, plogis(3 * x)),
  weak = rbinom(800, 1, plogis(0.1 * x))
)
chance <- fitted(glm(strong ~ x, data = positivity, family = binomial))
# preference score of Walker et al. (2013), equation 1: the logit of the chance less the logit of
# the share of the contrast over all rows
prevalence <- mean(positivity$strong)
preference <- plogis(qlogis(chance) - qlogis(prevalence))
outside <- sum(preference < 0.05 | preference > 0.95)

out <- list(
  generator = list(r = R.version.string),
  structure = list(
    cluster = list(table = as.list(cluster), icc = (msb - msw) / (msb + (n0 - 1) * msw)),
    drift = list(table = as.list(drift), size = size, ks_d = unname(ks$statistic),
                 ks_p = ks$p.value),
    linear = list(table = as.list(linear), vif = 1 / (1 - near_r2)),
    positivity = list(table = as.list(positivity), prevalence = prevalence, outside = outside,
                         share = outside / 800)
  ),
  shape = list(
    table = as.list(shape),
    inflated_zero_share = mean(shape$inflated == 0),
    inflated_expected = zero_truncated_fit(shape$inflated),
    overdispersed_expected = zero_truncated_fit(shape$overdispersed),
    ceiling_share = mean(shape$capped == max(shape$capped)),
    whipple_heaped = whipple_of(shape$heaped),
    whipple_plain = whipple_of(shape$plain),
    event_share = min(prop.table(table(shape$event))),
    rare_rows = sum(shape$level == "rare")
  ),
  airquality = as.list(air),
  value_completeness = as.list(colMeans(is.na(air))),
  temp_ozone_spearman = abs(cor(air$Temp, air$Ozone, method = "spearman", use = "complete.obs")),
  pattern_both = sum(is.na(air$Ozone) & is.na(air$Solar.R)),
  jaccard = sum(is.na(air$Ozone) & is.na(air$Solar.R)) / sum(is.na(air$Ozone) | is.na(air$Solar.R)),
  missing_model = list(
    table = as.list(model),
    rao_x = rao("x"),
    rao_g = rao("g"),
    auc = (sum(ranks[miss == 1]) - ones * (ones + 1) / 2) / (ones * zeros),
    df = joint$df.null - joint$df.residual,
    p_value = pchisq(lr, joint$df.null - joint$df.residual, lower.tail = FALSE),
    n_missing = ones
  )
)

write_json(out, file.path(here, "screening_reference.json"), auto_unbox = TRUE, digits = NA,
           na = "null", pretty = TRUE)
