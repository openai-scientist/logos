# Reference values for a logistic regression whose categorical covariate has a level that holds
# one outcome level (quasi-complete separation on a nuisance coefficient).
#
# Run with base R only, from packages/analysis/tests/fixtures:
#   Rscript separation_level_reference.R
# It writes separation_level_reference.csv (seeded data, one block per scenario) and
# separation_level_expected.csv (the exposure coefficient of glm, its Wald interval and p).
#
# The coefficient of such a level has no finite value; the maximum likelihood estimate of every
# other coefficient is the glm fit on the other rows ("subset"). glm on all rows stops near that
# limit ("all"); both are written, so a test can show that the subset fit is the value glm
# approaches.

set.seed(20261117)

scenario_block <- function(name, d) cbind(scenario = name, d)

draw <- function(n) {
  x <- rnorm(n)
  c1 <- rnorm(n)
  c2 <- sample(c("u", "v", "z"), n, replace = TRUE)
  data.frame(x = x, c1 = c1, c2 = c2, c3 = sample(c("p", "r"), n, replace = TRUE))
}

outcome <- function(d) {
  p <- plogis(-0.3 + 0.8 * d$x + 0.4 * d$c1 + 0.5 * (d$c2 == "v"))
  ifelse(runif(nrow(d)) < p, "yes", "no")
}

# a level of c2 whose 20 rows all hold "no"
d <- draw(300)
d$y <- outcome(d)
d$c2[1:20] <- "w"
d$y[1:20] <- "no"
level_all_no <- d

# the first (reference) level of c2 holds "yes" only
d <- draw(300)
d$y <- outcome(d)
d$y[d$c2 == "u"] <- "yes"
reference_all_yes <- d

# a chain: once the rows of c2 = w are out, the level q of c3 holds "yes" only
d <- draw(300)
d$y <- outcome(d)
d$c2[1:20] <- "w"
d$y[1:20] <- "no"
d$c3[1:5] <- "q"
d$c3[21:28] <- "q"
d$y[21:28] <- "yes"
chain <- d

blocks <- list(level_all_no = level_all_no, reference_all_yes = reference_all_yes, chain = chain)
levels_of <- list(c2 = c("u", "v", "w", "z"), c3 = c("p", "q", "r"))
dropped <- list(
  level_all_no = function(d) d$c2 == "w",
  reference_all_yes = function(d) d$c2 == "u",
  chain = function(d) d$c2 == "w" | d$c3 == "q"
)

fit <- function(d) {
  d$y <- as.integer(d$y == "yes")
  d$c2 <- droplevels(factor(d$c2, levels = levels_of$c2))
  d$c3 <- droplevels(factor(d$c3, levels = levels_of$c3))
  # a tight tolerance: glm reads the standard errors off the weights of its last iteration
  control <- glm.control(epsilon = 1e-14, maxit = 100)
  m <- suppressWarnings(glm(y ~ x + c1 + c2 + c3, data = d, family = binomial, control = control))
  row <- summary(m)$coefficients["x", ]
  z <- qnorm(0.975)
  z90 <- qnorm(0.95)
  data.frame(
    estimate = row[[1]], se = row[[2]], p_value = row[[4]],
    ci_low = row[[1]] - z * row[[2]], ci_high = row[[1]] + z * row[[2]],
    ci90_low = row[[1]] - z90 * row[[2]], ci90_high = row[[1]] + z90 * row[[2]],
    n_used = nrow(d), converged = m$converged
  )
}

data <- do.call(rbind, lapply(names(blocks), function(name) scenario_block(name, blocks[[name]])))
write.csv(data, "separation_level_reference.csv", row.names = FALSE)

expected <- do.call(rbind, lapply(names(blocks), function(name) {
  d <- blocks[[name]]
  rbind(
    cbind(scenario = name, fit = "subset", fit(d[!dropped[[name]](d), ])),
    cbind(scenario = name, fit = "all", fit(d))
  )
}))
expected$r_version <- R.version.string
write.csv(expected, "separation_level_expected.csv", row.names = FALSE)
