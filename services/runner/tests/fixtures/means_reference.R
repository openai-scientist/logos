# Independent reference for the means families. Run from this directory:
#   Rscript means_reference.R
# It writes means_reference.csv (seeded data) and means_reference.json (expected values).
# It never uses the Python code. Base R has no function for the A12 interval (Hanley-McNeil)
# or the eta-squared interval (noncentral F inversion); both are written out by hand below.

library(jsonlite)

args <- commandArgs(trailingOnly = FALSE)
script <- sub("^--file=", "", args[grepl("^--file=", args)])
here <- dirname(normalizePath(script))
seed <- 20261025L
set.seed(seed)

n <- 150
g2 <- sample(c("a", "b"), n, replace = TRUE, prob = c(0.4, 0.6))
g3 <- sample(c("low", "mid", "high"), n, replace = TRUE, prob = c(0.3, 0.3, 0.4))
shift3 <- c(low = 0, mid = 0.4, high = 0.9)[g3]
y <- round(10 + 1.5 * (g2 == "b") + 5 * shift3 + rnorm(n, 0, 2), 4)
r <- pmin(7, pmax(1, round(4 + 0.9 * (g2 == "b") + 1.2 * shift3 + rnorm(n, 0, 1.6))))
x <- round(rnorm(n, 50, 10), 4)
w <- round(0.5 * x + rnorm(n, 0, 8), 4)
s <- pmin(9, pmax(1, round(5 + 0.08 * (x - 50) + rnorm(n, 0, 1.5))))
data <- data.frame(g2 = g2, g3 = g3, y = y, r = r, x = x, w = w, s = s)
write.csv(data, file.path(here, "means_reference.csv"), row.names = FALSE, quote = FALSE)
data <- read.csv(file.path(here, "means_reference.csv"), stringsAsFactors = FALSE)

record <- function(value, lo, hi, lo90, hi90, p, n_used, ...) {
  c(list(value = value, ci_low = lo, ci_high = hi, ci90_low = lo90, ci90_high = hi90,
         p_value = p, n_used = n_used), list(...))
}

# mean_difference: Welch t, other level (b) minus reference level (a).
yb <- data$y[data$g2 == "b"]
ya <- data$y[data$g2 == "a"]
t95 <- t.test(yb, ya, conf.level = 0.95)
t90 <- t.test(yb, ya, conf.level = 0.90)
mean_difference <- record(unname(t95$estimate[1] - t95$estimate[2]), t95$conf.int[1],
                          t95$conf.int[2], t90$conf.int[1], t90$conf.int[2], t95$p.value, n)

# rank_difference: A12 - 0.5 with the Hanley-McNeil interval (hand-written), Mann-Whitney p.
a12_case <- function(other, ref, outcome_values) {
  n1 <- length(other)
  n2 <- length(ref)
  ranks <- rank(c(other, ref))
  a <- (sum(ranks[seq_len(n1)]) - n1 * (n1 + 1) / 2) / (n1 * n2)
  q1 <- a / (2 - a)
  q2 <- 2 * a^2 / (1 + a)
  se <- sqrt((a * (1 - a) + (n1 - 1) * (q1 - a^2) + (n2 - 1) * (q2 - a^2)) / (n1 * n2))
  ci <- function(level) {
    z <- qnorm(1 - (1 - level) / 2)
    pmin(0.5, pmax(-0.5, a - 0.5 + c(-1, 1) * z * se))
  }
  p <- wilcox.test(other, ref, exact = FALSE, correct = TRUE)$p.value
  record(a - 0.5, ci(0.95)[1], ci(0.95)[2], ci(0.90)[1], ci(0.90)[2], p, n1 + n2)
}
rank_difference <- a12_case(data$r[data$g2 == "b"], data$r[data$g2 == "a"])

# anova: eta squared, noncentral F inversion (hand-written), F test.
eta_interval <- function(f, df1, df2, total, level) {
  tail <- (1 - level) / 2
  hi_for <- function(q) {
    hi <- 10
    while (pf(f, df1, df2, ncp = hi) > q && hi < 1e7) hi <- hi * 2
    hi
  }
  lam <- function(q) {
    if (pf(f, df1, df2) < q) return(0)
    uniroot(function(l) pf(f, df1, df2, ncp = l) - q, c(0, hi_for(q)), tol = 1e-12)$root
  }
  lo <- lam(1 - tail)
  up <- lam(tail)
  c(lo / (lo + total), up / (up + total))
}
fit <- aov(y ~ factor(g3), data = data)
tab <- summary(fit)[[1]]
ssb <- tab[1, "Sum Sq"]
ssw <- tab[2, "Sum Sq"]
f_value <- tab[1, "F value"]
anova <- record(ssb / (ssb + ssw), eta_interval(f_value, 2, n - 3, n, 0.95)[1],
                eta_interval(f_value, 2, n - 3, n, 0.95)[2],
                eta_interval(f_value, 2, n - 3, n, 0.90)[1],
                eta_interval(f_value, 2, n - 3, n, 0.90)[2], tab[1, "Pr(>F)"], n)

# kruskal: epsilon squared = H / (N - 1); the p comes from kruskal.test. The percentile
# interval uses this script's own seeded bootstrap, so it matches the runner's only roughly.
kw <- kruskal.test(r ~ factor(g3), data = data)
set.seed(seed)
boot <- numeric(0)
for (b in 1:2000) {
  idx <- sample.int(n, n, replace = TRUE)
  if (length(unique(data$g3[idx])) < 2 || length(unique(data$r[idx])) < 2) next
  h <- kruskal.test(data$r[idx], factor(data$g3[idx]))$statistic
  boot <- c(boot, unname(h) / (n - 1))
}
kruskal <- record(unname(kw$statistic) / (n - 1),
                  unname(quantile(boot, 0.025)), unname(quantile(boot, 0.975)),
                  unname(quantile(boot, 0.05)), unname(quantile(boot, 0.95)),
                  kw$p.value, n)

# pearson: r, Fisher z interval, t test.
c95 <- cor.test(data$x, data$w, conf.level = 0.95)
c90 <- cor.test(data$x, data$w, conf.level = 0.90)
pearson <- record(unname(c95$estimate), c95$conf.int[1], c95$conf.int[2], c90$conf.int[1],
                  c90$conf.int[2], c95$p.value, n)

# spearman: rho, Fisher z interval (hand-written), t approximation without correction.
rho <- cor(data$x, data$s, method = "spearman")
sp <- cor.test(data$x, data$s, method = "spearman", exact = FALSE, continuity = FALSE)
z_ci <- function(level) {
  tanh(atanh(rho) + c(-1, 1) * qnorm(1 - (1 - level) / 2) / sqrt(n - 3))
}
spearman <- record(rho, z_ci(0.95)[1], z_ci(0.95)[2], z_ci(0.90)[1], z_ci(0.90)[2],
                   sp$p.value, n)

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
  cases = list(
    mean_difference = mean_difference, rank_difference = rank_difference, anova = anova,
    kruskal = kruskal, pearson = pearson, spearman = spearman
  )
)
write_json(result, file.path(here, "means_reference.json"), auto_unbox = TRUE, digits = NA,
           pretty = TRUE)
