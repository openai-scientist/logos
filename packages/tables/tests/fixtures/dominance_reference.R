# Reference values for the general dominance weights of logos_tables.dominance.
#
# Generated with R 4.6.1 and `domir` 1.3.0 (general dominance of the R squared of lm, equal to the
# LMG share of Gromping 2007). Run from packages/tables:
#   Rscript tests/fixtures/dominance_reference.R
# then record the hash of this file in the JSON (R has no sha256 in base):
#   uv run python -c "import hashlib, json, pathlib as p; f = p.Path('tests/fixtures/dominance_reference.json'); d = json.loads(f.read_text()); d['provenance']['generator_sha256'] = hashlib.sha256(p.Path('tests/fixtures/dominance_reference.R').read_bytes()).hexdigest(); f.write_text(json.dumps(d, indent=1) + '\n')"
#
# It writes dominance_reference.csv (seeded data, one block of rows per scenario) and
# dominance_reference.json (the blocks of each scenario and the weights of domir). It never uses
# the Python code. A categorical column is a factor, so lm builds its dummies.

library(jsonlite)
library(domir)

set.seed(20261105)

make_correlated <- function(n, k, rho) {
  shared <- rnorm(n)
  sapply(seq_len(k), function(i) sqrt(rho) * shared + sqrt(1 - rho) * rnorm(n))
}

# Scenario 1: four blocks of numeric columns, correlated inside and across blocks.
n1 <- 400
x <- make_correlated(n1, 6, 0.4)
d1 <- data.frame(x1 = x[, 1], x2 = x[, 2], x3 = x[, 3], x4 = x[, 4], x5 = x[, 5], x6 = x[, 6])
d1$y <- 1 + 0.8 * d1$x1 + 0.3 * d1$x2 + 0.5 * d1$x3 - 0.4 * d1$x5 + rnorm(n1)
blocks1 <- list(A = c("x1", "x2"), B = c("x3"), C = c("x4", "x5"), D = c("x6"))

# Scenario 2: a block that is one categorical column with four levels, two numeric blocks.
n2 <- 300
z <- rnorm(n2)
g <- sample(c("n", "e", "s", "w"), n2, replace = TRUE)
d2 <- data.frame(g = g, p = z + rnorm(n2), q = rnorm(n2))
d2$y <- 2 + c(n = 0, e = 0.6, s = -0.4, w = 1.0)[g] + 0.7 * d2$p + 0.2 * d2$q + rnorm(n2)
blocks2 <- list(Region = c("g"), P = c("p"), Q = c("q"))

# Scenario 3: eight single-column blocks, the most the operation takes.
n3 <- 500
x <- make_correlated(n3, 8, 0.3)
d3 <- as.data.frame(x)
names(d3) <- paste0("v", 1:8)
d3$y <- as.vector(x %*% c(0.5, 0.0, 0.3, 0.1, 0.0, 0.7, 0.2, 0.0)) + rnorm(n3)
blocks3 <- setNames(as.list(paste0("v", 1:8)), paste0("B", 1:8))

scenarios <- list(
  list(name = "four_blocks", data = d1, blocks = blocks1),
  list(name = "categorical_block", data = d2, blocks = blocks2),
  list(name = "eight_blocks", data = d3, blocks = blocks3)
)

rows <- list()
out <- list()
for (s in scenarios) {
  d <- s$data
  sets <- lapply(s$blocks, function(cols) as.formula(paste("~", paste(cols, collapse = " + "))))
  r <- domir(reformulate(unlist(s$blocks), "y"), function(formula, ...) summary(lm(formula, ...))[["r.squared"]],
             data = d, .set = sets)
  weights <- as.list(r$General_Dominance)
  # a block of one column is named by its column in the result unless it is in .set
  stopifnot(setequal(names(weights), names(s$blocks)))
  full_cols <- unlist(s$blocks)
  full <- summary(lm(reformulate(full_cols, "y"), data = d))$r.squared
  rows[[s$name]] <- cbind(scenario = s$name, d)
  out[[s$name]] <- list(
    blocks = s$blocks, outcome = "y", weights = weights, r2 = full
  )
}

# One table of rows per scenario, columns unioned; missing columns stay empty.
all_cols <- unique(unlist(lapply(rows, names)))
csv <- do.call(rbind, lapply(rows, function(r) {
  for (m in setdiff(all_cols, names(r))) r[[m]] <- NA
  r[all_cols]
}))
write.csv(csv, "tests/fixtures/dominance_reference.csv", row.names = FALSE, na = "")

record <- list(
  provenance = list(
    r_version = R.version.string, domir_version = as.character(packageVersion("domir"))
  ),
  scenarios = out
)
write(toJSON(record, auto_unbox = TRUE, digits = NA, pretty = TRUE),
      "tests/fixtures/dominance_reference.json")
