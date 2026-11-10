# Independent reference for the equivalence test (two one-sided tests). Run from this directory:
#   Rscript equivalence_reference.R
# It writes equivalence_reference.json. It never uses the Python code. TOSTER::tsum_TOST gives
# each case's estimate, standard error, degrees of freedom and the p value of each one-sided test;
# the equivalence p value is the larger of the two.

library(jsonlite)
library(TOSTER)

args <- commandArgs(trailingOnly = FALSE)
script <- sub("^--file=", "", args[grepl("^--file=", args)])
here <- dirname(normalizePath(script))

from_tost <- function(name, result, margin, estimate) {
  tost <- result$TOST
  list(
    name = name, estimate = estimate, se = tost$SE[2], df = tost$df[2], margin = margin,
    p_lower = tost$p.value[2], p_upper = tost$p.value[3],
    p_equivalence = max(tost$p.value[2], tost$p.value[3])
  )
}

welch <- function(name, m1, s1, n1, m2, s2, n2, margin) {
  r <- tsum_TOST(m1 = m1, sd1 = s1, n1 = n1, m2 = m2, sd2 = s2, n2 = n2, eqb = margin,
                 alpha = 0.05, var.equal = FALSE)
  from_tost(name, r, margin, m1 - m2)
}
single <- function(name, m, s, n, margin) {
  r <- tsum_TOST(m1 = m, sd1 = s, n1 = n, eqb = margin, alpha = 0.05)
  from_tost(name, r, margin, m)
}

cases <- list(
  welch("welch_centred", 0.50, 1.2, 30, 0.42, 1.1, 40, 0.5),
  welch("welch_near_margin", 1.30, 2.0, 120, 0.85, 1.7, 150, 0.5),
  welch("welch_outside", 2.00, 1.0, 60, 0.90, 1.1, 55, 0.5),
  welch("welch_large", 0.08, 1.0, 5000, 0.0, 1.0, 5000, 0.1),
  welch("welch_small_groups", 0.10, 0.9, 12, 0.00, 1.3, 9, 0.8),
  single("single_inside", 0.04, 0.5, 200, 0.2),
  single("single_at_margin", 0.20, 0.5, 80, 0.2),
  single("single_negative", -0.15, 0.7, 45, 0.3)
)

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
    toster_version = as.character(packageVersion("TOSTER"))
  ),
  cases = cases
)
write_json(result, file.path(here, "equivalence_reference.json"), auto_unbox = TRUE, digits = NA,
           pretty = TRUE)
