# Independent reference for the E-value for unmeasured confounding. Run from this directory:
#   Rscript confounding_evalue_reference.R
# It writes confounding_evalue_reference.json. It never uses the Python code. The EValue package
# (VanderWeele and Ding) gives each case's E-value for the point estimate and for the confidence
# limit closer to the null; a limit on the far side of the estimate is NA and is written as null.

library(jsonlite)
library(EValue)

# Each case: measure, estimate, lower, upper, rare (the measure name carries the rare/common choice).
cases_in <- list(
  list("rr", 1.5, 1.2, 2.0, NA), list("rr", 2.8, 1.9, 4.1, NA), list("rr", 1.1, 0.9, 1.35, NA),
  list("rr", 0.6, 0.45, 0.8, NA), list("rr", 0.9, 0.7, 1.15, NA), list("rr", 3.5, 2.6, 4.7, NA),
  list("rr", 0.25, 0.15, 0.42, NA), list("rr", 1.02, 1.01, 1.03, NA), list("rr", 5.0, 1.4, 17.8, NA),
  list("rr", 0.8, 0.65, 0.98, NA), list("rr", 1.0, 0.8, 1.25, NA), list("rr", 1.7, 0.95, 3.0, NA),
  list("or_rare", 1.5, 1.2, 1.9, TRUE), list("or_rare", 2.2, 1.4, 3.5, TRUE),
  list("or_rare", 0.7, 0.5, 0.98, TRUE), list("or_rare", 0.5, 0.3, 0.83, TRUE),
  list("or_rare", 1.2, 0.85, 1.7, TRUE), list("or_rare", 0.95, 0.7, 1.3, TRUE),
  list("or_rare", 4.0, 2.5, 6.4, TRUE), list("or_rare", 1.05, 1.01, 1.09, TRUE),
  list("or_rare", 0.3, 0.12, 0.75, TRUE), list("or_rare", 8.0, 3.1, 20.6, TRUE),
  list("or_common", 1.5, 1.2, 1.9, FALSE), list("or_common", 2.2, 1.4, 3.5, FALSE),
  list("or_common", 0.7, 0.5, 0.98, FALSE), list("or_common", 0.5, 0.3, 0.83, FALSE),
  list("or_common", 1.2, 0.85, 1.7, FALSE), list("or_common", 0.95, 0.7, 1.3, FALSE),
  list("or_common", 4.0, 2.5, 6.4, FALSE), list("or_common", 1.05, 1.01, 1.09, FALSE),
  list("or_common", 0.3, 0.12, 0.75, FALSE), list("or_common", 8.0, 3.1, 20.6, FALSE),
  list("hr_rare", 1.5, 1.2, 1.9, TRUE), list("hr_rare", 2.5, 1.6, 3.9, TRUE),
  list("hr_rare", 0.65, 0.5, 0.85, TRUE), list("hr_rare", 0.4, 0.22, 0.73, TRUE),
  list("hr_rare", 1.1, 0.8, 1.5, TRUE), list("hr_rare", 0.92, 0.7, 1.2, TRUE),
  list("hr_rare", 3.2, 2.2, 4.6, TRUE), list("hr_rare", 1.03, 1.0, 1.06, TRUE),
  list("hr_rare", 0.2, 0.08, 0.5, TRUE), list("hr_rare", 6.0, 2.4, 15.0, TRUE),
  list("hr_common", 1.5, 1.2, 1.9, FALSE), list("hr_common", 2.5, 1.6, 3.9, FALSE),
  list("hr_common", 0.65, 0.5, 0.85, FALSE), list("hr_common", 0.4, 0.22, 0.73, FALSE),
  list("hr_common", 1.1, 0.8, 1.5, FALSE), list("hr_common", 0.92, 0.7, 1.2, FALSE),
  list("hr_common", 3.2, 2.2, 4.6, FALSE), list("hr_common", 1.03, 1.0, 1.06, FALSE),
  list("hr_common", 0.2, 0.08, 0.5, FALSE), list("hr_common", 6.0, 2.4, 15.0, FALSE),
  # smd: estimate and interval of a standardized mean difference; the E-value takes the standard
  # error, taken here from the interval as (upper - lower) / (2 * 1.96).
  list("smd", 0.3, 0.1, 0.5, NA), list("smd", 0.8, 0.55, 1.05, NA),
  list("smd", -0.4, -0.65, -0.15, NA), list("smd", -0.2, -0.45, 0.05, NA),
  list("smd", 0.1, -0.05, 0.25, NA), list("smd", 1.2, 0.9, 1.5, NA),
  list("smd", -1.0, -1.4, -0.6, NA), list("smd", 0.05, 0.01, 0.09, NA),
  list("smd", 0.5, 0.02, 0.98, NA), list("smd", -0.6, -0.9, -0.3, NA)
)

nullable <- function(x) unname(x)  # an NA is written as null

run_case <- function(spec) {
  measure <- spec[[1]]
  est <- spec[[2]]
  lo <- spec[[3]]
  hi <- spec[[4]]
  se <- if (measure == "smd") (hi - lo) / (2 * 1.96) else NA_real_
  r <- switch(measure,
    rr = evalues.RR(est, lo, hi),
    or_rare = evalues.OR(est, lo, hi, rare = TRUE),
    or_common = evalues.OR(est, lo, hi, rare = FALSE),
    hr_rare = evalues.HR(est, lo, hi, rare = TRUE),
    hr_common = evalues.HR(est, lo, hi, rare = FALSE),
    smd = evalues.MD(est, se = se)
  )
  e <- r["E-values", ]
  list(
    name = sprintf("%s_%s", measure, sub("-", "m", format(est))),
    measure = measure, estimate = est, lower = lo, upper = hi, se = se,
    # For smd the package rebuilds the interval from the standard error: rr_lower and rr_upper
    # are the risk-ratio limits it used.
    rr_lower = nullable(r["RR", "lower"]), rr_upper = nullable(r["RR", "upper"]),
    e_point = unname(e["point"]), e_lower = nullable(e["lower"]), e_upper = nullable(e["upper"])
  )
}

cases <- lapply(cases_in, run_case)

sha <- function(path) {
  out <- tryCatch(system2("sha256sum", shQuote(path), stdout = TRUE), error = function(e) NULL)
  if (!is.null(out)) return(sub("^\\\\", "", strsplit(out, " ")[[1]][1]))
  out <- system2("certutil", c("-hashfile", shQuote(path), "SHA256"), stdout = TRUE)
  gsub(" ", "", out[2])
}

args <- commandArgs(trailingOnly = FALSE)
script <- sub("^--file=", "", args[grepl("^--file=", args)])
here <- dirname(normalizePath(script))

result <- list(
  provenance = list(
    generator_sha256 = sha(normalizePath(script)),
    r_version = R.version.string,
    evalue_version = as.character(packageVersion("EValue"))
  ),
  cases = cases
)
write_json(result, file.path(here, "confounding_evalue_reference.json"), auto_unbox = TRUE,
           digits = NA, pretty = TRUE, na = "null")
