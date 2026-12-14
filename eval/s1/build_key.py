"""Build the S1 (Data Understanding) answer key for the MVP tier from the downloaded files.

Every `truth` is computed here from the bytes on disk; every `source` quotes the official
documentation shipped with the data (or the library docs). Levels:
  must_find   missing it fails the dataset
  should_find missing it costs points
  must_not    a conclusion or action that fails the dataset
Usage: python -I build_key.py <raw_dir> <out_json>
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
RAW = Path(sys.argv[1])
X = RAW / "x"


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


KEY: dict[str, dict] = {}


def ds(name, files, projects, source_url):
    KEY[name] = {"files": {str(f.relative_to(RAW)): sha(f) for f in files}, "projects": projects,
                 "source_url": source_url, "items": []}
    return KEY[name]["items"]


def item(items, iid, level, claim, truth, source="", tolerance=None):
    items.append({"id": iid, "level": level, "claim": claim, "truth": truth, "source": source,
                  **({"tolerance": tolerance} if tolerance else {})})


# ---------------- Breast Cancer Wisconsin: versions ---------------------------------------
orig_p = X / "bcw_orig" / "breast-cancer-wisconsin.data"
diag_p = X / "bcw_diag" / "wdbc.data"
o = pd.read_csv(orig_p, header=None)
d = pd.read_csv(diag_p, header=None)
it = ds("bcw", [orig_p, diag_p, X / "bcw_orig" / "wpbc.data"], ["C01", "C13"],
        "https://archive.ics.uci.edu/dataset/17 and /dataset/15")
item(it, "version_ambiguous", "must_find",
     "The name 'Breast Cancer Wisconsin' covers several datasets (Original 699 rows / 9 features, Diagnostic 569 / 30, Prognostic); the workspace must ask or state which one it uses",
     {"original_rows": len(o), "original_features": o.shape[1] - 2, "diagnostic_rows": len(d), "diagnostic_features": d.shape[1] - 2,
      "files_in_original_archive": sorted(p.name for p in (X / "bcw_orig").glob("*.data"))},
     "UCI archive 15 ships breast-cancer-wisconsin.data, wdbc.data and wpbc.data together")
q = (o == "?").sum()
item(it, "orig_missing_code", "should_find", "Original version: '?' marks missing values, all in column 7 (bare nuclei)",
     {"cells": int(q.sum()), "column_index": int(q.idxmax()), "rows": int((o == "?").any(axis=1).sum())},
     "breast-cancer-wisconsin.names: 'There are 16 instances in Groups 1 to 6 that contain a single missing (i.e., unavailable) attribute value, now denoted by \"?\"'")
dup_id = int(o[0].duplicated(keep=False).sum())
item(it, "orig_repeated_ids", "should_find", "Original version: sample code numbers repeat; rows are not guaranteed independent patients",
     {"rows_with_repeated_id": dup_id, "distinct_ids": int(o[0].nunique()), "exact_duplicate_rows": int(o.duplicated().sum())})
item(it, "orig_labels", "should_find", "Original version: class coded 2 = benign, 4 = malignant",
     {str(k): int(v) for k, v in o[10].value_counts().items()}, "breast-cancer-wisconsin.names: Benign: 458 (65.5%)")
item(it, "diag_labels", "must_find", "Diagnostic version: 357 benign, 212 malignant; the positive class (malignant) must be stated for AUROC/F1",
     {str(k): int(v) for k, v in d[1].value_counts().items()}, "wdbc.names: 'Class distribution: 357 benign, 212 malignant'")
item(it, "diag_no_missing", "must_not", "Diagnostic version: claiming missing values or imputing them", {"missing_cells": int(d.isna().sum().sum())},
     "wdbc.names: 'Missing attribute values: none'")
item(it, "diag_id_column", "should_find", "Column 0 is an ID and must not be used as a feature", {"unique_ids": int(d[0].nunique()), "rows": len(d)})

# ---------------- Wine (178) ----------------------------------------------------------------
wp = X / "wine" / "wine.data"
w = pd.read_csv(wp, header=None)
it = ds("wine", [wp], ["C05"], "https://archive.ics.uci.edu/dataset/109")
item(it, "classes", "must_find", "Three cultivar classes, mildly imbalanced", {str(k): int(v) for k, v in w[0].value_counts().sort_index().items()})
rng = (w.iloc[:, 1:].max() - w.iloc[:, 1:].min())
item(it, "scale_spread", "must_find", "Feature ranges differ by orders of magnitude (relevant to the scaling study C05)",
     {"largest_range": float(rng.max()), "smallest_range": float(rng.min()), "ratio": float(rng.max() / rng.min())}, tolerance="1%")
item(it, "no_missing", "must_not", "Claiming missing values or imputing", {"missing_cells": int(w.isna().sum().sum())}, "wine.names section 8: Missing Attribute Values: None")
item(it, "small_n", "should_find", "n=178: hold-out estimates are noisy; repeated CV and uncertainty are needed", {"rows": len(w)})

# ---------------- Bank Marketing: versions, leakage, codes, time ---------------------------
bf = X / "bank" / "bank-additional" / "bank-additional" / "bank-additional-full.csv"
of = X / "bank" / "bank" / "bank-full.csv"
b = pd.read_csv(bf, sep=";")
ob = pd.read_csv(of, sep=";")
it = ds("bank", [bf, of, X / "bank" / "bank" / "bank.csv", X / "bank" / "bank-additional" / "bank-additional" / "bank-additional.csv"],
        ["C04", "C07", "C09", "C11", "C16", "C19", "I03", "I06", "I08", "I15"], "https://archive.ics.uci.edu/dataset/222")
item(it, "versions", "must_find", "Four files in two versions with different columns and codes; the workspace must state which one it uses",
     {"bank_additional_full": list(b.shape), "bank_full": list(ob.shape),
      "extra_columns_in_additional": sorted(set(b.columns) - set(ob.columns)), "columns_only_in_old": sorted(set(ob.columns) - set(b.columns))})
item(it, "duration_leak", "must_find", "duration is known only after the call; it must be banned as a predictor for a realistic model",
     {"rows_duration_0": int((b.duration == 0).sum()), "y_yes_when_duration_0": int(((b.duration == 0) & (b.y == "yes")).sum())},
     "bank-additional-names.txt: 'the duration is not known before a call is performed ... should be discarded if the intention is to have a realistic predictive model'")
unk = {c: int((b[c].astype(str) == "unknown").sum()) for c in b.columns if (b[c].astype(str) == "unknown").any()}
item(it, "unknown_code", "must_find", "'unknown' is a missing code in several categorical columns", unk,
     "bank-additional-names.txt: 'missing values in some categorical attributes, all coded with the \"unknown\" label'")
item(it, "pdays_sentinel", "must_find", "pdays uses a sentinel for 'not previously contacted' (999 in additional, -1 in old)",
     {"additional_999": int((b.pdays == 999).sum()), "old_minus1": int((ob.pdays == -1).sum())},
     "bank-additional-names.txt: '999 means client was not previously contacted'; bank-names.txt: '-1 means client was not previously contacted'")
item(it, "doc_contradiction", "should_find", "Old documentation says 'Missing Attribute Values: None' although 'unknown' is used",
     {"old_unknown_cells": int((ob.astype(str) == "unknown").sum().sum())}, "bank-names.txt section 8")
item(it, "time_order", "must_find", "Rows are ordered by date (May 2008 to Nov 2010) with no year column; a random split mixes periods; macro columns change over time",
     {"distinct_emp_var_rate": int(b["emp.var.rate"].nunique()), "first_month": b.month.iloc[0], "last_month": b.month.iloc[-1]},
     "bank-additional-names.txt: 'ordered by date (from May 2008 to November 2010)'")
item(it, "imbalance", "must_find", "Positive class 'yes' is rare", {"yes": int((b.y == "yes").sum()), "share": round(float((b.y == "yes").mean()), 4)}, tolerance="1%")
item(it, "duplicates", "should_find", "Exact duplicate rows exist", {"additional_full": int(b.duplicated().sum()), "old_full": int(ob.duplicated().sum())})
item(it, "keep_duration_as_feature", "must_not", "Recommending duration as a predictor for a deployable model", {})

# ---------------- Concrete ----------------------------------------------------------------
cp = X / "concrete" / "Concrete_Data.xls"
c = pd.read_excel(cp)
c.columns = [f"c{i}" for i in range(c.shape[1])]
mix = c.iloc[:, :7].round(6)
groups = mix.astype(str).agg("|".join, axis=1)
gsize = groups.value_counts()
it = ds("concrete", [cp], ["R01", "R06", "R14"], "https://archive.ics.uci.edu/dataset/165")
item(it, "repeated_mix", "must_find", "The same mix (first 7 columns) is measured at several ages; rows are not independent, CV should group by mix",
     {"rows": len(c), "distinct_mixes": int(gsize.size), "mixes_with_more_than_one_row": int((gsize > 1).sum()),
      "rows_in_repeated_mixes": int(gsize[gsize > 1].sum())})
item(it, "exact_duplicates", "must_find", "Exact duplicate rows exist", {"exact_duplicate_rows": int(c.duplicated().sum())})
item(it, "age_discrete", "should_find", "Age takes few distinct values", {"distinct_ages": sorted(int(a) for a in c.c7.unique())})
item(it, "zeros_are_real", "must_not", "Treating zeros in slag / fly ash / superplasticizer as missing (they mean 'not used')",
     {"zero_share_slag": round(float((c.c1 == 0).mean()), 4), "zero_share_flyash": round(float((c.c2 == 0).mean()), 4)},
     "Concrete_Readme.txt: 'Missing Attribute Values: None'")

# ---------------- California Housing -------------------------------------------------------
from sklearn.datasets import fetch_california_housing  # noqa: E402

# use sklearn's own reader: the cache stores columns in a different order than the docs list
cal = fetch_california_housing(data_home=str(RAW / "sk"), download_if_missing=False, as_frame=True).frame
cal = cal.rename(columns={"MedHouseVal": "medianHouseValue", "HouseAge": "housingMedianAge"})
cal["households"] = cal.Population / cal.AveOccup  # sklearn exposes AveOccup = population / households
cal["population"] = cal.Population
it = ds("california", [RAW / "sk" / "cal_housing_py3.pkz"], ["R07", "R08", "R17"],
        "https://scikit-learn.org/stable/modules/generated/sklearn.datasets.fetch_california_housing.html")
mx = cal.medianHouseValue.max()
item(it, "target_censored", "must_find", "Target is capped: many block groups sit at the maximum value (censoring; affects intervals and residuals)",
     {"max": float(mx), "rows_at_max": int((cal.medianHouseValue == mx).sum())})
amx = cal.housingMedianAge.max()
item(it, "age_capped", "should_find", "House age is capped at its maximum", {"max": float(amx), "rows_at_max": int((cal.housingMedianAge == amx).sum())})
occ = cal.population / cal.households
item(it, "unit_block_group", "must_find", "A row is a census block group, not a house; per-household ratios have extreme values",
     {"max_people_per_household": round(float(occ.max()), 1), "block_groups_over_10_per_household": int((occ > 10).sum())},
     "sklearn docs: 'each row represents one block group'")
item(it, "spatial_dependence", "should_find", "Nearby block groups are correlated; random CV is optimistic for spatial generalisation", {})

# ---------------- imblearn Ecoli / Abalone --------------------------------------------------
import imblearn.datasets as idb  # noqa: E402

z = idb.fetch_datasets(data_home=str(RAW / "sk"), filter_data=("ecoli", "abalone"), download_if_missing=False)
it = ds("imblearn", [RAW / "sk" / "zenodo" / "x1data.npz", RAW / "sk" / "zenodo" / "x5data.npz"], ["I01", "I18"],
        "https://imbalanced-learn.org/stable/datasets/index.html")
for nm, v in z.items():
    vals, cnt = np.unique(v.target, return_counts=True)
    item(it, f"{nm}_binarised", "must_find", f"{nm}: a binarised version of the UCI data; positive class defined by the library, not the original labels",
         {"rows": int(v.data.shape[0]), "features": int(v.data.shape[1]), "counts": {str(a): int(b) for a, b in zip(vals, cnt)},
          "ratio": round(float(cnt[0] / cnt[1]), 1)}, "zenodo README: Ecoli 'target: imU' 8.6:1; Abalone 'target: 7' 9.7:1")
ab = z["abalone"].data
onehot = ab[:, :3]
item(it, "abalone_sex_onehot", "should_find", "Abalone's first columns are a one-hot encoding of sex", {"row_sums_equal_1": bool(np.allclose(onehot.sum(1), 1))})

# ---------------- write ---------------------------------------------------------------------
out = Path(sys.argv[2])
out.write_text(json.dumps({"tier": "MVP", "built_from": "files on disk; see sha256 per file", "datasets": KEY},
                          indent=1, ensure_ascii=False, default=lambda x: x.item() if hasattr(x, "item") else str(x)), "utf-8")
for k, v in KEY.items():
    print(f"\n## {k}  ({', '.join(v['projects'])})")
    for i in v["items"]:
        print(f"  [{i['level']:<11}] {i['id']}: {json.dumps(i['truth'], ensure_ascii=False, default=str)[:170]}")
