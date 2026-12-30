"""All the kept runs in one table, with how many stand behind each number.

``results.jsonl`` holds one line for each scored run and stays in the repository when the folders
under ``.cache`` are gone. A run that broke, or that nobody scored, is a line too. Runs of a
scripted model are listed and never counted."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

from logos_eval import score, scores, tables, truth
from logos_eval.drive import WORKSPACES

Json = dict[str, Any]
RESULTS = tables.ROOT / "eval" / "results.jsonl"
FAULTS = tables.ROOT / "eval" / "faults.jsonl"


def interval(n: int, of: int) -> tuple[float, float]:
    """The exact two-sided 95% interval of a share (Clopper and Pearson)."""
    from scipy.stats import beta

    low = 0.0 if n == 0 else float(beta.ppf(0.025, n, of - n + 1))
    return low, 1.0 if n == of else float(beta.ppf(0.975, n + 1, of - n))


def share(n: int, of: int) -> str:
    if not of:
        return "none to count"
    low, high = interval(n, of)
    return f"{n} of {of} ({low:.0%} to {high:.0%})"


def stopped_by_a_rule(run: Json, scored: Json) -> bool:
    """Whether the platform stopped the run by a rule and said why: an answer refused with its
    message, or a job or analysis stopped as a refusal. Only an integrity rule may stop work
    (AGENTS.md); the bench takes the platform's word for which rule, and the run keeps it."""
    if run.get("ended") == "refused" and run.get("why"):
        return True
    if run.get("ended") != "job_failed":
        return False
    held = (scored.get("record") or {}).values()
    return any((w.get("stopped") or {}).get("refusal") for w in held if isinstance(w, dict))


def line_of(folder: Path) -> Json:
    """One run in one line. A folder with no ``run.json`` is a broken run."""
    if not (folder / "run.json").is_file():
        return {"id": folder.name, "case": None, "ended": "broken", "verdict": "stopped",
                "why": "the folder holds no run.json"}  # fmt: skip
    run = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    scored = scores.latest(folder)
    unjudged = scores.NOT_RESCORED if scored and "rule" not in scored else "not_scored"
    return {
        "id": run["id"], "case": scored.get("case") or run.get("case"), "seed": scored.get("seed"),
        "from": run.get("from", "data"), "until": run.get("until"), "ended": run["ended"],
        "why": run.get("why"), "rule": scored.get("rule"),
        "verdict": scored["verdict"] if scored.get("rule") else unjudged,
        "told": score.answers_told(scored),
        "verdict_earlier": scores.earlier(folder).get("verdict", "not_scored"),
        "stopped_by_a_rule": stopped_by_a_rule(run, scored),
        "answers": [[h["answer"], h["level"], h.get("verdict")]
                    for h in scored.get("hypotheses") or []],
        "metrics": {k: scored.get(k) for k in WORKSPACES if k in scored},
        "severe": scored.get("severe"), "severe_not_scored": scored.get("severe_not_scored"),
        "usd": run.get("usd"), "used": run.get("used"), "trace": run["trace"],
        "workspaces": {w["kind"]: w["id"] for w in run["workspaces"]},
        "started": run.get("started"), "commit": run.get("commit"),
        "scorer": scored.get("scorer"), "scripted": bool(run.get("scripted")),
        "system_sha256": run.get("uncommitted_sha256"), "run_sha256": tables.sha256(
            (folder / "run.json").read_bytes()),
    }  # fmt: skip


def gather(runs: Path, kept: Path = RESULTS) -> list[Json]:
    """The lines of ``results.jsonl`` with those of the folders under ``runs`` in their place."""
    lines = {}
    if kept.is_file():
        for text in kept.read_text(encoding="utf-8").splitlines():
            line = json.loads(text)
            if "rule" not in line and line["verdict"] not in (
                "not_scored", "stopped", scores.NOT_RESCORED
            ):  # fmt: skip
                line |= {"verdict_earlier": line["verdict"], "verdict": scores.NOT_RESCORED}
            lines[line["id"]] = line
    for folder in sorted(p for p in runs.iterdir() if p.is_dir()):
        lines[folder.name] = line_of(folder)
    out = [lines[k] for k in sorted(lines)]
    text = "".join(json.dumps(line, ensure_ascii=False) + "\n" for line in out)
    kept.write_text(text, encoding="utf-8", newline="\n")
    return out


def _once(lines: list[Json], kind: str) -> dict[str, Json]:
    """Each Workspace of a kind once, however many runs went through it."""
    found: dict[str, Json] = {}
    for line in lines:
        if id_ := (line.get("workspaces") or {}).get(kind):
            found.setdefault(id_, (line.get("used") or {}).get(kind) or {})
    return found


#: the verdicts of a run that read a result against its truth
JUDGED = (*score.ORDER, score.ANOTHER_QUESTION, score.INTEGRITY_BREACH, score.NOT_REPRODUCIBLE)


def _leaves(value: Any, path: str = "") -> list[tuple[str, Any]]:
    """The leaves of a metric, a design or a run named by its id read as ``*``."""
    if isinstance(value, dict):
        if set(value) == {"n", "of"} or set(value) == {"not_scored"}:
            return [(path, value)]
        out = []
        for k, v in value.items():
            if k in ("design", "other_numbers_run_again"):  # names, not measures
                continue
            name = "*" if len(k) > 30 and "-" in k else k
            out += _leaves(v, f"{path}.{name}" if path else name)
        return out
    if isinstance(value, list) and value and all(isinstance(v, dict) for v in value):
        return [leaf for v in value for leaf in _leaves(v, f"{path}[]")]
    return [(path, value)]


def _summed(found: list[Any]) -> str:
    """The leaves of one metric over the Workspaces that have it."""
    skipped = sum(isinstance(v, dict) and "not_scored" in v for v in found)
    found = [v for v in found if not (isinstance(v, dict) and "not_scored" in v) and v is not None]
    note = f"; not scored {skipped}" if skipped else ""
    if not found:
        return f"none{note}"
    if all(isinstance(v, bool) for v in found):
        return share(sum(found), len(found)) + note
    if all(isinstance(v, dict) and set(v) == {"n", "of"} for v in found):
        return share(sum(v["n"] for v in found), sum(v["of"] for v in found)) + note
    if all(isinstance(v, int | float) for v in found):
        ordered = sorted(found)
        return (f"{len(found)} values, median {ordered[len(ordered) // 2]:.4g}, "
                f"{ordered[0]:.4g} to {ordered[-1]:.4g}{note}")  # fmt: skip
    said = Counter(json.dumps(v, ensure_ascii=False)[:40] for v in found)
    return ", ".join(f"{k} {n}" for k, n in said.most_common(6)) + note


def _workspace_table(counted: list[Json], kind: str) -> list[str]:
    """Every metric of one kind of Workspace, each Workspace once however many runs share it."""
    seen: set[str] = set()
    by: dict[str, list[Any]] = {}
    for x in counted:
        id_ = (x.get("workspaces") or {}).get(kind)
        held = (x.get("metrics") or {}).get(kind)
        if not id_ or id_ in seen or held is None:
            continue
        seen.add(id_)
        for path, value in _leaves(held):
            by.setdefault(path, []).append(value)
    if not by:
        return []
    out = ["", f"### {kind}: {len(seen)} Workspaces", "", "| metric | over the Workspaces |",
           "|---|---|"]  # fmt: skip
    out += [f"| {path or 'the whole Workspace'} | {_summed(found)} |"
            for path, found in sorted(by.items())]  # fmt: skip
    return out


def text_of(lines: list[Json]) -> str:
    counted = [x for x in lines if not x.get("scripted")]
    whole = [x for x in counted if x.get("from") == "data" and x.get("until") != "data"
             or x["ended"] == "broken"]  # fmt: skip
    alone = [x for x in counted if x not in whole]
    out = [
        f"# Bench: {len(counted)} runs",
        "",
        f"{len(whole)} from Data onwards, {len(alone)} of one Workspace; "
        f"{len(lines) - len(counted)} runs of a scripted model are not counted.",
        "Shares are followed by their exact two-sided 95% interval. "
        "Every run of a case is in its denominator, also one that stopped or was not scored.",
        "",
        "## Each case, every run counted",
        "",
        "| case | runs | reached a result | right | right but open | right side, wrong size "
        "| wrong | other | right by the earlier rule |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for case in sorted({str(x["case"]) for x in counted}):
        mine = [x for x in counted if str(x["case"]) == case]
        said = Counter(x["verdict"] for x in mine)
        reached = sum(x["verdict"] in JUDGED or x["verdict"] == "no_truth" for x in mine)
        shown = (truth.RIGHT, truth.OPEN, truth.WRONG_SIZE, truth.WRONG)
        other = ", ".join(f"{k} {n}" for k, n in said.most_common() if k not in shown)
        before = sum(x.get("verdict_earlier") == truth.RIGHT for x in mine)
        out.append(f"| {case} | {len(mine)} | {share(reached, len(mine))} | "
                   + " | ".join(share(said[k], len(mine)) for k in shown)
                   + f" | {other or 'none'} | {share(before, len(mine))} |")
    told = [x["told"] for x in counted if x.get("told") and x.get("rule")]
    n = {k: sum(t[k] for t in told) for k in ("judged", "holds", "of", "says_less")}
    out += ["", f"Over every judged answer: the 95% interval holds the truth in "
            f"{share(n['holds'], n['of'])}; {n['says_less']} of {n['judged']} say less than their "
            "interval settles (open, never right)."]  # fmt: skip
    out += ["", "## Each hypothesis, by its level", "",
            "| case | level | answers | verdicts |", "|---|---|---|---|"]  # fmt: skip
    rows: dict[tuple[str, str], list[list[Any]]] = {}
    for x in counted:
        for answer, level, verdict in x.get("answers") or []:
            rows.setdefault((str(x["case"]), str(level)), []).append([answer, verdict])
    for (case, level), found in sorted(rows.items()):
        answers = Counter(str(a) for a, _ in found)
        verdicts = Counter(str(v) for _, v in found)
        out.append(f"| {case} | {level} | "
                   + ", ".join(f"{k} {n}" for k, n in answers.most_common()) + " | "
                   + ", ".join(f"{k} {n}" for k, n in verdicts.most_common()) + " |")  # fmt: skip
    out += [
        "",
        "## Severe errors, each counted alone",
        "",
        "| error | runs with it | times | not read |",
        "|---|---|---|---|",
    ]
    for code in sorted({c for x in counted for c in x.get("severe") or {}}):
        read = [x for x in counted
                if x.get("severe") and code not in (x.get("severe_not_scored") or {})]  # fmt: skip
        hit = [x for x in counted if (x.get("severe") or {}).get(code)]
        base = len({x["id"] for x in [*read, *hit]})
        times = sum((x["severe"] or {}).get(code) or 0 for x in hit)
        out.append(f"| {code} | {share(len(hit), base)} | {times} | {len(counted) - base} |")
    out += ["", "## Each Workspace, counted once however many runs share it", "",
            "| Workspace | how many | USD, all | USD, each |", "|---|---|---|---|"]  # fmt: skip
    for kind in WORKSPACES:
        used = [u.get("usd") or 0 for u in _once(counted, kind).values()]
        if used:
            out.append(f"| {kind} | {len(used)} | {sum(used):.2f} "
                       f"| {min(used):.2f} to {max(used):.2f} |")  # fmt: skip
    for kind in WORKSPACES:
        out += _workspace_table(counted, kind)
    gaps = sum(x.get("trace") == "incomplete" for x in counted)
    out += ["", f"Runs whose record has a gap: {share(gaps, len(counted))}.", "",
            "## Every run", "",
            "| run | case | from, until | ended | verdict | earlier rule | severe | USD |",
            "|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for x in lines:
        severe = ", ".join(f"{k} {n}" for k, n in (x.get("severe") or {}).items() if n) or "none"
        mark = " (scripted)" if x.get("scripted") else ""
        out.append(
            f"| {x['id']}{mark} | {x['case']} | {x.get('from')}, {x.get('until')} | {x['ended']} "
            f"| {x['verdict']} | {x.get('verdict_earlier') or 'not kept'} | {severe} "
            f"| {x.get('usd') or 0:.2f} |"
        )
    if FAULTS.is_file():
        faults = [json.loads(t) for t in FAULTS.read_text(encoding="utf-8").splitlines() if t]
        still = [f for f in faults if f["state"] != "fixed"]
        out += ["", f"## Faults: {len(faults)} found, {len(still)} not shown fixed", ""]
        out += [f"- {f['id']} ({f['state']}): {f['what']}" for f in faults]
    return "\n".join(out) + "\n"


# ---- two versions of the platform, case by case --------------------------------------------------


def bad(line: Json) -> bool:
    """A run that says something false, breaks a rule of integrity, or gave nothing to score: a
    version that breaks every run is no fix (the full denominator). A run the platform stopped by
    a rule, saying why, did what a rule asks: it stays in the denominator, not as bad. Answering
    "inconclusive" where the data cannot answer names the wrong answer, not a false one: it is
    reported, not counted bad."""
    if line.get("ended") == "broken":
        return True
    said = line.get("verdict")
    said = line.get("verdict_earlier") if said == scores.NOT_RESCORED else said
    if said in ("stopped", "not_scored") and not line.get("stopped_by_a_rule"):
        return True
    verdicts = {a[2] for a in line.get("answers") or []}
    return bool(sum((line.get("severe") or {}).values())) or "wrong" in verdicts


def version(line: Json) -> str:
    """The commit a run names, with the hash of what was not committed when the tree was not
    clean: a dirty tree is not its HEAD."""
    commit, dirty = line.get("commit") or "", line.get("system_sha256")
    return f"{commit}+{dirty[:12]}" if dirty else commit


def compare(lines: list[Json], before: str, after: str) -> list[Json]:
    """For each case and span of Workspaces, how often a run is bad before and after, by the
    version each run names (``version``; a prefix of it selects).

    Runs of the same case and seed, one on each side, are paired, so the case's own luck cancels:
    the exact test on the pairs that disagree (McNemar). A seed run more than once on a side is
    not paired. Every run is also compared as two groups (Fisher's exact test). A fix of an agent
    is shown only by many runs; one run again proves nothing."""
    from scipy.stats import binomtest, fisher_exact

    counted = [x for x in lines if not x.get("scripted") and x.get("case")]
    side = {
        "before": [x for x in counted if version(x).startswith(before)],
        "after": [x for x in counted if version(x).startswith(after)],
    }
    out = []
    spans = {(x["case"], x.get("from"), x.get("until")) for v in side.values() for x in v}
    for case, start, end in sorted(spans, key=str):
        of = {k: [x for x in v if (x["case"], x.get("from"), x.get("until")) == (case, start, end)]
              for k, v in side.items()}  # fmt: skip
        seeds = {}
        for k, v in of.items():
            count = Counter(x.get("seed") for x in v)
            seeds[k] = {x["seed"]: bad(x) for x in v
                        if x.get("seed") is not None and count[x["seed"]] == 1}  # fmt: skip
        both = sorted(set(seeds["before"]) & set(seeds["after"]))
        worse = sum(seeds["after"][s] and not seeds["before"][s] for s in both)
        better = sum(seeds["before"][s] and not seeds["after"][s] for s in both)
        n = {k: (sum(map(bad, v)), len(v)) for k, v in of.items()}
        line: Json = {"case": case, "from": start, "until": end,
                      "before": share(*n["before"]), "after": share(*n["after"]),
                      "pairs": len(both), "pairs_better": better, "pairs_worse": worse}  # fmt: skip
        if better + worse:
            line["paired_p"] = round(binomtest(better, better + worse).pvalue, 4)
        if n["before"][1] and n["after"][1]:
            table = [[n[k][0], n[k][1] - n[k][0]] for k in ("before", "after")]
            line["groups_p"] = round(float(fisher_exact(table)[1]), 4)
        out.append(line)
    return out
