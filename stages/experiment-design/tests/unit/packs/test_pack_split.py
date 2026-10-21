"""Splitting base into base + benchmark must not change what a benchmark run sees."""

import shutil
from pathlib import Path

import pytest
import yaml

from logos_experiment_design import packs
from logos_experiment_design.contracts import Profile
from logos_experiment_design.packs import RegistryEntry, RubricItem, load_pack
from logos_experiment_design.vocabulary import PROFILES

REAL_ROOT = Path(packs.__file__).parent
OLD_BASE = Path(__file__).parent / "fixtures" / "old_base_pack.yaml"
FIELDS = (
    "role_addenda",
    "rubric",
    "validators",
    "calculators",
    "registry",
    "template",
    "min_benchmarks",
    "min_baselines",
    "notes",
)


def old_root(tmp_path):
    """Current overlay packs next to the pre-split base pack."""
    root = tmp_path / "old"
    for path in REAL_ROOT.iterdir():
        if path.is_dir() and path.name not in {"base", "benchmark", "__pycache__"}:
            shutil.copytree(path, root / path.name)
    (root / "base").mkdir()
    shutil.copy(OLD_BASE, root / "base" / "pack.yaml")
    return root


def old_compose(profile, root):
    """The pre-split algorithm: base, domain, research type; minimums default to 1 and 2."""
    names = ["base"]
    if profile:
        names += [n for n in (profile.domain, profile.research_type) if n]
    out = {
        "role_addenda": {},
        "rubric": {},
        "validators": {},
        "calculators": set(),
        "registry": {},
        "template": "",
        "min_benchmarks": 1,
        "min_baselines": 2,
        "notes": [],
    }
    for name in dict.fromkeys(names):
        directory = root / name
        if not (directory / "pack.yaml").is_file():
            out["notes"].append(f"overlay '{name}' not available; running at base")
            continue
        data = yaml.safe_load((directory / "pack.yaml").read_text(encoding="utf-8"))
        for role, text in data.get("role_addenda", {}).items():
            joined = (out["role_addenda"].get(role, ""), text)
            out["role_addenda"][role] = "\n\n".join(p for p in joined if p)
        for item in map(RubricItem.model_validate, data.get("rubric", [])):
            out["rubric"][item.category] = item
        entries = []
        if (directory / "registry.yaml").is_file():
            entries = yaml.safe_load((directory / "registry.yaml").read_text(encoding="utf-8"))
        for item in map(RegistryEntry.model_validate, entries):
            out["registry"][(item.kind, item.name.casefold())] = item
        out["validators"].update(dict.fromkeys(data.get("validators", [])))
        out["calculators"].update(data.get("calculators", []))
        if (directory / "template.md").is_file():
            out["template"] = (directory / "template.md").read_text(encoding="utf-8")
        for key in ("min_benchmarks", "min_baselines"):
            if data.get(key) is not None:
                out[key] = data[key]
    return out


@pytest.mark.parametrize(
    "profile", [None, *(Profile(**p) for p in PROFILES)], ids=lambda p: str(p and p.model_dump())
)
def test_split_keeps_benchmark_pack_unchanged(profile, tmp_path):
    old = old_compose(profile, old_root(tmp_path))
    new = load_pack(profile)
    assert new.layers[:2] == ("base", "benchmark")
    assert new.role_addenda == old["role_addenda"]
    assert new.rubric == tuple(old["rubric"].values())
    assert new.validators == tuple(old["validators"])
    assert new.calculators == frozenset(old["calculators"])
    assert new.registry == tuple(old["registry"].values())
    assert new.template == old["template"]
    assert new.min_benchmarks == old["min_benchmarks"]
    assert new.min_baselines == old["min_baselines"]
    assert new.notes == tuple(old["notes"])


@pytest.mark.parametrize("profile", [None, Profile(domain="ml")], ids=["none", "ml"])
def test_a_role_without_a_pack_is_base_with_a_note(profile, tmp_path):
    (tmp_path / "base").mkdir()
    (tmp_path / "base" / "pack.yaml").write_text("calculators: []\n", encoding="utf-8")
    pack = load_pack(profile, root=tmp_path, role="analysis")
    assert pack.layers == ("base",)
    assert (pack.min_benchmarks, pack.min_baselines) == (0, 0)
    assert len(pack.notes) == 1 and "analysis" in pack.notes[0]
