"""``replay`` runs a study's log in a new kernel and names the first run whose hash differs."""

import copy

import pytest
from kernels import parquet, people

#: Five commands, two drawing random numbers through ``seed()``; ``step`` marks the one that
#: changes the table.
SESSION = [
    ("exec", "rng = np.random.default_rng(seed())\ndraws = rng.normal(loc=1, size=500)\n"
             "emit('mean', float(draws.mean()))"),
    ("step", "df = df.sample(frac=0.5, random_state=seed())"),
    ("exec", "emit('n', len(df) + 0)"),
    ("exec", "older = df[df['age'] > 40]"),
    ("exec", "emit('age', {'mean': float(older['age'].mean()), 'n': len(older)})"),
]  # fmt: skip


def _session(client) -> list[dict]:
    client.load("s1", "w1", "df", parquet(people(400)))
    for op, code in SESSION:
        if op == "step":
            found = client.step("s1", "w1", "df", code)
        else:
            found = client.exec("s1", "w1", code, allowed={"age"})
        assert found["status"] == "ok", (code, found)
    return client.log("s1")


def test_replaying_a_session_of_five_commands_gives_every_hash_again(kernel):
    log = _session(kernel.client)
    runs = [e for e in log if e["op"] in ("exec", "step")]
    assert len(runs) == 5 and len({r["seed"] for r in runs}) == 5
    assert all(len(r["output_hash"]) == 64 for r in runs)
    assert kernel.client.replay("s1", log) == {"status": "ok", "runs": 5}


@pytest.mark.parametrize(
    ("run", "old", "new", "reported"),
    [
        (0, "loc=1", "loc=2", 0),  # its own output
        (1, "frac=0.5", "frac=0.6", 1),  # the step's table digest
        (2, "+ 0", "+ 1", 2),
        # a run that emits nothing is caught by the first run that reads what it made
        (3, "> 40", "> 50", 4),
        (4, ".mean()", ".meaN()", 4),  # now it fails where it passed
    ],
)
def test_one_changed_byte_of_code_is_reported_at_its_run(kernel, run, old, new, reported):
    log = _session(kernel.client)
    runs = [i for i, e in enumerate(log) if e["op"] in ("exec", "step")]
    changed = copy.deepcopy(log)
    entry = changed[runs[run]]
    assert len(old) == len(new) and sum(a != b for a, b in zip(old, new, strict=True)) == 1
    entry["code"] = entry["code"].replace(old, new, 1)
    found = kernel.client.replay("s1", changed)
    assert found["status"] == "diverged"
    assert found["index"] == runs[reported]
    assert found["entry"]["code"] == changed[runs[reported]]["code"]


def test_a_load_whose_table_the_host_does_not_hold_diverges(kernel):
    log = _session(kernel.client)
    log[0]["digest"] = "0" * 64
    found = kernel.client.replay("s1", log)
    assert found["status"] == "diverged" and found["index"] == 0
