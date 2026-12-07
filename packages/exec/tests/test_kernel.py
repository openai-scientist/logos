"""The kernel through ``KernelClient`` and ``KernelHost``: state, steps, Workspaces, time limits
and the speed on a table of the bank data's size. Each test runs on the test-only local kernel and
on docker (skipped without the kernel image)."""

import json
import threading
import time

import pytest
from kernels import bank, launcher, needs_docker, parquet, people

from logos_exec import DockerKernel


def test_the_kernel_keeps_its_state_between_commands(kernel):
    frame = people()
    loaded = kernel.client.load("s1", "w1", "df", parquet(frame))
    assert loaded["status"] == "ok" and loaded["n"] == len(frame)
    assert kernel.client.exec("s1", "w1", "x = df.shape[0]")["status"] == "ok"
    found = kernel.client.exec("s1", "w1", "emit('n', x)")
    assert found["status"] == "ok"
    assert found["outputs"] == {"n": len(frame)}


def test_exec_reads_a_copy_and_only_a_step_changes_a_table(kernel):
    kernel.client.load("s1", "w1", "df", parquet(people()))
    loaded = kernel.client.digest("s1", "w1", "df")["digest"]
    dropped = kernel.client.exec("s1", "w1", "df.drop(columns=['age'], inplace=True)")
    assert dropped["status"] == "ok"
    assert kernel.client.digest("s1", "w1", "df")["digest"] == loaded

    stepped = kernel.client.step("s1", "w1", "df", "df = df[df['age'] > 40]")
    assert stepped["status"] == "ok" and stepped["digest"] != loaded
    assert kernel.client.digest("s1", "w1", "df")["digest"] == stepped["digest"]
    count = kernel.client.exec("s1", "w1", "emit('n', len(df))")
    assert count["outputs"] == {"n": int((people()["age"] > 40).sum())}


def test_the_same_step_in_a_new_kernel_gives_the_same_digest(kernel, make_host):
    code = "df = df.assign(older=df['age'] > 50).sort_values(['marital', 'age'], kind='stable')"
    kernel.client.load("s1", "w1", "df", parquet(people()))
    first = kernel.client.step("s1", "w1", "df", code)

    other, _ = make_host(launcher(kernel.kind))
    other.load("s2", "w9", "df", parquet(people()))
    again = other.step("s2", "w9", "df", code)
    assert first["status"] == again["status"] == "ok"
    assert first["digest"] == again["digest"]


def test_two_workspaces_of_a_study_share_its_kernel_and_not_their_variables(kernel):
    kernel.client.load("s1", "a", "df", parquet(people()))
    assert kernel.client.exec("s1", "a", "secret = 41")["status"] == "ok"
    assert kernel.client.exec("s1", "b", "mine = 1")["status"] == "ok"

    unseen = kernel.client.exec("s1", "b", "emit('n', secret)")
    assert unseen["status"] == "failed" and unseen["error"] == "NameError"
    no_table = kernel.client.exec("s1", "b", "emit('n', len(df))")
    assert no_table["status"] == "failed" and no_table["error"] == "NameError"
    assert kernel.client.exec("s1", "a", "emit('n', secret + 1)")["outputs"] == {"n": 42}
    assert kernel.host._running == 1  # one kernel for the study's two Workspaces


def test_a_command_past_its_limit_is_killed_and_the_kernel_comes_back_from_its_log(kernel):
    frame = people()
    kernel.client.load("s1", "w1", "df", parquet(frame))
    kernel.client.exec("s1", "w1", "x = df.shape[0]")
    started = time.monotonic()
    stuck = kernel.client.exec("s1", "w1", "while True:\n    pass", seconds=2)
    took = time.monotonic() - started
    assert stuck["status"] == "timeout"
    assert took < 2 + 8  # the limit, and the time to remove a container
    assert kernel.host._running == 0

    back = kernel.client.exec("s1", "w1", "emit('n', x)")
    assert back["status"] == "ok" and back["outputs"] == {"n": len(frame)}
    log = kernel.client.log("s1")
    assert [e.get("status") for e in log if e["op"] == "exec"] == ["ok", "timeout", "ok"]


def test_a_failing_cell_leaves_the_kernel_and_its_state(kernel):
    kernel.client.exec("s1", "w1", "x = 3")
    failed = kernel.client.exec("s1", "w1", "y = 1\nraise KeyError('agee')")
    assert failed["status"] == "failed"
    assert (failed["error"], failed["line"]) == ("KeyError", 2)
    assert kernel.client.exec("s1", "w1", "emit('n', x + y)")["outputs"] == {"n": 4}


def test_an_unknown_table_and_a_bad_request_fail_without_a_kernel_error(kernel):
    assert kernel.client.digest("s1", "w1", "nothing")["status"] == "failed"
    assert kernel.client.step("s1", "w1", "nothing", "pass")["status"] == "failed"
    refused = kernel.client.exec("../etc", "w1", "pass")
    assert refused["status"] == "sandbox_unavailable" and "400" in refused["detail"]


def test_outputs_past_256_kb_fail(kernel):
    found = kernel.client.exec("s1", "w1", "emit('n', {'n': 1, 'label': 'x' * 300_000})")
    assert found["status"] == "failed" and found["error"] == "output_too_large"
    assert "xxxx" not in json.dumps(found)


def test_a_reset_drops_the_workspace(kernel):
    kernel.client.load("s1", "w1", "df", parquet(people()))
    kernel.client.exec("s1", "w1", "x = 1")
    assert kernel.client.reset("s1", "w1")["status"] == "ok"
    gone = kernel.client.exec("s1", "w1", "emit('n', x)")
    assert gone["status"] == "failed" and gone["error"] == "NameError"
    assert kernel.client.digest("s1", "w1", "df")["status"] == "failed"


def test_load_and_a_crosstab_of_41_thousand_rows_take_under_5_seconds_on_a_warm_kernel(kernel):
    data = parquet(bank())
    assert kernel.client.exec("s1", "w1", "pass")["status"] == "ok"  # the kernel is warm
    started = time.monotonic()
    loaded = kernel.client.load("s1", "w1", "df", data)
    table = kernel.client.exec(
        "s1",
        "w1",
        "t = pd.crosstab(df['marital'], df['y'])\n"
        "emit('crosstab', {m: {y: {'n': int(t.loc[m, y])} for y in t.columns} for m in t.index})",
        allowed={"crosstab", "married", "single", "divorced", "unknown", "no", "yes"},
    )
    took = time.monotonic() - started
    assert loaded["n"] == 41188 and table["status"] == "ok"
    assert sum(c["n"] for row in table["outputs"]["crosstab"].values() for c in row.values()) == (
        41188
    )
    assert took < 5, took


def test_an_idle_kernel_stops_and_comes_back_from_its_log(make_host):
    now = [0.0]
    client, host = make_host(launcher("local"), idle_seconds=1800, clock=lambda: now[0])
    client.exec("s1", "w1", "x = 7")
    now[0] = 1799.0
    assert host.sweep() == 0
    now[0] = 1800.0
    assert host.sweep() == 1 and host._running == 0
    assert client.exec("s1", "w1", "emit('n', x)")["outputs"] == {"n": 7}


def test_past_the_kernel_cap_an_idle_kernel_gives_its_slot_and_a_busy_one_is_waited_for(
    make_host,
):
    client, host = make_host(launcher("local"), max_kernels=1)
    client.exec("a", "w", "x = 1")
    client.exec("b", "w", "y = 2")  # takes a's slot: a is idle
    assert host._running == 1
    assert client.exec("a", "w", "emit('n', x)")["outputs"] == {"n": 1}  # a comes back

    slow = threading.Thread(target=client.exec, args=("a", "w", "import time\ntime.sleep(2)"))
    slow.start()
    time.sleep(0.5)
    started = time.monotonic()
    waited = client.exec("b", "w", "emit('n', y)")
    slow.join()
    assert waited["outputs"] == {"n": 2}
    assert time.monotonic() - started > 1  # it waited for a's command to end


def test_a_command_that_finds_every_kernel_busy_past_the_queue_time_is_unavailable(make_host):
    client, host = make_host(launcher("local"), max_kernels=1, queue_seconds=0.5)
    slow = threading.Thread(target=client.exec, args=("a", "w", "import time\ntime.sleep(3)"))
    slow.start()
    time.sleep(1)
    found = client.exec("b", "w", "pass")
    slow.join()
    assert found["status"] == "sandbox_unavailable"


@needs_docker
def test_inside_the_kernel_the_network_and_the_root_are_closed_and_the_user_is_not_root(
    make_host,
):
    client, _ = make_host(launcher("docker"))
    code = """
import os, socket
try:
    socket.create_connection(('1.1.1.1', 53), 3)
    network_blocked = False
except OSError:
    network_blocked = True
try:
    with open('/probe', 'w') as f:
        f.write('x')
    root_read_only = False
except OSError:
    root_read_only = True
emit('network_blocked', network_blocked)
emit('root_read_only', root_read_only)
emit('not_root', os.getuid() != 0)
"""
    found = client.exec(
        "s1", "w1", code, allowed={"network_blocked", "root_read_only", "not_root"}
    )
    assert found["status"] == "ok"
    assert found["outputs"] == {"network_blocked": True, "root_read_only": True, "not_root": True}


def test_the_kernel_container_carries_every_isolation_flag_and_no_host_folder():
    argv = DockerKernel(image="img:1", memory="2g", cpus="1.5").command("k")
    joined = " ".join(argv)
    for flag in (
        "run -i",
        "--rm",
        "--network none",
        "--read-only",
        "--tmpfs /tmp:rw,noexec,nosuid,nodev,size=64m",
        "--user 65534:65534",
        "--cap-drop ALL",
        "--security-opt no-new-privileges",
        "--pids-limit 128",
        "--memory 2g",
        "--memory-swap 2g",
        "--cpus 1.5",
    ):
        assert flag in joined
    assert argv[-1] == "img:1"
    assert not any(a in ("-v", "--volume", "--mount") for a in argv)


@pytest.mark.parametrize("kind", ["local", "docker"])
def test_each_run_carries_what_reproduces_it(kind, make_host):
    client, _ = make_host(launcher(kind))
    loaded = client.load("s1", "w1", "df", parquet(people()))
    run = client.exec("s1", "w1", "emit('n', len(df))")["run"]
    assert run["code"] == "emit('n', len(df))"
    assert run["tables"] == {"df": loaded["digest"]}
    assert run["image"] and run["seed"] == 1 and len(run["output_hash"]) == 64
    assert {"python", "numpy", "pandas", "pyarrow"} <= set(run["versions"])
    if kind == "docker":
        assert run["image"].startswith("sha256:")
        assert {"scipy", "statsmodels", "scikit-learn"} <= set(run["versions"])
