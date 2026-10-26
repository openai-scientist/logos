import httpx
import pytest
from logos_contract import JobRequest
from logos_contract import paths as wire
from logos_contract.jobs import ExploreAsk
from logos_tables.split import exploration_mask

from logos_runner.disclosure import disclose
from logos_runner.explore import candidate_pairs, explore, holm
from logos_runner.firewall import check
from logos_runner.worker import Worker
from tests.helpers import SEED, make_card, survey, write_csv
from tests.test_worker import KEY, FakePlatform


def explore_request(card, sha256, **ask) -> JobRequest:
    return JobRequest(
        kind="explore",
        dataset_version_id="00000000-0000-0000-0000-000000000001",
        snapshot_sha256=sha256,
        card=card,
        seed=SEED,
        explore=ExploreAsk(**ask),
    )


def test_pairs_are_one_per_variable_pair_with_the_scale_variable_as_outcome(dataset):
    _, _, card = dataset
    names = [(o.name, e.name) for o, e in candidate_pairs(card)]
    assert names == [
        ("age", "group"),
        ("y", "group"),
        ("group", "liked"),
        ("age", "y"),
        ("age", "liked"),
        ("y", "liked"),
    ]


def test_the_screen_is_capped_deterministically_by_variable_position(dataset):
    path, sha256, card = dataset
    first = explore(explore_request(card, sha256, max_pairs=2), path)
    second = explore(explore_request(card, sha256, max_pairs=2), path)
    assert first.patterns == second.patterns
    assert {p.pattern_id for p in first.patterns} == {"pat-age-group", "pat-y-group"}


def test_holm_adjusts_step_down_and_keeps_the_order_monotone():
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert holm([0.6, 0.5]) == [1.0, 1.0]


def test_patterns_come_sorted_by_adjusted_p(dataset):
    path, sha256, card = dataset
    result = explore(explore_request(card, sha256), path)
    adjusted = [p.p_adjusted for p in result.patterns]
    assert result.status == "done" and adjusted == sorted(adjusted)
    assert {p.pattern_id for p in result.patterns[:2]} == {"pat-y-group", "pat-age-y"}
    assert all(p.p_adjusted >= p.estimate.p_value for p in result.patterns)


def test_only_exploration_rows_are_used(tmp_path):
    frame = survey()
    card = make_card("0" * 64)
    # the group varies in the confirmation rows only: the exploration rows hold one level
    frame.loc[exploration_mask(len(frame), card.split), "group"] = "a"
    path, sha256 = write_csv(frame, tmp_path)
    card = make_card(sha256)
    result = explore(explore_request(card, sha256), path)
    assert result.patterns
    assert all("group" not in (p.outcome, p.exposure) for p in result.patterns)


def test_the_firewall_drops_a_pattern_that_rests_on_few_rows(dataset):
    path, sha256, card = dataset
    request = explore_request(card, sha256)
    result = explore(request, path)
    small = result.patterns[0].estimate.model_copy(update={"n_used": 2})
    result.patterns[0] = result.patterns[0].model_copy(update={"estimate": small})
    kept = check(result, request).patterns
    assert len(kept) == len(result.patterns) - 1


def test_strict_disclosure_rounds_the_counts_of_a_pattern(dataset):
    path, sha256, card = dataset
    request = explore_request(card, sha256).model_copy(update={"disclosure": "strict"})
    shown = disclose(explore(request, path), request, {})
    assert all(p.estimate.n_used % 10 == 0 for p in shown.patterns)


def test_the_worker_routes_an_explore_job_on_a_downloaded_file(dataset, tmp_path):
    path, sha256, card = dataset
    platform = FakePlatform(explore_request(card, sha256), path)
    client = httpx.Client(
        base_url="http://platform",
        headers={wire.SERVICE_KEY_HEADER: KEY},
        transport=httpx.MockTransport(platform.handle),
    )
    assert Worker(client, tmp_path / "work").run_once() is True
    (posted,) = platform.results
    assert posted["status"] == "done" and posted["patterns"]
    assert posted["patterns"][0]["pattern_id"].startswith("pat-")
