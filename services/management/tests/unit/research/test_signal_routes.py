import pytest
from logos_contract.artifacts import SignalKind
from pydantic import ValidationError

from management.research.platform_settings import PlatformSettings


def test_the_default_table_routes_only_the_dataset_fitness_signal():
    settings = PlatformSettings()
    assert set(settings.signal_routes) == {SignalKind.dataset_fitness.value}
    assert settings.signal_routes["dataset_fitness"].stage == "dataset"


def test_a_stored_route_for_another_kind_is_still_accepted():
    routes = {"collinear_covariates": {"stage": "stay", "actions": []}}
    assert (
        PlatformSettings(signal_routes=routes).signal_routes["collinear_covariates"].stage == "stay"
    )


def test_a_route_for_an_unknown_kind_is_refused():
    with pytest.raises(ValidationError, match="no signal kind"):
        PlatformSettings(signal_routes={"made_up": {"stage": "dataset", "actions": []}})
