from pathlib import Path

import pytest

from energy_llm_lab.config import DEFAULT_PLANT_PATH, PlantDefaults, read_toml
from energy_llm_lab.physics import (
    JOULES_PER_KWH,
    BoundaryConditions,
    Profile,
    ScheduledPower,
    Segment,
    simulate,
    temperature_after,
)
from energy_llm_lab.validation import validate_model

PLANT_PATH = Path(__file__).resolve().parents[1] / DEFAULT_PLANT_PATH


def test_physical_reference_cases() -> None:
    plant = read_toml(PLANT_PATH, PlantDefaults).plant
    checks = validate_model(plant)
    assert not [check for check in checks if not check.passed]


def test_mid_step_events_and_temperature_continuity() -> None:
    plant = read_toml(PLANT_PATH, PlantDefaults).plant
    idle = BoundaryConditions(flow_kg_s=0, ambient_c=20, inlet_c=15)
    draw = BoundaryConditions(flow_kg_s=0.03, ambient_c=18, inlet_c=13)
    forcing = Profile[BoundaryConditions](
        segments=(
            Segment[BoundaryConditions](start_s=0, end_s=35, value=idle),
            Segment[BoundaryConditions](start_s=35, end_s=100, value=draw),
        )
    )
    power = ScheduledPower(
        segments=(
            Segment[float](start_s=0, end_s=47, value=1000),
            Segment[float](start_s=47, end_s=100, value=3500),
        )
    )
    result = simulate(plant, forcing, power, initial_temperature_c=65, step_s=60)
    refined = simulate(plant, forcing, power, initial_temperature_c=65, step_s=7)
    at_event_c = temperature_after(plant, idle, 65, 1000, 35)
    after_event_c = temperature_after(plant, draw, at_event_c, 1000, 12)
    expected_c = temperature_after(plant, draw, after_event_c, 3500, 53)
    assert [step.start_s for step in result.steps] == [0, 35, 47, 60]
    assert [step.power_w for step in result.steps] == [1000, 1000, 3500, 3500]
    assert [step.flow_kg_s for step in result.steps] == [0, 0.03, 0.03, 0.03]
    for previous, current in zip(result.steps, result.steps[1:], strict=False):
        assert previous.end_temperature_c == current.start_temperature_c
    assert result.end_temperature_c == pytest.approx(expected_c, abs=1e-12)
    assert refined.end_temperature_c == pytest.approx(expected_c, abs=1e-12)
    assert result.energy_kwh == pytest.approx((47 * 1000 + 53 * 3500) / JOULES_PER_KWH)


def test_negligible_heat_loss_has_linear_limit() -> None:
    defaults = read_toml(PLANT_PATH, PlantDefaults)
    plant = defaults.plant.model_copy(update={"loss_w_k": 1e-16})
    idle = BoundaryConditions(flow_kg_s=0, ambient_c=20, inlet_c=15)
    actual_c = temperature_after(plant, idle, 65, 6000, 60)
    assert actual_c == pytest.approx(65 + 6000 * 60 / plant.thermal_capacity_j_k, abs=1e-12)
