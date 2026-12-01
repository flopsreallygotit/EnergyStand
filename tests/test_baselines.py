from csv import DictReader
from itertools import groupby
from math import exp
from pathlib import Path

import pytest
from typer.testing import CliRunner

from energy_llm_lab.baselines import CASES_FILENAME, TRAJECTORIES_DIRNAME
from energy_llm_lab.cli import app
from energy_llm_lab.config import (
    DEFAULT_EXPERIMENT_PATH,
    DEFAULT_PLANT_PATH,
    PlantDefaults,
    SimulationConfig,
    read_toml,
)
from energy_llm_lab.controllers import ExperimentConfig, Method, Thermostat, baseline_schedule
from energy_llm_lab.evaluator import Violation, evaluate
from energy_llm_lab.physics import BoundaryConditions, Profile, ScheduledPower, Segment, simulate
from energy_llm_lab.scenarios import DEFAULT_MANIFEST_PATH, Family, Split, generate_manifest

ROOT = Path(__file__).resolve().parents[1]
DEFAULTS = read_toml(ROOT / DEFAULT_PLANT_PATH, PlantDefaults)
EXPERIMENT = read_toml(ROOT / DEFAULT_EXPERIMENT_PATH, ExperimentConfig)


def test_nominal_manifest_is_frozen_and_reproducible() -> None:
    manifest = generate_manifest(DEFAULTS, EXPERIMENT.scenarios, EXPERIMENT.simulation)
    stored = (ROOT / DEFAULT_MANIFEST_PATH).read_text(encoding="utf-8")
    assert manifest.model_dump_json(indent=2) + "\n" == stored
    assert len({scenario.seed for scenario in manifest.scenarios}) == 18
    for _, scenarios in groupby(manifest.scenarios, key=lambda scenario: scenario.family):
        assert [scenario.split for scenario in scenarios] == [Split.DEV, Split.TEST, Split.TEST]


def test_rule_and_reference_share_thermostat() -> None:
    manifest = generate_manifest(DEFAULTS, EXPERIMENT.scenarios, EXPERIMENT.simulation)
    scenario = next(case for case in manifest.scenarios if case.family is Family.TWO_PEAKS)
    config = EXPERIMENT.controller
    rule = baseline_schedule(Method.RULE, scenario, config)
    draw_start_s = next(
        segment.start_s for segment in scenario.conditions.segments if segment.value.flow_kg_s
    )
    preheat_start_s = draw_start_s - config.preheat_s
    assert rule.at(preheat_start_s - 1) == config.standby_setpoint_c
    assert rule.at(preheat_start_s) == config.reference_setpoint_c
    assert rule.at(scenario.horizon_s - 1) == config.reference_setpoint_c
    thermostat = Thermostat(
        schedule=baseline_schedule(Method.TH, scenario, config),
        max_power_w=scenario.plant.max_power_w,
        hysteresis_width_c=config.hysteresis_width_c,
    )
    center_c = config.reference_setpoint_c
    lower_c, upper_c = (
        center_c - config.hysteresis_width_c / 2,
        (center_c + config.hysteresis_width_c / 2),
    )
    assert thermostat.power_at(0, lower_c, 0) == scenario.plant.max_power_w
    assert (
        thermostat.power_at(0, center_c, scenario.plant.max_power_w) == scenario.plant.max_power_w
    )
    assert thermostat.power_at(0, center_c, 0) == 0
    assert thermostat.power_at(0, upper_c, scenario.plant.max_power_w) == 0


@pytest.mark.parametrize("warming", [False, True])
def test_service_crossing_counts_only_time_below_threshold(warming: bool) -> None:
    plant = DEFAULTS.plant
    duration_s, crossing_s = 120, 30
    if warming:
        ambient_c = inlet_c = 65.0
    else:
        ambient_c = inlet_c = 45.0
    conditions = BoundaryConditions(flow_kg_s=0.5, ambient_c=ambient_c, inlet_c=inlet_c)
    conductance = plant.loss_w_k + conditions.flow_kg_s * plant.specific_heat_j_kg_k
    initial_c = inlet_c + (plant.service_min_c - inlet_c) * exp(
        conductance * crossing_s / plant.thermal_capacity_j_k
    )
    forcing = Profile[BoundaryConditions](
        segments=(Segment[BoundaryConditions](start_s=0, end_s=duration_s, value=conditions),)
    )
    control = ScheduledPower(segments=(Segment[float](start_s=0, end_s=duration_s, value=0),))
    result = simulate(plant, forcing, control, initial_temperature_c=initial_c, step_s=duration_s)
    evaluation = evaluate(result, result, plant, EXPERIMENT.simulation)
    expected_below_s = crossing_s if warming else duration_s - crossing_s
    assert evaluation.candidate.violations == (Violation.SERVICE,)
    assert evaluation.candidate.service_violation_minutes == pytest.approx(expected_below_s / 60)
    assert evaluation.saving_raw_pct is None


def test_power_overheat_and_lower_terminal_temperature_are_reported() -> None:
    plant = DEFAULTS.plant
    config = SimulationConfig(step_s=60, terminal_tolerance_c=0.5)
    forcing = Profile[BoundaryConditions](
        segments=(
            Segment[BoundaryConditions](
                start_s=0,
                end_s=600,
                value=BoundaryConditions(flow_kg_s=0, ambient_c=20, inlet_c=15),
            ),
        )
    )

    def trajectory(power_w: float):
        control = ScheduledPower(segments=(Segment[float](start_s=0, end_s=600, value=power_w),))
        return simulate(plant, forcing, control, initial_temperature_c=83, step_s=config.step_s)

    reference = trajectory(2500)
    identity = evaluate(reference, reference, plant, config)
    assert identity.candidate.feasible
    assert identity.saving_feasible_pct == 0

    low_power = evaluate(trajectory(0), reference, plant, config)
    assert low_power.candidate.violations == (Violation.TERMINAL,)
    assert low_power.saving_raw_pct == 100
    assert low_power.saving_feasible_pct is None

    high_power = evaluate(trajectory(7000), reference, plant, config)
    assert high_power.candidate.violations == (
        Violation.POWER,
        Violation.OVERHEAT,
        Violation.TERMINAL,
    )
    assert high_power.candidate.power_excess_w == 1000
    assert high_power.candidate.overheat_c > 0
    assert high_power.saving_raw_pct < 0
    assert high_power.saving_feasible_pct is None


def test_cli_writes_all_test_cases_and_preserves_failures(tmp_path: Path) -> None:
    runner = CliRunner()
    result = runner.invoke(
        app,
        [
            "run-baselines",
            "--manifest",
            str(ROOT / DEFAULT_MANIFEST_PATH),
            "--experiment-config",
            str(ROOT / DEFAULT_EXPERIMENT_PATH),
            "--split",
            Split.TEST.value,
            "--output-root",
            str(tmp_path),
        ],
    )
    assert result.exit_code == 0, result.output
    run_path = Path(result.output.strip())
    with (run_path / CASES_FILENAME).open(newline="") as file:
        cases = list(DictReader(file))
    assert len(cases) == 24
    assert {case["split"] for case in cases} == {Split.TEST.value}
    assert len(list((run_path / TRAJECTORIES_DIRNAME).glob("*/*.csv"))) == len(cases)
    th_cases = [case for case in cases if case["method"] == Method.TH.value]
    assert all(
        case["feasible"] == "True" and float(case["saving_raw_pct"]) == 0 for case in th_cases
    )
    failed = [case for case in cases if case["feasible"] == "False"]
    assert failed
    assert all(
        case["failure_reason"] == Violation.TERMINAL.value and not case["saving_feasible_pct"]
        for case in failed
    )


def test_cli_refuses_to_overwrite_a_different_manifest(tmp_path: Path) -> None:
    output = tmp_path / DEFAULT_MANIFEST_PATH.name
    output.write_text("Existing output", encoding="utf-8")
    result = CliRunner().invoke(
        app,
        [
            "generate-scenarios",
            "--plant-config",
            str(ROOT / DEFAULT_PLANT_PATH),
            "--experiment-config",
            str(ROOT / DEFAULT_EXPERIMENT_PATH),
            "--output",
            str(output),
        ],
    )
    assert result.exit_code == 1
    assert "different contents" in result.output
    assert output.read_text(encoding="utf-8") == "Existing output"
