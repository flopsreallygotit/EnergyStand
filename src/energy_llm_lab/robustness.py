from collections.abc import Iterator
from csv import DictReader
from dataclasses import dataclass
from itertools import product
from pathlib import Path

from pydantic import Field, FiniteFloat

from .baselines import CASES_FILENAME, CaseMetrics, ResolvedRun, case_from_evaluation
from .config import StrictModel
from .controllers import BASELINE_METHODS, Method, baseline_schedule, simulate_schedule
from .evaluator import Evaluation, evaluate
from .physics import BoundaryConditions, Profile, Segment
from .runner import (
    CANDIDATES_FILENAME,
    CandidateRecord,
    _ordered_attempt_records,
    _read_records,
    expected_attempts,
    load_run_inputs,
)
from .scenarios import Scenario
from .schema import ActionSchedule

ROBUSTNESS_FILENAME = "robustness_metrics.csv"
CaseKey = tuple[str, Method, int]


class StressConfig(StrictModel):
    loss_fraction: FiniteFloat = Field(gt=0, lt=1)
    ambient_delta_c: FiniteFloat = Field(gt=0)
    inlet_delta_c: FiniteFloat = Field(gt=0)
    flow_fraction: FiniteFloat = Field(gt=0, lt=1)


class Perturbation(StrictModel):
    variant: int
    loss_factor: FiniteFloat
    ambient_offset_c: FiniteFloat
    inlet_offset_c: FiniteFloat
    flow_factor: FiniteFloat


class RobustnessCase(CaseMetrics):
    variant: int
    nominal_feasible: bool


@dataclass(frozen=True)
class RunArchive:
    path: Path
    resolved: ResolvedRun
    scenarios: tuple[Scenario, ...]
    cases: tuple[CaseMetrics, ...]
    actions: dict[CaseKey, ActionSchedule | None]


def case_key(case: CaseMetrics) -> CaseKey:
    return case.scenario_id, case.method, case.replicate


def load_archive(path: Path) -> RunArchive:
    resolved, scenarios = load_run_inputs(path)
    config = resolved.openai or resolved.mock
    if config is None:
        raise ValueError(f"Expected an archived LLM run in {path}")
    records = _ordered_attempt_records(
        tuple(_read_records(path / CANDIDATES_FILENAME, CandidateRecord)),
        expected_attempts(scenarios, config),
    )
    final = {
        (row.attempt.scenario_id, row.attempt.method, row.attempt.replicate): row for row in records
    }
    with (path / CASES_FILENAME).open(encoding="utf-8", newline="") as handle:
        cases = tuple(
            CaseMetrics.model_validate_strings(
                {key: value for key, value in row.items() if value or key == "failure_reason"}
            )
            for row in DictReader(handle)
        )
    expected = final.keys() | {
        (scenario.scenario_id, method, 0) for scenario in scenarios for method in BASELINE_METHODS
    }
    if len(cases) != len(expected) or {case_key(row) for row in cases} != expected:
        raise ValueError(f"Incomplete or duplicated nominal metrics in {path}")
    for row in cases:
        if row.run_id != resolved.run_id or row.split != resolved.split:
            raise ValueError(f"Wrong run or split in nominal metrics in {path}")
        candidate = final.get(case_key(row))
        if candidate and (
            row.parse_ok != candidate.parse_ok
            or candidate.parse_ok != (candidate.action is not None)
            or (candidate.action is None and row.feasible)
        ):
            raise ValueError(f"Nominal case disagrees with its archived candidate: {case_key(row)}")
    return RunArchive(
        path, resolved, scenarios, cases, {key: row.action for key, row in final.items()}
    )


def perturbations(config: StressConfig) -> tuple[Perturbation, ...]:
    return tuple(
        Perturbation(
            variant=index,
            loss_factor=1 + loss * config.loss_fraction,
            ambient_offset_c=ambient * config.ambient_delta_c,
            inlet_offset_c=inlet * config.inlet_delta_c,
            flow_factor=1 + flow * config.flow_fraction,
        )
        for index, (loss, ambient, inlet, flow) in enumerate(product((-1, 1), repeat=4), start=1)
    )


def perturb_scenario(scenario: Scenario, stress: Perturbation) -> Scenario:
    conditions = Profile[BoundaryConditions](
        segments=tuple(
            Segment[BoundaryConditions](
                start_s=segment.start_s,
                end_s=segment.end_s,
                value=BoundaryConditions(
                    flow_kg_s=segment.value.flow_kg_s * stress.flow_factor,
                    ambient_c=segment.value.ambient_c + stress.ambient_offset_c,
                    inlet_c=segment.value.inlet_c + stress.inlet_offset_c,
                ),
            )
            for segment in scenario.conditions.segments
        )
    )
    return scenario.model_copy(
        update={
            "plant": scenario.plant.model_copy(
                update={"loss_w_k": scenario.plant.loss_w_k * stress.loss_factor}
            ),
            "conditions": conditions,
        }
    )


def evaluate_robustness(
    archive: RunArchive, variants: tuple[Perturbation, ...]
) -> Iterator[RobustnessCase]:
    controller, simulation = archive.resolved.controller, archive.resolved.simulation
    for original in archive.scenarios:
        cases = [row for row in archive.cases if row.scenario_id == original.scenario_id]
        for variant in variants:
            scenario = perturb_scenario(original, variant)
            controls = {
                method: baseline_schedule(method, scenario, controller)
                for method in BASELINE_METHODS
            }
            reference = simulate_schedule(
                scenario, controls[Method.TH], controller, simulation.step_s
            )
            control_evaluation = evaluate(reference, reference, scenario.plant, simulation)
            cache: dict[Profile[FiniteFloat], Evaluation] = {
                controls[Method.TH]: control_evaluation
            }
            for row in cases:
                action = archive.actions.get(case_key(row))
                schedule = action.to_profile() if action is not None else controls.get(row.method)
                if schedule is None:
                    outcome = CaseMetrics(
                        run_id=row.run_id,
                        scenario_id=row.scenario_id,
                        method=row.method,
                        split=row.split,
                        feasible=False,
                        baseline_feasible=control_evaluation.baseline.feasible,
                        failure_reason=row.failure_reason,
                        E_base_kWh=reference.energy_kwh,
                    )
                else:
                    if schedule not in cache:
                        trajectory = simulate_schedule(
                            scenario, schedule, controller, simulation.step_s
                        )
                        cache[schedule] = evaluate(
                            trajectory, reference, scenario.plant, simulation
                        )
                    outcome = case_from_evaluation(
                        row.run_id, scenario, row.method, cache[schedule]
                    )
                yield RobustnessCase.model_validate(
                    dict(
                        outcome,
                        variant=variant.variant,
                        nominal_feasible=row.feasible,
                        replicate=row.replicate,
                        model_id=row.model_id,
                        prompt_version=row.prompt_version,
                        parse_ok=row.parse_ok,
                    )
                )
