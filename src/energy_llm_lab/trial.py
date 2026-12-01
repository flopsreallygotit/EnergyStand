from pydantic import FiniteFloat, ValidationError

from .config import SimulationConfig, StrictModel
from .controllers import (
    BASELINE_METHODS,
    ControllerConfig,
    Method,
    baseline_schedule,
    simulate_schedule,
)
from .evaluator import Feasibility, assess, energy_saving_pct
from .physics import SECONDS_PER_MINUTE, SimulationResult
from .scenarios import Scenario
from .schema import ActionSchedule, ScheduleConfig, ScheduleLimits, Strategy, schedule_limits


class TrialResult(StrictModel):
    energy_kwh: FiniteFloat
    constraints: Feasibility
    feasible_saving_pct: FiniteFloat | None


class BaselineSegment(StrictModel):
    start_min: int | FiniteFloat
    end_min: int | FiniteFloat
    setpoint_c: FiniteFloat


class BaselineTrial(TrialResult):
    method: Method
    segments: tuple[BaselineSegment, ...]
    schedule_matches_contract: bool
    feasible: bool
    end_temperature_c: FiniteFloat


class BaselineContext(StrictModel):
    strategies: tuple[BaselineTrial, BaselineTrial]


def _trial_result(
    trajectory: SimulationResult,
    reference: SimulationResult,
    scenario: Scenario,
    simulation: SimulationConfig,
    reference_status: Feasibility,
) -> TrialResult:
    constraints = assess(trajectory, scenario.plant, simulation, reference.end_temperature_c)
    return TrialResult(
        energy_kwh=trajectory.energy_kwh,
        constraints=constraints,
        feasible_saving_pct=energy_saving_pct(reference.energy_kwh, trajectory.energy_kwh)
        if constraints.feasible and reference_status.feasible
        else None,
    )


def _matches_schedule_contract(
    segments: tuple[BaselineSegment, ...], limits: ScheduleLimits, method: Method
) -> bool:
    try:
        ActionSchedule.model_validate(
            {
                "strategy": Strategy.SETPOINT_SCHEDULE,
                "segments": tuple(segment.model_dump() for segment in segments),
                "explanation": method.value,
            },
            context=limits,
        )
    except ValidationError:
        return False
    return True


def _minutes(seconds: int) -> int | float:
    minutes, remainder = divmod(seconds, SECONDS_PER_MINUTE)
    return seconds / SECONDS_PER_MINUTE if remainder else minutes


def make_baseline_context(
    scenario: Scenario,
    schedule: ScheduleConfig,
    controller: ControllerConfig,
    simulation: SimulationConfig,
) -> BaselineContext:
    """Calculate both control strategies using only the nominal prompt inputs."""
    limits = schedule_limits(schedule, scenario.horizon_s, controller.reference_setpoint_c)
    schedules = {
        method: baseline_schedule(method, scenario, controller) for method in BASELINE_METHODS
    }
    results = {
        method: simulate_schedule(scenario, profile, controller, simulation.step_s)
        for method, profile in schedules.items()
    }
    reference = results[Method.TH]
    reference_status = assess(reference, scenario.plant, simulation, reference.end_temperature_c)
    baselines = []
    for method, profile in schedules.items():
        trajectory = results[method]
        summary = _trial_result(trajectory, reference, scenario, simulation, reference_status)
        segments = tuple(
            BaselineSegment(
                start_min=_minutes(segment.start_s),
                end_min=_minutes(segment.end_s),
                setpoint_c=segment.value,
            )
            for segment in profile.segments
        )
        baselines.append(
            BaselineTrial(
                **summary.model_dump(),
                method=method,
                segments=segments,
                schedule_matches_contract=_matches_schedule_contract(segments, limits, method),
                feasible=summary.constraints.feasible,
                end_temperature_c=trajectory.end_temperature_c,
            )
        )
    return BaselineContext(strategies=tuple(baselines))


def simulate_candidate(
    candidate: ActionSchedule,
    scenario: Scenario,
    schedule: ScheduleConfig,
    controller: ControllerConfig,
    simulation: SimulationConfig,
) -> TrialResult:
    """Run a trial on the current nominal scenario with no access to a run archive."""
    limits = schedule_limits(schedule, scenario.horizon_s, controller.reference_setpoint_c)
    action = ActionSchedule.model_validate(candidate.model_dump(), context=limits)
    reference = simulate_schedule(
        scenario, baseline_schedule(Method.TH, scenario, controller), controller, simulation.step_s
    )
    result = simulate_schedule(scenario, action.to_profile(), controller, simulation.step_s)
    reference_status = assess(reference, scenario.plant, simulation, reference.end_temperature_c)
    return _trial_result(result, reference, scenario, simulation, reference_status)
