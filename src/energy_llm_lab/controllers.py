from bisect import bisect_right
from enum import StrEnum

from pydantic import Field, FiniteFloat, NonNegativeInt, model_validator

from .config import SimulationConfig, StrictModel
from .physics import Profile, Segment, SimulationResult, simulate
from .scenarios import Scenario, ScenarioConfig


class Method(StrEnum):
    TH = "TH"
    RULE = "RULE"
    MOCK = "MOCK"
    L0 = "L0"
    L1 = "L1"
    L1R = "L1R"
    L2 = "L2"
    L3 = "L3"


BASELINE_METHODS = (Method.TH, Method.RULE)
REAL_LLM_METHODS = (Method.L0, Method.L1)
TRIAL_METHODS = (Method.L2, Method.L3)
REVISION_METHODS = (Method.L1R, *TRIAL_METHODS)


class ControllerConfig(StrictModel):
    reference_setpoint_c: FiniteFloat
    standby_setpoint_c: FiniteFloat
    hysteresis_width_c: FiniteFloat = Field(gt=0)
    preheat_s: NonNegativeInt
    terminal_recovery_s: NonNegativeInt

    @model_validator(mode="after")
    def check_setpoints(self) -> "ControllerConfig":
        if self.standby_setpoint_c > self.reference_setpoint_c:
            raise ValueError("Standby setpoint cannot exceed reference setpoint")
        return self


class ExperimentConfig(StrictModel):
    simulation: SimulationConfig
    scenarios: ScenarioConfig
    controller: ControllerConfig


class Thermostat(StrictModel):
    schedule: Profile[FiniteFloat]
    hysteresis_width_c: FiniteFloat = Field(gt=0)
    max_power_w: FiniteFloat = Field(gt=0)

    @property
    def starts_s(self) -> tuple[int, ...]:
        return self.schedule.starts_s

    @property
    def end_s(self) -> int:
        return self.schedule.end_s

    def power_at(self, time_s: int, temperature_c: float, previous_power_w: float) -> float:
        setpoint_c = self.schedule.at(time_s)
        half_width_c = self.hysteresis_width_c / 2
        if temperature_c <= setpoint_c - half_width_c:
            return self.max_power_w
        if temperature_c >= setpoint_c + half_width_c:
            return 0.0
        return previous_power_w


def baseline_schedule(
    method: Method, scenario: Scenario, config: ControllerConfig
) -> Profile[FiniteFloat]:
    """Maintain the reference setpoint during demand, preheating and terminal recovery."""
    horizon_s = scenario.horizon_s
    reference_c = config.reference_setpoint_c
    if method is Method.TH:
        return Profile[FiniteFloat](
            segments=(Segment[float](start_s=0, end_s=horizon_s, value=reference_c),)
        )

    if method is not Method.RULE:
        raise ValueError(f"{method.value} requires an explicit schedule")

    active = [
        (max(0, segment.start_s - config.preheat_s), segment.end_s)
        for segment in scenario.conditions.segments
        if segment.value.flow_kg_s > 0
    ]
    if config.terminal_recovery_s:
        active.append((max(0, horizon_s - config.terminal_recovery_s), horizon_s))

    merged: list[tuple[int, int]] = []
    for start_s, end_s in sorted(active):
        if merged and start_s <= merged[-1][1]:
            first_s, last_s = merged[-1]
            merged[-1] = first_s, max(last_s, end_s)
        else:
            merged.append((start_s, end_s))

    starts_s = tuple(start for start, _ in merged)
    boundaries = sorted({0, horizon_s, *(time for window in merged for time in window)})
    segments: list[Segment[float]] = []
    for start_s, end_s in zip(boundaries, boundaries[1:], strict=False):
        index = bisect_right(starts_s, start_s) - 1
        heating = index >= 0 and start_s < merged[index][1]
        setpoint_c = reference_c if heating else config.standby_setpoint_c
        segments.append(Segment[float](start_s=start_s, end_s=end_s, value=setpoint_c))
    return Profile[FiniteFloat](segments=tuple(segments))


def simulate_schedule(
    scenario: Scenario,
    schedule: Profile[FiniteFloat],
    config: ControllerConfig,
    step_s: int,
) -> SimulationResult:
    thermostat = Thermostat(
        schedule=schedule,
        hysteresis_width_c=config.hysteresis_width_c,
        max_power_w=scenario.plant.max_power_w,
    )
    return simulate(
        scenario.plant,
        scenario.conditions,
        thermostat,
        initial_temperature_c=scenario.initial_temperature_c,
        step_s=step_s,
    )
