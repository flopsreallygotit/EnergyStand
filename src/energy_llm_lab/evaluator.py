from enum import StrEnum
from math import expm1, log1p

from pydantic import FiniteFloat

from .config import PlantConfig, SimulationConfig, StrictModel
from .physics import SECONDS_PER_MINUTE, SimulationResult, ThermalStep

PERCENT_SCALE = 100


class Violation(StrEnum):
    POWER = "power"
    OVERHEAT = "overheat"
    SERVICE = "service"
    TERMINAL = "terminal_temperature"


class Feasibility(StrictModel):
    violations: tuple[Violation, ...]
    power_excess_w: FiniteFloat
    overheat_c: FiniteFloat
    service_violation_minutes: FiniteFloat
    terminal_delta_c: FiniteFloat

    @property
    def feasible(self) -> bool:
        return not self.violations


class Evaluation(StrictModel):
    candidate: Feasibility
    baseline: Feasibility
    energy_base_kwh: FiniteFloat
    energy_candidate_kwh: FiniteFloat
    saving_raw_pct: FiniteFloat | None
    saving_feasible_pct: FiniteFloat | None


def _below_threshold_s(step: ThermalStep, plant: PlantConfig) -> float:
    start_c, end_c = step.start_temperature_c, step.end_temperature_c
    threshold_c = plant.service_min_c
    if min(start_c, end_c) >= threshold_c:
        return 0.0

    duration_s = step.end_s - step.start_s
    if max(start_c, end_c) <= threshold_c:
        return float(duration_s)

    # Temperature is monotone on each interval. Invert the exact temperature
    # curve at the threshold using its normalized change between the endpoints.
    rate = (plant.loss_w_k + step.flow_kg_s * plant.specific_heat_j_kg_k) / (
        plant.thermal_capacity_j_k
    )
    fraction = (threshold_c - start_c) / (end_c - start_c)
    crossing_s = -log1p(fraction * expm1(-rate * duration_s)) / rate
    return crossing_s if start_c < threshold_c else duration_s - crossing_s


def assess(
    result: SimulationResult,
    plant: PlantConfig,
    config: SimulationConfig,
    reference_end_c: float,
) -> Feasibility:
    power_excess_w = max(
        0.0, max(max(-step.power_w, step.power_w - plant.max_power_w) for step in result.steps)
    )
    max_c = max(max(step.start_temperature_c, step.end_temperature_c) for step in result.steps)
    overheat_c = max(0.0, max_c - plant.max_temperature_c)
    service_minutes = (
        sum(_below_threshold_s(step, plant) for step in result.steps if step.flow_kg_s > 0)
        / SECONDS_PER_MINUTE
    )
    terminal_delta_c = result.end_temperature_c - reference_end_c

    flags = (
        (Violation.POWER, power_excess_w > 0),
        (Violation.OVERHEAT, overheat_c > 0),
        (Violation.SERVICE, service_minutes > 0),
        (Violation.TERMINAL, abs(terminal_delta_c) > config.terminal_tolerance_c),
    )
    return Feasibility(
        violations=tuple(violation for violation, found in flags if found),
        power_excess_w=power_excess_w,
        overheat_c=overheat_c,
        service_violation_minutes=service_minutes,
        terminal_delta_c=terminal_delta_c,
    )


def evaluate(
    candidate: SimulationResult,
    baseline: SimulationResult,
    plant: PlantConfig,
    config: SimulationConfig,
) -> Evaluation:
    reference_end_c = baseline.end_temperature_c
    candidate_status = assess(candidate, plant, config, reference_end_c)
    baseline_status = assess(baseline, plant, config, reference_end_c)
    base_kwh, candidate_kwh = baseline.energy_kwh, candidate.energy_kwh
    raw_pct = energy_saving_pct(base_kwh, candidate_kwh)
    return Evaluation(
        candidate=candidate_status,
        baseline=baseline_status,
        energy_base_kwh=base_kwh,
        energy_candidate_kwh=candidate_kwh,
        saving_raw_pct=raw_pct,
        saving_feasible_pct=raw_pct
        if candidate_status.feasible and baseline_status.feasible
        else None,
    )


def energy_saving_pct(base_kwh: float, candidate_kwh: float) -> float | None:
    return PERCENT_SCALE * (base_kwh - candidate_kwh) / base_kwh if base_kwh > 0 else None
