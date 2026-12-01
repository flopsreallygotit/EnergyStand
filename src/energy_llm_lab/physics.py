from bisect import bisect_right
from collections.abc import Iterator
from functools import cached_property
from math import expm1
from typing import Generic, Protocol, TypeVar

from pydantic import Field, FiniteFloat, model_validator

from .config import Interval, PlantConfig, StrictModel

JOULES_PER_KWH = 3_600_000
SECONDS_PER_MINUTE = 60
T = TypeVar("T")


class Segment(Interval, Generic[T]):
    value: T


class Profile(StrictModel, Generic[T]):
    segments: tuple[Segment[T], ...] = Field(min_length=1)

    @model_validator(mode="after")
    def check_coverage(self) -> "Profile[T]":
        end_s = 0
        for segment in self.segments:
            if segment.start_s != end_s:
                raise ValueError("Profile must cover time from zero without gaps or overlaps")
            end_s = segment.end_s
        return self

    @cached_property
    def starts_s(self) -> tuple[int, ...]:
        return tuple(segment.start_s for segment in self.segments)

    @property
    def end_s(self) -> int:
        return self.segments[-1].end_s

    def at(self, time_s: int) -> T:
        if not 0 <= time_s < self.end_s:
            raise ValueError("Time is outside the profile")
        return self.segments[bisect_right(self.starts_s, time_s) - 1].value


class BoundaryConditions(StrictModel):
    flow_kg_s: FiniteFloat = Field(ge=0)
    ambient_c: FiniteFloat
    inlet_c: FiniteFloat


class PowerControl(Protocol):
    @property
    def end_s(self) -> int: ...

    @property
    def starts_s(self) -> tuple[int, ...]: ...

    def power_at(self, time_s: int, temperature_c: float, previous_power_w: float) -> float: ...


class ScheduledPower(Profile[FiniteFloat]):
    def power_at(self, time_s: int, temperature_c: float, previous_power_w: float) -> float:
        return self.at(time_s)


class ThermalStep(Interval):
    start_temperature_c: FiniteFloat
    end_temperature_c: FiniteFloat
    power_w: FiniteFloat
    flow_kg_s: FiniteFloat
    ambient_c: FiniteFloat
    inlet_c: FiniteFloat
    cumulative_energy_kwh: FiniteFloat


class SimulationResult(StrictModel):
    steps: tuple[ThermalStep, ...] = Field(min_length=1)

    @property
    def end_temperature_c(self) -> float:
        return self.steps[-1].end_temperature_c

    @property
    def energy_kwh(self) -> float:
        return self.steps[-1].cumulative_energy_kwh


def temperature_after(
    plant: PlantConfig,
    conditions: BoundaryConditions,
    initial_c: float,
    power_w: float,
    duration_s: float,
) -> float:
    flow_conductance = conditions.flow_kg_s * plant.specific_heat_j_kg_k
    rate_c_s = (
        plant.efficiency * power_w
        - plant.loss_w_k * (initial_c - conditions.ambient_c)
        - flow_conductance * (initial_c - conditions.inlet_c)
    ) / plant.thermal_capacity_j_k
    decay = (plant.loss_w_k + flow_conductance) * duration_s / plant.thermal_capacity_j_k
    # expm1 preserves precision near the zero-heat-removal limit.
    response = -expm1(-decay) / decay if decay else 1.0
    return initial_c + rate_c_s * duration_s * response


def simulate(
    plant: PlantConfig,
    conditions: Profile[BoundaryConditions],
    control: PowerControl,
    *,
    initial_temperature_c: float,
    step_s: int,
) -> SimulationResult:
    if step_s <= 0 or control.end_s != conditions.end_s:
        raise ValueError("Step must be positive and control must cover the simulation horizon")
    return SimulationResult(
        steps=tuple(_simulate_steps(plant, conditions, control, initial_temperature_c, step_s))
    )


def _simulate_steps(
    plant: PlantConfig,
    conditions: Profile[BoundaryConditions],
    control: PowerControl,
    temperature_c: float,
    step_s: int,
) -> Iterator[ThermalStep]:
    control_times = set(range(0, conditions.end_s, step_s)).union(control.starts_s)
    times = sorted(control_times.union(conditions.starts_s, (conditions.end_s,)))
    energy_j = power_w = 0.0
    for start_s, end_s in zip(times, times[1:], strict=False):
        if start_s in control_times:
            power_w = control.power_at(start_s, temperature_c, power_w)
        current = conditions.at(start_s)
        duration_s = end_s - start_s
        final_c = temperature_after(plant, current, temperature_c, power_w, duration_s)
        energy_j += power_w * duration_s
        yield ThermalStep(
            start_s=start_s,
            end_s=end_s,
            start_temperature_c=temperature_c,
            end_temperature_c=final_c,
            power_w=power_w,
            flow_kg_s=current.flow_kg_s,
            ambient_c=current.ambient_c,
            inlet_c=current.inlet_c,
            cumulative_energy_kwh=energy_j / JOULES_PER_KWH,
        )
        temperature_c = final_c
