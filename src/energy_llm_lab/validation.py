from enum import StrEnum
from math import exp

from scipy.integrate import solve_ivp

from .config import PlantConfig, StrictModel
from .physics import (
    JOULES_PER_KWH,
    BoundaryConditions,
    Profile,
    ScheduledPower,
    Segment,
    simulate,
    temperature_after,
)

TEMPERATURE_TOLERANCE_C = 1e-7
ENERGY_TOLERANCE_KWH = 1e-8
REFERENCE_RTOL = 1e-11
REFERENCE_ATOL = 1e-12


class CheckName(StrEnum):
    CONSTANT = "insulated_idle"
    HEATING = "insulated_heating"
    COOLING = "analytic_cooling"
    EQUILIBRIUM = "equilibrium_with_flow"
    REFERENCE = "solve_ivp_temperature"
    REFINEMENT = "step_refinement"
    ELECTRICITY = "electricity_kwh"
    BALANCE = "thermal_balance_kwh"


class ValidationCheck(StrictModel):
    name: CheckName
    abs_error: float
    tolerance: float

    @property
    def passed(self) -> bool:
        return self.abs_error <= self.tolerance


def validate_model(plant: PlantConfig) -> tuple[ValidationCheck, ...]:
    initial_c, ambient_c, inlet_c = 65.0, 20.0, 15.0
    power_w, flow_kg_s, duration_s = 4000.0, 0.028, 2707
    idle = BoundaryConditions(flow_kg_s=0.0, ambient_c=ambient_c, inlet_c=inlet_c)
    draw = BoundaryConditions(flow_kg_s=flow_kg_s, ambient_c=ambient_c, inlet_c=inlet_c)
    no_loss = PlantConfig.model_validate(dict(plant, loss_w_k=0.0))
    capacity = plant.thermal_capacity_j_k
    equilibrium_c = (
        plant.efficiency * power_w
        + plant.loss_w_k * ambient_c
        + flow_kg_s * plant.specific_heat_j_kg_k * inlet_c
    ) / (plant.loss_w_k + flow_kg_s * plant.specific_heat_j_kg_k)
    conditions = Profile[BoundaryConditions](
        segments=(Segment[BoundaryConditions](start_s=0, end_s=duration_s, value=draw),)
    )
    power = ScheduledPower(segments=(Segment[float](start_s=0, end_s=duration_s, value=power_w),))
    coarse = simulate(plant, conditions, power, initial_temperature_c=initial_c, step_s=60)
    fine = simulate(plant, conditions, power, initial_temperature_c=initial_c, step_s=15)

    def rhs(time_s: float, state) -> tuple[float, float]:
        temperature_c = state[0]
        removed_w = plant.loss_w_k * (temperature_c - ambient_c) + (
            flow_kg_s * plant.specific_heat_j_kg_k * (temperature_c - inlet_c)
        )
        return (plant.efficiency * power_w - removed_w) / capacity, removed_w / JOULES_PER_KWH

    reference = solve_ivp(
        rhs, (0, duration_s), (initial_c, 0.0), rtol=REFERENCE_RTOL, atol=REFERENCE_ATOL
    )
    if not reference.success:
        raise RuntimeError(reference.message)
    temperature_ref_c, heat_removed_kwh = reference.y[:, -1]
    balance_kwh = (
        plant.efficiency * coarse.energy_kwh
        - heat_removed_kwh
        - capacity * (coarse.end_temperature_c - initial_c) / JOULES_PER_KWH
    )
    cases = (
        (CheckName.CONSTANT, temperature_after(no_loss, idle, initial_c, 0, duration_s), initial_c),
        (
            CheckName.HEATING,
            temperature_after(no_loss, idle, initial_c, power_w, duration_s),
            initial_c + plant.efficiency * power_w * duration_s / capacity,
        ),
        (
            CheckName.COOLING,
            temperature_after(plant, idle, initial_c, 0, duration_s),
            ambient_c + (initial_c - ambient_c) * exp(-plant.loss_w_k * duration_s / capacity),
        ),
        (
            CheckName.EQUILIBRIUM,
            temperature_after(plant, draw, equilibrium_c, power_w, duration_s),
            equilibrium_c,
        ),
        (CheckName.REFERENCE, coarse.end_temperature_c, temperature_ref_c),
        (CheckName.REFINEMENT, coarse.end_temperature_c, fine.end_temperature_c),
    )
    return (
        *(
            ValidationCheck(
                name=name, abs_error=abs(actual - expected), tolerance=TEMPERATURE_TOLERANCE_C
            )
            for name, actual, expected in cases
        ),
        ValidationCheck(
            name=CheckName.ELECTRICITY,
            abs_error=abs(coarse.energy_kwh - power_w * duration_s / JOULES_PER_KWH),
            tolerance=ENERGY_TOLERANCE_KWH,
        ),
        ValidationCheck(
            name=CheckName.BALANCE, abs_error=abs(balance_kwh), tolerance=ENERGY_TOLERANCE_KWH
        ),
    )
