from json import dumps
from pathlib import Path
from tomllib import load
from typing import TypeVar

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    FiniteFloat,
    NonNegativeInt,
    PositiveInt,
    model_validator,
)

DEFAULT_PLANT_PATH = Path("configs/plant.toml")
DEFAULT_EXPERIMENT_PATH = Path("configs/experiment.toml")
T = TypeVar("T", bound=BaseModel)


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True, allow_inf_nan=False)


def read_toml(path: Path, model: type[T]) -> T:
    with path.open("rb") as file:
        return model.model_validate_json(dumps(load(file)))


class PlantConfig(StrictModel):
    mass_kg: FiniteFloat = Field(gt=0)
    specific_heat_j_kg_k: FiniteFloat = Field(gt=0)
    efficiency: FiniteFloat = Field(gt=0, le=1)
    loss_w_k: FiniteFloat = Field(ge=0)
    max_power_w: FiniteFloat = Field(gt=0)
    service_min_c: FiniteFloat
    max_temperature_c: FiniteFloat

    @model_validator(mode="after")
    def check_temperature_limits(self) -> "PlantConfig":
        if self.service_min_c >= self.max_temperature_c:
            raise ValueError("Service minimum must be below the maximum temperature")
        return self

    @property
    def thermal_capacity_j_k(self) -> float:
        return self.mass_kg * self.specific_heat_j_kg_k


class PlantDefaults(StrictModel):
    plant: PlantConfig
    initial_temperature_c: FiniteFloat
    ambient_c: FiniteFloat
    inlet_c: FiniteFloat


class SimulationConfig(StrictModel):
    step_s: PositiveInt
    terminal_tolerance_c: FiniteFloat = Field(ge=0)


class Interval(StrictModel):
    start_s: NonNegativeInt
    end_s: PositiveInt

    @model_validator(mode="after")
    def check_interval(self) -> "Interval":
        if self.end_s <= self.start_s:
            raise ValueError("Interval end must be after its start")
        return self
