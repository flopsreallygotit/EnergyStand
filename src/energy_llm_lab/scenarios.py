from enum import StrEnum
from hashlib import sha256
from pathlib import Path
from random import Random

from pydantic import Field, FiniteFloat, NonNegativeInt, PositiveInt, model_validator

from .config import Interval, PlantConfig, PlantDefaults, SimulationConfig, StrictModel
from .physics import BoundaryConditions, Profile, Segment

DEFAULT_MANIFEST_PATH = Path("data/synthetic/nominal-v1.json")


class Split(StrEnum):
    DEV = "dev"
    TEST = "test"


class Family(StrEnum):
    STEADY_DRAW = "steady-draw"
    TWO_PEAKS = "two-peaks"
    LONG_IDLE = "long-idle"
    INTENSE_DRAW = "intense-draw"
    HIGH_LOSS = "high-loss"
    VARIABLE_TEMPERATURES = "variable-temperatures"


class UniformRange(StrictModel):
    low: FiniteFloat
    high: FiniteFloat

    @model_validator(mode="after")
    def check_bounds(self) -> "UniformRange":
        if self.low > self.high:
            raise ValueError("Range lower bound must not exceed its upper bound")
        return self

    def sample(self, random: Random) -> float:
        return self.low + (self.high - self.low) * random.random()


ZERO_RANGE = UniformRange(low=0, high=0)
UNIT_RANGE = UniformRange(low=1, high=1)


class Period(Interval):
    flow_kg_s: UniformRange = ZERO_RANGE
    ambient_offset_c: UniformRange = ZERO_RANGE
    inlet_offset_c: UniformRange = ZERO_RANGE

    @model_validator(mode="after")
    def check_flow(self) -> "Period":
        if self.flow_kg_s.low < 0:
            raise ValueError("Flow cannot be negative")
        return self


class FamilyRecipe(StrictModel):
    family: Family
    description: str = Field(min_length=1)
    loss_factor: UniformRange = UNIT_RANGE
    periods: tuple[Period, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def check_periods(self) -> "FamilyRecipe":
        previous_end_s = 0
        for period in self.periods:
            if period.start_s < previous_end_s:
                raise ValueError("Recipe periods must be sorted and nonoverlapping")
            previous_end_s = period.end_s
        if self.loss_factor.low < 0:
            raise ValueError("Heat loss multiplier cannot be negative")
        return self


class ScenarioConfig(StrictModel):
    version: str = Field(pattern="^[a-z0-9]+(?:-[a-z0-9]+)*$")
    seed: NonNegativeInt
    horizon_s: PositiveInt
    dev_per_family: PositiveInt
    test_per_family: PositiveInt
    families: tuple[FamilyRecipe, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def check_families(self) -> "ScenarioConfig":
        if {recipe.family for recipe in self.families} != set(Family) or len(self.families) != len(
            Family
        ):
            raise ValueError("Configure each scenario family once")
        if any(recipe.periods[-1].end_s > self.horizon_s for recipe in self.families):
            raise ValueError("Recipe periods must fit the time horizon")
        return self


class Scenario(StrictModel):
    scenario_id: str = Field(pattern="^[a-z0-9]+(?:-[a-z0-9]+)*$")
    seed: NonNegativeInt
    split: Split
    family: Family
    description: str = Field(min_length=1)
    plant: PlantConfig
    initial_temperature_c: FiniteFloat
    conditions: Profile[BoundaryConditions]

    @property
    def horizon_s(self) -> int:
        return self.conditions.end_s


class ScenarioManifest(StrictModel):
    version: str
    seed: NonNegativeInt
    simulation: SimulationConfig
    scenarios: tuple[Scenario, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def check_ids(self) -> "ScenarioManifest":
        if len({scenario.scenario_id for scenario in self.scenarios}) != len(self.scenarios):
            raise ValueError("Scenario identifiers must be unique")
        return self


def generate_manifest(
    defaults: PlantDefaults, config: ScenarioConfig, simulation: SimulationConfig
) -> ScenarioManifest:
    scenarios = tuple(
        _generate_scenario(defaults, config, recipe, split, index)
        for recipe in config.families
        for split, count in (
            (Split.DEV, config.dev_per_family),
            (Split.TEST, config.test_per_family),
        )
        for index in range(1, count + 1)
    )
    return ScenarioManifest(
        version=config.version, seed=config.seed, simulation=simulation, scenarios=scenarios
    )


def _generate_scenario(
    defaults: PlantDefaults, config: ScenarioConfig, recipe: FamilyRecipe, split: Split, index: int
) -> Scenario:
    scenario_id = f"{config.version}-{recipe.family.value}-{split.value}-{index:02d}"
    seed_key = f"{config.seed}:{recipe.family.value}:{split.value}:{index}"
    seed = int.from_bytes(sha256(seed_key.encode()).digest()[:8], "big")
    random = Random(seed)
    plant = PlantConfig.model_validate(
        dict(defaults.plant, loss_w_k=defaults.plant.loss_w_k * recipe.loss_factor.sample(random))
    )
    idle = BoundaryConditions(flow_kg_s=0, ambient_c=defaults.ambient_c, inlet_c=defaults.inlet_c)
    segments: list[Segment[BoundaryConditions]] = []
    end_s = 0
    for period in recipe.periods:
        if period.start_s > end_s:
            segments.append(
                Segment[BoundaryConditions](start_s=end_s, end_s=period.start_s, value=idle)
            )
        conditions = BoundaryConditions(
            flow_kg_s=period.flow_kg_s.sample(random),
            ambient_c=defaults.ambient_c + period.ambient_offset_c.sample(random),
            inlet_c=defaults.inlet_c + period.inlet_offset_c.sample(random),
        )
        segments.append(
            Segment[BoundaryConditions](
                start_s=period.start_s, end_s=period.end_s, value=conditions
            )
        )
        end_s = period.end_s
    if end_s < config.horizon_s:
        segments.append(
            Segment[BoundaryConditions](start_s=end_s, end_s=config.horizon_s, value=idle)
        )
    return Scenario(
        scenario_id=scenario_id,
        seed=seed,
        split=split,
        family=recipe.family,
        description=recipe.description,
        plant=plant,
        initial_temperature_c=defaults.initial_temperature_c,
        conditions=Profile[BoundaryConditions](segments=tuple(segments)),
    )
