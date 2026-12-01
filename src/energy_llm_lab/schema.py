from enum import StrEnum
from json import loads
from typing import Self

from pydantic import (
    Field,
    FiniteFloat,
    NonNegativeInt,
    PositiveInt,
    ValidationError,
    ValidationInfo,
    model_validator,
)

from .config import StrictModel
from .physics import SECONDS_PER_MINUTE, Profile, Segment

SCHEDULE_VERSION = "setpoint-schedule-v1"


class Strategy(StrEnum):
    SETPOINT_SCHEDULE = "setpoint_schedule"


class ScheduleConfig(StrictModel):
    grid_minutes: PositiveInt
    max_segments: PositiveInt
    min_setpoint_c: FiniteFloat
    max_setpoint_c: FiniteFloat

    @model_validator(mode="after")
    def check_range(self) -> Self:
        if self.min_setpoint_c >= self.max_setpoint_c:
            raise ValueError("Minimum setpoint must be lower than maximum setpoint")
        return self


class ScheduleLimits(ScheduleConfig):
    horizon_minutes: PositiveInt

    @model_validator(mode="after")
    def check_grid(self) -> Self:
        if self.horizon_minutes % self.grid_minutes:
            raise ValueError("Simulation horizon must be a multiple of the schedule grid")
        return self


def schedule_limits(
    config: ScheduleConfig, horizon_s: int, reference_setpoint_c: float
) -> ScheduleLimits:
    horizon_minutes, remainder = divmod(horizon_s, SECONDS_PER_MINUTE)
    if remainder:
        raise ValueError("Scenario horizon must be a whole number of minutes")
    limits = ScheduleLimits(**config.model_dump(), horizon_minutes=horizon_minutes)
    if not limits.min_setpoint_c <= reference_setpoint_c <= limits.max_setpoint_c:
        raise ValueError("Reference setpoint must be inside the configured schedule limits")
    return limits


class SetpointSegment(StrictModel):
    start_min: NonNegativeInt
    end_min: PositiveInt
    setpoint_c: FiniteFloat

    @model_validator(mode="after")
    def check_interval(self) -> Self:
        if self.end_min <= self.start_min:
            raise ValueError("Segment end must be after its start")
        return self


class ActionSchedule(StrictModel):
    strategy: Strategy
    segments: tuple[SetpointSegment, ...] = Field(min_length=1)
    estimated_savings_pct: FiniteFloat | None = None
    explanation: str = Field(min_length=1)

    @model_validator(mode="after")
    def check_schedule(self, info: ValidationInfo) -> Self:
        limits: ScheduleLimits | None = info.context
        end_min = 0
        if limits and len(self.segments) > limits.max_segments:
            raise ValueError(f"At most {limits.max_segments} segments are allowed")
        for segment in self.segments:
            if segment.start_min != end_min:
                raise ValueError(f"Segments must be contiguous and ordered at minute {end_min}")
            end_min = segment.end_min
            if limits:
                if segment.start_min % limits.grid_minutes or end_min % limits.grid_minutes:
                    raise ValueError(f"Segment endpoints must align to {limits.grid_minutes} min")
                if not limits.min_setpoint_c <= segment.setpoint_c <= limits.max_setpoint_c:
                    raise ValueError(
                        f"Setpoint at minute {segment.start_min} is outside "
                        f"[{limits.min_setpoint_c}, {limits.max_setpoint_c}] °C"
                    )
        if limits and end_min != limits.horizon_minutes:
            raise ValueError(f"Schedule must cover exactly {limits.horizon_minutes} min")
        return self

    def to_profile(self) -> Profile[FiniteFloat]:
        return Profile[FiniteFloat](
            segments=tuple(
                Segment[float](
                    start_s=segment.start_min * SECONDS_PER_MINUTE,
                    end_s=segment.end_min * SECONDS_PER_MINUTE,
                    value=segment.setpoint_c,
                )
                for segment in self.segments
            )
        )


class ParseFailure(StrEnum):
    JSON = "invalid_json"
    SCHEDULE = "invalid_schedule"


class ParseIssue(StrictModel):
    location: tuple[str | int, ...] = ()
    message: str


class ScheduleParseError(ValueError):
    def __init__(self, failure: ParseFailure, issues: tuple[ParseIssue, ...]) -> None:
        super().__init__(issues[0].message)
        self.failure = failure
        self.issues = issues


def _unique_object(items: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in items:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def _reject_constant(token: str) -> None:
    raise ValueError(f"Non-JSON number: {token}")


def parse_schedule(raw_text: str, limits: ScheduleLimits) -> ActionSchedule:
    try:
        loads(raw_text, object_pairs_hook=_unique_object, parse_constant=_reject_constant)
    except (ValueError, RecursionError) as error:
        raise ScheduleParseError(ParseFailure.JSON, (ParseIssue(message=str(error)),)) from error
    try:
        return ActionSchedule.model_validate_json(raw_text, context=limits)
    except ValidationError as error:
        issues = tuple(
            ParseIssue(location=issue["loc"], message=issue["msg"])
            for issue in error.errors(include_input=False, include_context=False, include_url=False)
        )
        raise ScheduleParseError(ParseFailure.SCHEDULE, issues) from error
