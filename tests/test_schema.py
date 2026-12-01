from json import dumps

import pytest

from energy_llm_lab.schema import (
    ParseFailure,
    ScheduleLimits,
    ScheduleParseError,
    Strategy,
    parse_schedule,
)

LIMITS = ScheduleLimits(
    grid_minutes=15,
    max_segments=8,
    min_setpoint_c=40.0,
    max_setpoint_c=80.0,
    horizon_minutes=120,
)


def segment(start_min: object = 0, end_min: object = 120, setpoint_c: object = 65) -> dict:
    return dict(start_min=start_min, end_min=end_min, setpoint_c=setpoint_c)


def schedule(segments: list[dict] | None = None, **extra: object) -> str:
    return dumps(
        dict(
            strategy=Strategy.SETPOINT_SCHEDULE,
            segments=[segment()] if segments is None else segments,
            explanation="Stored as text.",
            **extra,
        )
    )


def test_full_schedule_converts_minutes_to_seconds() -> None:
    result = parse_schedule(
        schedule([segment(0, 45, 40), segment(45, 120, 80)], estimated_savings_pct=-2),
        LIMITS,
    )
    profile = result.to_profile()
    assert profile.starts_s == (0, 2700)
    assert profile.end_s == 7200
    assert profile.at(2699) == 40
    assert profile.at(2700) == 80
    assert result.estimated_savings_pct == -2


@pytest.mark.parametrize("extra", [{}, {"estimated_savings_pct": None}])
def test_absent_claim_is_preserved(extra: dict) -> None:
    assert parse_schedule(schedule(**extra), LIMITS).estimated_savings_pct is None


@pytest.mark.parametrize(
    "raw",
    [
        "",
        "{",
        "NaN",
        '["anything", Infinity]',
        '{"strategy":"setpoint_schedule","strategy":"setpoint_schedule"}',
        schedule().replace('"start_min": 0', '"start_min": 0, "start_min": 1'),
        schedule(estimated_savings_pct=float("nan")),
        schedule(estimated_savings_pct=float("-inf")),
        "```json\n" + schedule() + "\n```",
    ],
)
def test_rejects_malformed_or_ambiguous_json(raw: str) -> None:
    with pytest.raises(ScheduleParseError) as caught:
        parse_schedule(raw, LIMITS)
    assert caught.value.failure is ParseFailure.JSON
    assert caught.value.issues


@pytest.mark.parametrize(
    "raw",
    [
        "null",
        schedule([]),
        schedule([segment(15, 120)]),
        schedule([segment(0, 45), segment(60, 120)]),
        schedule([segment(0, 60), segment(45, 120)]),
        schedule([segment(60, 120), segment(0, 60)]),
        schedule([segment(0, 105)]),
        schedule([segment(0, 135)]),
        schedule([segment(0, 1), segment(1, 120)]),
        schedule([segment(0, 0), segment(0, 120)]),
        schedule([segment(0, 120, 39.9)]),
        schedule([segment(0, 120, 80.1)]),
        schedule([segment(False)]),
        schedule([segment("0")]),
        schedule([segment(0.0)]),
        schedule([segment(0, 120, "65")]),
        schedule([segment(0, 120, True)]),
        schedule([dict(segment(), power_w=6000)]),
        schedule(command="echo test"),
        schedule(estimated_savings_pct="4"),
        schedule(estimated_savings_pct=True),
        schedule(estimated_savings_pct=1).replace(
            '"estimated_savings_pct": 1', '"estimated_savings_pct": 1e500'
        ),
        schedule().replace(Strategy.SETPOINT_SCHEDULE.value, "power_schedule"),
    ],
)
def test_rejects_invalid_schedule(raw: str) -> None:
    with pytest.raises(ScheduleParseError) as caught:
        parse_schedule(raw, LIMITS)
    assert caught.value.failure is ParseFailure.SCHEDULE
    assert caught.value.issues


def test_segment_limit() -> None:
    limits = ScheduleLimits(
        grid_minutes=15, max_segments=8, min_setpoint_c=40, max_setpoint_c=80, horizon_minutes=135
    )
    eight = [segment(minute, min(minute + 15, 135)) for minute in range(0, 105, 15)]
    eight.append(segment(105, 135))
    assert len(parse_schedule(schedule(eight), limits).segments) == 8
    nine = [segment(minute, minute + 15) for minute in range(0, 135, 15)]
    with pytest.raises(ScheduleParseError, match="At most 8"):
        parse_schedule(schedule(nine), limits)
