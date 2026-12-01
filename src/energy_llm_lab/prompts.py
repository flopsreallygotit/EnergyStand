from enum import StrEnum
from json import dumps

from pydantic import FiniteFloat

from .config import PlantConfig, SimulationConfig, StrictModel
from .controllers import REVISION_METHODS, ControllerConfig, Method
from .physics import SECONDS_PER_MINUTE
from .scenarios import Scenario
from .schema import (
    SCHEDULE_VERSION,
    ActionSchedule,
    ScheduleConfig,
    ScheduleLimits,
    Strategy,
    schedule_limits,
)
from .trial import BaselineContext, TrialResult

MOCK_PROMPT_VERSION = "mock-nominal-v1"
REAL_PROMPT_VERSIONS = {
    Method.L0: "l0-nominal-v2",
    Method.L1: "l1-nominal-v2",
    Method.L1R: "l1r-nominal-v1",
    Method.L2: "l2-nominal-v1",
    Method.L3: "l3-nominal-baselines-v2",
}
RESPONSE_RETRY_VERSION = "response-retry-v1"
RESPONSE_RETRY_REQUEST = (
    "Предыдущий ответ не прошёл проверку формата. Выполните исходную задачу заново. "
    "Верните один полный объект JSON. Проверьте число сегментов, кратность границ, "
    "непрерывное покрытие горизонта и диапазон уставок по исходным требованиям."
)
REVISION_REQUEST = (
    "Пересмотрите расписание с учётом исходных требований. "
    "Проверьте покрытие горизонта, границы сегментов и физические ограничения. "
    "Можно сохранить прежнее расписание, если правки не нужны. "
    "Верните один полный объект JSON по исходному контракту."
)
BASELINE_CONTEXT_INTRO = (
    "\nРезультаты TH и RULE на тех же номинальных входах. "
    "TH — опорный термостат, RULE — правило по расписанию расхода воды. "
    "Используйте данные как ориентир и проверьте собственное расписание по исходным требованиям. "
    "Поле schedule_matches_contract показывает, можно ли вернуть расписание без правок формата. "
    "Поле feasible показывает соблюдение физических ограничений в номинальном расчёте.\n"
)
BASELINE_CONTEXT_OUTRO = (
    "\nДанные strategies закончились. Теперь составьте своё расписание. "
    "Корневые поля ответа — strategy, segments, explanation и необязательное estimated_savings_pct."
)

REAL_SYSTEM_PROMPT = (
    "Предложите расписание температурных уставок для учебной модели бака горячей воды. "
    "Цель — сократить расход электроэнергии относительно постоянной опорной уставки, "
    "сохраняя требуемый нагрев при расходе воды и сопоставимую конечную температуру. "
    "При отсутствии обоснованной оценки экономии укажите null. "
    "Верните ровно один объект JSON, без Markdown и текста вне объекта. "
    f'Поле "strategy" всегда имеет значение "{Strategy.SETPOINT_SCHEDULE.value}". '
    'Поле "segments" содержит объекты с целыми "start_min", "end_min" и числом "setpoint_c". '
    "Начните с минуты 0, покрывайте весь горизонт без пропусков и перекрытий, "
    "соблюдайте шаг границ, диапазон уставок и предельное число сегментов. "
    'Поле "explanation" — короткое объяснение по-русски. '
    'Поле "estimated_savings_pct" — процент экономии или null. '
    "Если уставка постоянная, достаточно одного сегмента. "
    "Объединяйте соседние сегменты с одинаковой уставкой."
)

PHYSICAL_CONTEXT = (
    "Бак идеально перемешан. Нагреватель управляется термостатом с гистерезисом "
    "относительно заданной уставки. При расходе горячей воды поступает столько же холодной. "
    "Тепловой баланс: m*c_p*dT/dt = eta*P - UA*(T-T_amb) - m_dot*c_p*(T-T_in). "
    "Электроэнергия в кВт·ч равна сумме P[Вт]*dt[с]/3600000. "
    "Температура должна быть не ниже service_min_c при положительном расходе и не выше "
    "max_temperature_c на всём горизонте. Абсолютная разность конечных температур "
    "относительно опорной стратегии не должна превышать terminal_tolerance_c."
)

SYSTEM_PROMPT = (
    "Propose a temperature setpoint schedule for the synthetic hot-water tank. "
    "Return exactly one JSON object following the supplied setpoint schedule contract. "
    "Use null if a numerical savings estimate is unavailable.\n"
    + dumps(ActionSchedule.model_json_schema(), sort_keys=True)
)


class Role(StrEnum):
    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"


class Message(StrictModel):
    role: Role
    content: str


class PromptInput(StrictModel):
    scenario: Scenario
    reference_setpoint_c: FiniteFloat
    schedule_version: str = SCHEDULE_VERSION
    limits: ScheduleLimits


def make_mock_prompt(
    scenario: Scenario, schedule: ScheduleConfig, reference_setpoint_c: float
) -> tuple[tuple[Message, ...], ScheduleLimits]:
    limits = schedule_limits(schedule, scenario.horizon_s, reference_setpoint_c)
    inputs = PromptInput(
        scenario=scenario,
        limits=limits,
        reference_setpoint_c=reference_setpoint_c,
    )
    return (
        Message(role=Role.SYSTEM, content=SYSTEM_PROMPT),
        Message(role=Role.USER, content=inputs.model_dump_json()),
    ), limits


class DemandInterval(StrictModel):
    start_min: FiniteFloat
    end_min: FiniteFloat
    flow_kg_s: FiniteFloat


class OperatingInterval(DemandInterval):
    ambient_c: FiniteFloat
    inlet_c: FiniteFloat


class NominalPromptInput(StrictModel):
    limits: ScheduleLimits
    initial_temperature_c: FiniteFloat
    reference_setpoint_c: FiniteFloat
    hot_water_demand: tuple[DemandInterval, ...]


class PhysicalPromptInput(StrictModel):
    plant: PlantConfig
    simulation: SimulationConfig
    hysteresis_width_c: FiniteFloat
    operating_intervals: tuple[OperatingInterval, ...]


def make_nominal_prompt(
    method: Method,
    scenario: Scenario,
    schedule: ScheduleConfig,
    controller: ControllerConfig,
    simulation: SimulationConfig,
    *,
    baseline_context: BaselineContext | None = None,
) -> tuple[tuple[Message, ...], ScheduleLimits]:
    limits = schedule_limits(schedule, scenario.horizon_s, controller.reference_setpoint_c)
    demand = tuple(
        DemandInterval(
            start_min=segment.start_s / SECONDS_PER_MINUTE,
            end_min=segment.end_s / SECONDS_PER_MINUTE,
            flow_kg_s=segment.value.flow_kg_s,
        )
        for segment in scenario.conditions.segments
        if segment.value.flow_kg_s > 0
    )
    inputs = NominalPromptInput(
        limits=limits,
        initial_temperature_c=scenario.initial_temperature_c,
        reference_setpoint_c=controller.reference_setpoint_c,
        hot_water_demand=demand,
    )
    user_prompt = "Номинальные входные данные:\n" + inputs.model_dump_json()
    if method in (Method.L1, *REVISION_METHODS):
        operating_intervals = tuple(
            OperatingInterval(
                start_min=segment.start_s / SECONDS_PER_MINUTE,
                end_min=segment.end_s / SECONDS_PER_MINUTE,
                flow_kg_s=segment.value.flow_kg_s,
                ambient_c=segment.value.ambient_c,
                inlet_c=segment.value.inlet_c,
            )
            for segment in scenario.conditions.segments
        )
        physical_data = PhysicalPromptInput(
            plant=scenario.plant,
            simulation=simulation,
            hysteresis_width_c=controller.hysteresis_width_c,
            operating_intervals=operating_intervals,
        )
        user_prompt += (
            f"\n{PHYSICAL_CONTEXT}\nПараметры и профили установки:\n"
            + physical_data.model_dump_json()
        )
    if method is Method.L3:
        if baseline_context is None:
            raise ValueError("L3 requires the nominal TH and RULE results")
        user_prompt += (
            BASELINE_CONTEXT_INTRO + baseline_context.model_dump_json() + BASELINE_CONTEXT_OUTRO
        )
    user_prompt += (
        f"\nПоследний end_min обязан быть равен {limits.horizon_minutes}, "
        "даже если расход горячей воды закончился раньше. "
        f"Допустимо от 1 до {limits.max_segments} сегментов."
    )

    return (
        Message(role=Role.SYSTEM, content=REAL_SYSTEM_PROMPT),
        Message(role=Role.USER, content=user_prompt),
    ), limits


def make_revision_prompt(
    original: tuple[Message, ...], previous_text: str | None, trial: TrialResult | None
) -> tuple[Message, ...]:
    request = REVISION_REQUEST
    if trial is not None:
        request += "\nДанные пробной симуляции предыдущего расписания:\n" + trial.model_dump_json()
    if previous_text:
        return (
            *original,
            Message(role=Role.ASSISTANT, content=previous_text),
            Message(role=Role.USER, content=request),
        )
    latest = original[-1]
    return (
        *original[:-1],
        Message(
            role=latest.role, content=f"{latest.content}\nПредыдущий ответ отсутствует.\n{request}"
        ),
    )
