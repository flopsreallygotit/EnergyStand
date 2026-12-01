from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass, field
from hashlib import sha256
from itertools import groupby
from pathlib import Path
from threading import Lock
from time import perf_counter
from typing import TextIO, TypeVar

import httpx
from pydantic import FiniteFloat, NonNegativeFloat, NonNegativeInt, PositiveInt

from .baselines import (
    CONFIG_FILENAME,
    MANIFEST_FILENAME,
    RUN_README_FILENAME,
    TRAJECTORIES_DIRNAME,
    CaseMetrics,
    ResolvedRun,
    baseline_metrics,
    case_from_evaluation,
    prepare_run,
    selected_scenarios,
    write_csv,
    write_metrics,
)
from .config import SimulationConfig, StrictModel
from .controllers import (
    BASELINE_METHODS,
    REVISION_METHODS,
    TRIAL_METHODS,
    ControllerConfig,
    Method,
    simulate_schedule,
)
from .curl_transport import CurlTransport
from .evaluator import evaluate
from .llm_client import (
    DEFAULT_RESPONSE_RETRIES,
    MAX_REVISIONS,
    GenerationFailure,
    LLMResponse,
    MockConfig,
    MockLLM,
    MockMode,
    OpenAICompatibleLLM,
    OpenAIConfig,
    Transport,
)
from .physics import SimulationResult
from .prompts import (
    MOCK_PROMPT_VERSION,
    REAL_PROMPT_VERSIONS,
    RESPONSE_RETRY_REQUEST,
    RESPONSE_RETRY_VERSION,
    Message,
    Role,
    make_mock_prompt,
    make_nominal_prompt,
    make_revision_prompt,
)
from .scenarios import Scenario, ScenarioManifest, Split
from .schema import (
    SCHEDULE_VERSION,
    ActionSchedule,
    ParseFailure,
    ParseIssue,
    ScheduleLimits,
    ScheduleParseError,
    parse_schedule,
    schedule_limits,
)
from .trial import TrialResult, make_baseline_context, simulate_candidate

PROMPTS_FILENAME = "prompts.jsonl"
RESPONSES_FILENAME = "responses.jsonl"
RESPONSE_RETRIES_FILENAME = "response_retries.jsonl"
CANDIDATES_FILENAME = "candidate_actions.jsonl"
REVISIONS_FILENAME = "revision_metrics.csv"
BASELINE_CONTEXT_FILENAME = "baseline_context.jsonl"
OFFLINE_METHODS = (*BASELINE_METHODS, Method.MOCK)
Record = TypeVar("Record", bound=StrictModel)


class Attempt(StrictModel):
    scenario_id: str
    replicate: PositiveInt
    fixture: MockMode | None = None
    method: Method = Method.MOCK
    revision: NonNegativeInt = 0


class PromptRecord(StrictModel):
    attempt: Attempt
    model_id: str
    prompt_version: str
    messages: tuple[Message, ...]
    seed: NonNegativeInt | None = None


class ResponseRecord(StrictModel):
    attempt: Attempt
    model_id: str
    prompt_version: str
    latency_s: FiniteFloat
    response: LLMResponse


class ResponseRetryRecord(StrictModel):
    index: NonNegativeInt
    policy_version: str = RESPONSE_RETRY_VERSION
    prompt: PromptRecord
    response: ResponseRecord


class TrialRecord(StrictModel):
    result: TrialResult
    latency_s: NonNegativeFloat


class BaselineContextPreparation(StrictModel):
    scenario_id: str
    simulations: PositiveInt
    latency_s: NonNegativeFloat


class CandidateRecord(StrictModel):
    attempt: Attempt
    schedule_version: str = SCHEDULE_VERSION
    parse_ok: bool
    action: ActionSchedule | None = None
    failure: GenerationFailure | ParseFailure | None = None
    issues: tuple[ParseIssue, ...] = ()
    trial: TrialRecord | None = None


class RevisionMetrics(CaseMetrics):
    revision: NonNegativeInt
    trial_latency_s: NonNegativeFloat | None = None


@dataclass
class _AttemptLogs:
    prompts: TextIO
    responses: TextIO
    candidates: TextIO
    response_retries: TextIO | None = None
    baseline_context: TextIO | None = None
    lock: Lock = field(default_factory=Lock)

    def write(self, file: TextIO, record: StrictModel) -> None:
        with self.lock:
            _write_record(file, record)


def _case_attempts(scenario: Scenario, config: MockConfig | OpenAIConfig) -> Iterator[Attempt]:
    if isinstance(config, MockConfig):
        for replicate, mode in enumerate(config.modes, start=1):
            yield Attempt(scenario_id=scenario.scenario_id, replicate=replicate, fixture=mode)
        return
    for method in config.methods:
        for replicate in range(1, config.replicates + 1):
            yield Attempt(scenario_id=scenario.scenario_id, replicate=replicate, method=method)


def _revisions(attempt: Attempt, config: MockConfig | OpenAIConfig) -> Iterator[Attempt]:
    count = config.revision_count(attempt.method) if isinstance(config, OpenAIConfig) else 0
    for revision in range(count + 1):
        yield attempt.model_copy(update={"revision": revision})


def _needs_trial(candidate: CandidateRecord, config: MockConfig | OpenAIConfig) -> bool:
    return (
        isinstance(config, OpenAIConfig)
        and candidate.attempt.method in TRIAL_METHODS
        and candidate.attempt.revision < config.revisions
        and candidate.action is not None
    )


def _candidate(record: ResponseRecord, limits: ScheduleLimits) -> CandidateRecord:
    raw_text = record.response.raw_text
    if raw_text is None:
        return CandidateRecord(
            attempt=record.attempt, parse_ok=False, failure=record.response.failure
        )
    try:
        action = parse_schedule(raw_text, limits)
    except ScheduleParseError as error:
        return CandidateRecord(
            attempt=record.attempt, parse_ok=False, failure=error.failure, issues=error.issues
        )
    return CandidateRecord(attempt=record.attempt, parse_ok=True, action=action)


def _retryable_response(candidate: CandidateRecord) -> bool:
    return isinstance(candidate.failure, ParseFailure) or (
        candidate.failure is GenerationFailure.INVALID_API_RESPONSE
    )


def _retry_prompt(original: PromptRecord, index: int, replicates: int) -> PromptRecord:
    assert original.seed is not None
    reminder = Message(role=Role.USER, content=RESPONSE_RETRY_REQUEST)
    return original.model_copy(
        update={
            "messages": (*original.messages, reminder),
            "seed": original.seed + index * (MAX_REVISIONS + 1) * replicates,
        }
    )


def _generate_candidate(
    client: MockLLM | OpenAICompatibleLLM,
    prompt: PromptRecord,
    limits: ScheduleLimits,
    logs: _AttemptLogs,
) -> tuple[ResponseRecord, CandidateRecord]:
    record = _generate(client, prompt)
    candidate = _candidate(record, limits)
    if not isinstance(client, OpenAICompatibleLLM) or not client.config.response_retries:
        return record, candidate
    if not _retryable_response(candidate):
        return record, candidate

    assert logs.response_retries is not None
    logs.write(logs.response_retries, ResponseRetryRecord(index=0, prompt=prompt, response=record))
    for index in range(1, client.config.response_retries + 1):
        retry = _retry_prompt(prompt, index, client.config.replicates)
        record = _generate(client, retry)
        candidate = _candidate(record, limits)
        logs.write(
            logs.response_retries, ResponseRetryRecord(index=index, prompt=retry, response=record)
        )
        if not _retryable_response(candidate):
            break
    return record, candidate


def _write_record(file: TextIO, record: StrictModel) -> None:
    file.write(record.model_dump_json() + "\n")


def _read_records(path: Path, model: type[Record]) -> Iterator[Record]:
    with path.open(encoding="utf-8") as file:
        for line in file:
            yield model.model_validate_json(line)


def run_mock(
    manifest: ScenarioManifest,
    controller: ControllerConfig,
    config: MockConfig,
    output_root: Path,
    split: Split,
) -> Path:
    path = _run_llm(manifest, controller, output_root, split, MockLLM(config))
    (path / RUN_README_FILENAME).write_text(
        "# Offline MockLLM run\n\n"
        "Synthetic fixtures cover valid schedules, physical violations, missing claims, "
        "invalid JSON, invalid schemas and timeouts. "
        "These counts describe the configured fixtures.\n\n"
        "TH and RULE run once per scenario. A missing candidate energy indicates there "
        "was no schedule to simulate. Parse and claim coverage use all MockLLM attempts. "
        "Token counts are unavailable. Recalculate with `energy-llm-lab evaluate`.\n",
        encoding="utf-8",
    )
    return path


def run_openai(
    manifest: ScenarioManifest,
    controller: ControllerConfig,
    config: OpenAIConfig,
    output_root: Path,
    split: Split,
) -> Path:
    if "response_retries" not in config.model_fields_set:
        config = config.model_copy(update={"response_retries": DEFAULT_RESPONSE_RETRIES})
    transport = None
    if config.transport is Transport.CURL:
        transport = CurlTransport(config)
    with httpx.Client(trust_env=False, transport=transport) as http:
        client = OpenAICompatibleLLM(config, http)
        path = _run_llm(manifest, controller, output_root, split, client)

    (path / RUN_README_FILENAME).write_text(
        f"# LLM run ({split.value})\n\n"
        "Paired requests on synthetic scenarios, with TH and RULE as controls. "
        "The independent evaluator accounts for all attempts including failures. "
        "When revisions are configured, the final response determines the case outcome "
        "and revision_metrics.csv records each version. "
        "If response retries are enabled, response_retries.jsonl records each retried generation. "
        "Recalculate with `energy-llm-lab evaluate`.\n",
        encoding="utf-8",
    )
    return path


def _run_llm(
    manifest: ScenarioManifest,
    controller: ControllerConfig,
    output_root: Path,
    split: Split,
    client: MockLLM | OpenAICompatibleLLM,
) -> Path:
    scenarios = selected_scenarios(manifest, split)
    config = client.config
    if isinstance(config, OpenAIConfig):
        per_scenario = sum(1 + config.revision_count(method) for method in config.methods)
        requests = len(scenarios) * per_scenario * config.replicates
        if requests > config.max_requests:
            raise ValueError(
                f"{requests} requests exceed the configured limit of {config.max_requests}"
            )
    path = prepare_run(
        manifest,
        controller,
        output_root,
        split,
        mock=config if isinstance(config, MockConfig) else None,
        openai=config if isinstance(config, OpenAIConfig) else None,
    )
    retry_log = nullcontext(None)
    if isinstance(config, OpenAIConfig) and config.response_retries:
        retry_log = (path / RESPONSE_RETRIES_FILENAME).open("x", encoding="utf-8", buffering=1)
    context_log = nullcontext(None)
    if isinstance(config, OpenAIConfig) and Method.L3 in config.methods:
        context_path = path / BASELINE_CONTEXT_FILENAME
        context_log = context_path.open("x", encoding="utf-8", buffering=1)
    with (
        retry_log as response_retries,
        context_log as context_preparations,
        (path / PROMPTS_FILENAME).open("x", encoding="utf-8", buffering=1) as prompts,
        (path / RESPONSES_FILENAME).open("x", encoding="utf-8", buffering=1) as responses,
        (path / CANDIDATES_FILENAME).open("x", encoding="utf-8", buffering=1) as candidates,
    ):
        logs = _AttemptLogs(prompts, responses, candidates, response_retries, context_preparations)

        def run_scenario(scenario: Scenario) -> None:
            _run_scenario(scenario, controller, manifest.simulation, client, logs)

        workers = config.workers if isinstance(config, OpenAIConfig) else 1
        if workers == 1:
            for scenario in scenarios:
                run_scenario(scenario)
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                for _ in pool.map(run_scenario, scenarios):
                    pass

    evaluate_run(path)
    return path


def _run_scenario(
    scenario: Scenario,
    controller: ControllerConfig,
    simulation: SimulationConfig,
    client: MockLLM | OpenAICompatibleLLM,
    logs: _AttemptLogs,
) -> None:
    config = client.config
    baseline_context = None
    if isinstance(config, OpenAIConfig) and Method.L3 in config.methods:
        started = perf_counter()
        baseline_context = make_baseline_context(scenario, config.schedule, controller, simulation)
        assert logs.baseline_context is not None
        logs.write(
            logs.baseline_context,
            BaselineContextPreparation(
                scenario_id=scenario.scenario_id,
                simulations=len(baseline_context.strategies),
                latency_s=perf_counter() - started,
            ),
        )
    for initial in _case_attempts(scenario, config):
        if initial.method is Method.MOCK:
            original, limits = make_mock_prompt(
                scenario, config.schedule, controller.reference_setpoint_c
            )
            version = MOCK_PROMPT_VERSION
        else:
            original, limits = make_nominal_prompt(
                initial.method,
                scenario,
                config.schedule,
                controller,
                simulation,
                baseline_context=baseline_context,
            )
            version = REAL_PROMPT_VERSIONS[initial.method]
        revision_count = (
            config.revision_count(initial.method) if isinstance(config, OpenAIConfig) else 0
        )
        messages = original
        for attempt in _revisions(initial, config):
            seed = None
            if isinstance(config, OpenAIConfig):
                seed = config.seed + attempt.replicate - 1
                seed += attempt.revision * config.replicates
            prompt = PromptRecord(
                attempt=attempt,
                model_id=client.model_id,
                prompt_version=version,
                messages=messages,
                seed=seed,
            )
            logs.write(logs.prompts, prompt)
            record, candidate = _generate_candidate(client, prompt, limits, logs)
            logs.write(logs.responses, record)
            trial = None
            if _needs_trial(candidate, config):
                assert candidate.action is not None
                started = perf_counter()
                trial = simulate_candidate(
                    candidate.action, scenario, config.schedule, controller, simulation
                )
                candidate = candidate.model_copy(
                    update={"trial": TrialRecord(result=trial, latency_s=perf_counter() - started)}
                )
            logs.write(logs.candidates, candidate)
            if attempt.revision < revision_count:
                messages = make_revision_prompt(original, record.response.raw_text, trial)


def _generate(client: MockLLM | OpenAICompatibleLLM, prompt: PromptRecord) -> ResponseRecord:
    started = perf_counter()
    if isinstance(client, MockLLM):
        assert prompt.attempt.fixture is not None
        response = client.generate(prompt.messages, prompt.attempt.fixture)
    else:
        assert prompt.seed is not None
        response = client.generate(prompt.messages, prompt.seed)
    return ResponseRecord(
        attempt=prompt.attempt,
        model_id=prompt.model_id,
        prompt_version=prompt.prompt_version,
        latency_s=perf_counter() - started,
        response=response,
    )


def load_run_inputs(path: Path) -> tuple[ResolvedRun, tuple[Scenario, ...]]:
    resolved = ResolvedRun.model_validate_json((path / CONFIG_FILENAME).read_bytes())
    manifest_bytes = (path / MANIFEST_FILENAME).read_bytes()
    if sha256(manifest_bytes).hexdigest() != resolved.scenario_manifest_sha256:
        raise ValueError("Saved scenario manifest does not match its recorded digest")
    manifest = ScenarioManifest.model_validate_json(manifest_bytes)
    if manifest.simulation != resolved.simulation:
        raise ValueError("Saved simulation settings differ from the scenario manifest")
    return resolved, selected_scenarios(manifest, resolved.split)


def expected_attempts(
    scenarios: tuple[Scenario, ...], config: MockConfig | OpenAIConfig
) -> tuple[Attempt, ...]:
    return tuple(
        attempt
        for scenario in scenarios
        for initial in _case_attempts(scenario, config)
        for attempt in _revisions(initial, config)
    )


def evaluate_run(path: Path) -> None:
    """Rebuild metrics and trajectories from archived inputs without generating responses."""
    resolved, scenarios = load_run_inputs(path)
    config = resolved.mock or resolved.openai
    if config is None:
        raise ValueError("Expected an LLM run directory")
    responses = tuple(_read_records(path / RESPONSES_FILENAME, ResponseRecord))
    candidates = tuple(_read_records(path / CANDIDATES_FILENAME, CandidateRecord))
    expected = expected_attempts(scenarios, config)
    responses = _ordered_attempt_records(responses, expected)
    candidates = _ordered_attempt_records(candidates, expected)

    records: dict[str, list[tuple[ResponseRecord, CandidateRecord]]] = {}
    limits_by_scenario = {
        scenario.scenario_id: schedule_limits(
            config.schedule, scenario.horizon_s, resolved.controller.reference_setpoint_c
        )
        for scenario in scenarios
    }
    retry_history = (
        _load_response_retries(path, config, responses, limits_by_scenario)
        if isinstance(config, OpenAIConfig) and config.response_retries
        else {}
    )
    for response, candidate in zip(responses, candidates, strict=True):
        scenario_id = response.attempt.scenario_id
        parsed = _candidate(response, limits_by_scenario[scenario_id])
        if candidate.model_copy(update={"trial": None}) != parsed:
            raise ValueError(f"Saved candidate differs from its raw response: {response.attempt}")
        if (candidate.trial is not None) != _needs_trial(parsed, config):
            raise ValueError(f"Unexpected trial records for attempt: {response.attempt}")
        records.setdefault(scenario_id, []).append((response, candidate))

    cases: list[CaseMetrics] = []
    revision_rows: list[RevisionMetrics] = []
    for scenario in scenarios:
        baseline_cases, reference = baseline_metrics(
            scenario, resolved.controller, resolved.simulation, path, resolved.run_id
        )
        cases.extend(baseline_cases)

        def case_key(pair: tuple[ResponseRecord, CandidateRecord]) -> tuple[Method, int]:
            attempt = pair[0].attempt
            return attempt.method, attempt.replicate

        for (method, _), group in groupby(records[scenario.scenario_id], case_key):
            history = tuple(group)
            results = [
                _evaluate_candidate(
                    path,
                    resolved,
                    scenario,
                    baseline_cases[0],
                    reference,
                    response,
                    candidate,
                    previous_responses=retry_history.get(response.attempt, ()),
                    save_trajectory=index == len(history) - 1,
                )
                for index, (response, candidate) in enumerate(history)
            ]
            if method in REVISION_METHODS:
                for result, (_, candidate) in zip(results, history, strict=True):
                    revision_rows.append(
                        RevisionMetrics(
                            **result.model_dump(),
                            revision=candidate.attempt.revision,
                            trial_latency_s=candidate.trial.latency_s if candidate.trial else None,
                        )
                    )
            cases.append(_final_case(results))
    methods = (
        OFFLINE_METHODS if isinstance(config, MockConfig) else (*BASELINE_METHODS, *config.methods)
    )
    write_metrics(path, cases, methods)
    if revision_rows:
        write_csv(path / REVISIONS_FILENAME, revision_rows)


def _load_response_retries(
    path: Path,
    config: OpenAIConfig,
    responses: tuple[ResponseRecord, ...],
    limits_by_scenario: dict[str, ScheduleLimits],
) -> dict[Attempt, tuple[ResponseRecord, ...]]:
    prompts = _ordered_attempt_records(
        tuple(_read_records(path / PROMPTS_FILENAME, PromptRecord)),
        tuple(response.attempt for response in responses),
    )
    grouped: dict[Attempt, list[ResponseRetryRecord]] = {}
    for retry in _read_records(path / RESPONSE_RETRIES_FILENAME, ResponseRetryRecord):
        grouped.setdefault(retry.prompt.attempt, []).append(retry)
    history: dict[Attempt, tuple[ResponseRecord, ...]] = {}
    for prompt, final in zip(prompts, responses, strict=True):
        attempt = prompt.attempt
        limits = limits_by_scenario[attempt.scenario_id]
        retries = sorted(grouped.pop(attempt, []), key=lambda row: row.index)
        count = len(retries) - 1 if retries else 0
        final_retryable = _retryable_response(_candidate(final, limits))
        if (retries and not 1 <= count <= config.response_retries) or (
            final_retryable and count != config.response_retries
        ):
            raise ValueError(f"Incomplete or excessive response retries for {attempt}")
        for index, row in enumerate(retries):
            expected = _retry_prompt(prompt, index, config.replicates) if index else prompt
            if (
                row.index != index
                or row.prompt != expected
                or row.policy_version != RESPONSE_RETRY_VERSION
                or (row.response.attempt, row.response.model_id, row.response.prompt_version)
                != (attempt, prompt.model_id, prompt.prompt_version)
                or (index < count and not _retryable_response(_candidate(row.response, limits)))
                or (index == count and row.response != final)
            ):
                raise ValueError(f"Invalid response retry history for {attempt}")
        if retries:
            history[attempt] = tuple(row.response for row in retries[:-1])
    if grouped:
        raise ValueError("Response retries contain unknown attempts")
    return history


AttemptRecord = TypeVar("AttemptRecord", ResponseRecord, CandidateRecord, PromptRecord)


def _ordered_attempt_records(
    records: tuple[AttemptRecord, ...], expected: tuple[Attempt, ...]
) -> tuple[AttemptRecord, ...]:
    by_attempt = {record.attempt: record for record in records}
    if len(records) != len(expected) or by_attempt.keys() != set(expected):
        raise ValueError("Saved attempt records are missing, duplicated or unexpected")
    return tuple(by_attempt[attempt] for attempt in expected)


def _sum_tokens(counts: Iterator[int | None]) -> int | None:
    total = 0
    for count in counts:
        if count is None:
            return None
        total += count
    return total


def _final_case(results: list[CaseMetrics]) -> CaseMetrics:
    last = results[-1]
    if len(results) == 1:
        return last
    return last.model_copy(
        update={
            "latency_s": sum(row.latency_s or 0.0 for row in results),
            "input_tokens": _sum_tokens(row.input_tokens for row in results),
            "output_tokens": _sum_tokens(row.output_tokens for row in results),
            "llm_calls": sum(row.llm_calls for row in results),
            "sim_tool_calls": sum(row.sim_tool_calls for row in results),
        }
    )


def _evaluate_candidate(
    path: Path,
    resolved: ResolvedRun,
    scenario: Scenario,
    baseline: CaseMetrics,
    reference: SimulationResult,
    response: ResponseRecord,
    candidate: CandidateRecord,
    *,
    previous_responses: tuple[ResponseRecord, ...] = (),
    save_trajectory: bool,
) -> CaseMetrics:
    action = candidate.action
    method = candidate.attempt.method
    if action is None:
        case = CaseMetrics(
            run_id=resolved.run_id,
            scenario_id=scenario.scenario_id,
            method=method,
            split=scenario.split,
            feasible=False,
            baseline_feasible=baseline.feasible,
            failure_reason=candidate.failure,
            E_base_kWh=reference.energy_kwh,
        )
    else:
        result = simulate_schedule(
            scenario, action.to_profile(), resolved.controller, resolved.simulation.step_s
        )
        evaluation = evaluate(result, reference, scenario.plant, resolved.simulation)
        case = case_from_evaluation(resolved.run_id, scenario, method, evaluation)
        name = f"{method.value}-{candidate.attempt.replicate:02d}.csv"
        if save_trajectory:
            write_csv(path / TRAJECTORIES_DIRNAME / scenario.scenario_id / name, result.steps)

    claim = action.estimated_savings_pct if action is not None else None
    actual = case.saving_feasible_pct
    generations = (*previous_responses, response)
    return CaseMetrics.model_validate(
        dict(
            case,
            replicate=candidate.attempt.replicate,
            model_id=response.model_id,
            prompt_version=response.prompt_version,
            parse_ok=candidate.parse_ok,
            latency_s=sum(row.latency_s for row in generations),
            input_tokens=_sum_tokens(row.response.input_tokens for row in generations),
            output_tokens=_sum_tokens(row.response.output_tokens for row in generations),
            llm_calls=len(generations),
            sim_tool_calls=int(candidate.trial is not None),
            claimed_saving_pct=claim,
            claim_missing=claim is None if action is not None else None,
            claim_abs_error_pp=abs(claim - actual)
            if claim is not None and actual is not None
            else None,
        )
    )
