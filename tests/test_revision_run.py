from csv import DictReader
from pathlib import Path

import pytest
from typer.testing import CliRunner

from energy_llm_lab.baselines import AGGREGATE_FILENAME, CASES_FILENAME
from energy_llm_lab.cli import app
from energy_llm_lab.controllers import Method
from energy_llm_lab.evaluator import Violation
from energy_llm_lab.llm_client import GenerationFailure, LLMResponse, OpenAICompatibleLLM
from energy_llm_lab.prompts import (
    BASELINE_CONTEXT_INTRO,
    BASELINE_CONTEXT_OUTRO,
    REAL_PROMPT_VERSIONS,
    Message,
    Role,
)
from energy_llm_lab.reports import PAIRED_FILENAME, REVISION_SUMMARY_FILENAME, Endpoint
from energy_llm_lab.runner import (
    BASELINE_CONTEXT_FILENAME,
    CANDIDATES_FILENAME,
    PROMPTS_FILENAME,
    REVISIONS_FILENAME,
    BaselineContextPreparation,
    CandidateRecord,
    PromptRecord,
)
from energy_llm_lab.schema import ActionSchedule, SetpointSegment, Strategy
from energy_llm_lab.trial import BaselineContext

CONFIG = Path(__file__).resolve().parents[1] / "configs/llm-qwen2.5-1.5b.toml"
SCENARIO_ID = "nominal-v1-two-peaks-dev-01"
RULE_TERMINAL_FAILURE = "nominal-v1-intense-draw-dev-01"


def _response(setpoint_c: float) -> LLMResponse:
    schedule = ActionSchedule(
        strategy=Strategy.SETPOINT_SCHEDULE,
        segments=(SetpointSegment(start_min=0, end_min=1440, setpoint_c=setpoint_c),),
        explanation="Тестовая уставка.",
    )
    return LLMResponse(raw_text=schedule.model_dump_json(), input_tokens=80, output_tokens=20)


def test_revisions_are_matched_and_final_failure_is_preserved(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    responses = (
        _response(40),
        LLMResponse(raw_text="{", input_tokens=90, output_tokens=1),
        _response(65),
        _response(40),
        _response(65),
        LLMResponse(failure=GenerationFailure.TIMEOUT),
    )
    requests: list[tuple[tuple[Message, ...], int]] = []

    def generate(self, messages: tuple[Message, ...], seed: int) -> LLMResponse:
        result = responses[len(requests)]
        requests.append((messages, seed))
        return result

    monkeypatch.setattr(OpenAICompatibleLLM, "generate", generate)
    cli = CliRunner()
    options = [
        "run-llm",
        "--llm-config",
        str(CONFIG),
        "--response-retries",
        "0",
        "--method",
        Method.L1R.value,
        "--method",
        Method.L2.value,
        "--output-root",
        str(tmp_path),
    ]
    over_budget = cli.invoke(app, options)
    assert over_budget.exit_code == 1
    assert "36 requests exceed the configured limit" in over_budget.output
    assert not requests
    result = cli.invoke(app, [*options, "--scenario-id", SCENARIO_ID])
    assert result.exit_code == 0, result.output
    path = Path(result.output.strip())
    assert requests[0] == requests[3]
    assert [seed for _, seed in requests[:3]] == [seed for _, seed in requests[3:]]
    assert len(requests) == 6
    prompts = [
        PromptRecord.model_validate_json(line)
        for line in (path / PROMPTS_FILENAME).read_text().splitlines()
    ]
    assert [row.attempt.revision for row in prompts] == [0, 1, 2] * 2
    candidates = [
        CandidateRecord.model_validate_json(line)
        for line in (path / CANDIDATES_FILENAME).read_text().splitlines()
    ]
    assert [row.trial is not None for row in candidates] == [False, False, False, True, True, False]
    first_trial = candidates[3].trial
    second_trial = candidates[4].trial
    assert first_trial is not None
    assert second_trial is not None
    assert Violation.SERVICE in first_trial.result.constraints.violations
    assert first_trial.result.feasible_saving_pct is None
    assert second_trial.result.feasible_saving_pct == 0
    for index, trial in ((4, first_trial), (5, second_trial)):
        assert trial.result.model_dump_json() in requests[index][0][-1].content
    for messages, _ in requests[:3]:
        assert all("feasible_saving_pct" not in message.content for message in messages)
    assert prompts[2].messages[-2] == Message(role=Role.ASSISTANT, content="{")

    with (path / CASES_FILENAME).open() as file:
        final = {row["method"]: row for row in DictReader(file)}
    assert len(final) == 4
    control, trial = final[Method.L1R], final[Method.L2]
    assert control["feasible"] == "True"
    assert trial["feasible"] == "False"
    assert trial["failure_reason"] == GenerationFailure.TIMEOUT.value
    assert control["llm_calls"] == trial["llm_calls"] == "3"
    assert control["sim_tool_calls"] == "0"
    assert trial["sim_tool_calls"] == "2"
    assert control["input_tokens"] == "250"
    assert trial["input_tokens"] == ""
    assert control["output_tokens"] == "41"
    assert trial["output_tokens"] == ""

    with (path / REVISIONS_FILENAME).open() as file:
        stages = list(DictReader(file))
    assert len(stages) == 6
    assert [row["feasible"] for row in stages] == [
        "False",
        "False",
        "True",
        "False",
        "True",
        "False",
    ]
    assert [bool(row["trial_latency_s"]) for row in stages] == [
        False,
        False,
        False,
        True,
        True,
        False,
    ]

    def unexpected_call(*args, **kwargs):
        pytest.fail("Independent replay must not call the model or the trial simulator")

    monkeypatch.setattr(OpenAICompatibleLLM, "generate", unexpected_call)
    monkeypatch.setattr("energy_llm_lab.runner.simulate_candidate", unexpected_call)
    names = (CASES_FILENAME, AGGREGATE_FILENAME, REVISIONS_FILENAME)
    original = [(path / name).read_bytes() for name in names]
    replay = cli.invoke(app, ["evaluate", str(path)])
    assert replay.exit_code == 0, replay.output
    assert [(path / name).read_bytes() for name in names] == original


def test_l3_adds_classical_context_and_keeps_l2_trial_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def generate(self, messages: tuple[Message, ...], seed: int) -> LLMResponse:
        return _response(65)

    monkeypatch.setattr(OpenAICompatibleLLM, "generate", generate)
    cli = CliRunner()
    result = cli.invoke(
        app,
        [
            "run-llm",
            "--llm-config",
            str(CONFIG),
            "--scenario-id",
            RULE_TERMINAL_FAILURE,
            "--method",
            Method.L2.value,
            "--method",
            Method.L3.value,
            "--output-root",
            str(tmp_path),
        ],
    )
    assert result.exit_code == 0, result.output
    path = Path(result.output.strip())
    prompts = [
        PromptRecord.model_validate_json(line)
        for line in (path / PROMPTS_FILENAME).read_text().splitlines()
    ]
    assert len(prompts) == 6
    for l2, l3 in zip(prompts[:3], prompts[3:], strict=True):
        assert l2.attempt.method is Method.L2
        assert l3.attempt.method is Method.L3
        assert l2.seed == l3.seed
        assert l2.attempt.revision == l3.attempt.revision
        assert l3.prompt_version == REAL_PROMPT_VERSIONS[Method.L3]
        assert l2.messages[:1] == l3.messages[:1]
        assert l2.messages[2:] == l3.messages[2:]
        start, _, block = l3.messages[1].content.partition(BASELINE_CONTEXT_INTRO)
        added, _, end = block.partition(BASELINE_CONTEXT_OUTRO)
        assert l2.messages[1].content == start + end
        reference, rule = BaselineContext.model_validate_json(added).strategies
        assert reference.method is Method.TH and reference.feasible
        assert rule.method is Method.RULE and not rule.feasible
        assert rule.schedule_matches_contract
        assert rule.feasible_saving_pct is None
        assert rule.constraints.violations == (Violation.TERMINAL,)

    preparations = [
        BaselineContextPreparation.model_validate_json(line)
        for line in (path / BASELINE_CONTEXT_FILENAME).read_text().splitlines()
    ]
    assert len(preparations) == 1
    assert preparations[0].scenario_id == RULE_TERMINAL_FAILURE
    assert preparations[0].simulations == 2

    with (path / CASES_FILENAME).open() as file:
        cases = {row["method"]: row for row in DictReader(file)}
    for method in (Method.L2, Method.L3):
        assert cases[method]["feasible"] == "True"
        assert cases[method]["llm_calls"] == "3"
        assert cases[method]["sim_tool_calls"] == "2"
    assert reference.energy_kwh == float(cases[Method.TH]["E_candidate_kWh"])
    assert rule.energy_kwh == float(cases[Method.RULE]["E_candidate_kWh"])

    def unexpected_call(*args, **kwargs):
        pytest.fail("Archive analysis must not call the model or prepare prompts")

    monkeypatch.setattr(OpenAICompatibleLLM, "generate", unexpected_call)
    monkeypatch.setattr("energy_llm_lab.runner.make_baseline_context", unexpected_call)
    metrics = (path / CASES_FILENAME).read_bytes()
    replay = cli.invoke(app, ["evaluate", str(path)])
    assert replay.exit_code == 0, replay.output
    assert (path / CASES_FILENAME).read_bytes() == metrics
    output = tmp_path / "report"
    report = cli.invoke(app, ["report", "--output", str(output), str(path)])
    assert report.exit_code == 0, report.output
    with (output / PAIRED_FILENAME).open() as file:
        paired = {
            row["endpoint"]: row
            for row in DictReader(file)
            if row["before"] == Method.L2 and row["after"] == Method.L3
        }
    assert paired[Endpoint.FEASIBILITY]["n_equal"] == "1"
    assert paired[Endpoint.STRESS_VERIFIED_ENERGY]["n_equal"] == "16"
    with (output / REVISION_SUMMARY_FILENAME).open() as file:
        revisions = list(DictReader(file))
    assert [(row["method"], row["revision"]) for row in revisions] == [
        (method, str(revision)) for method in (Method.L2, Method.L3) for revision in range(3)
    ]
    assert all(row["n_feasible"] == "1" and row["n_parse_ok"] == "1" for row in revisions)
