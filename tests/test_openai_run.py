import json
from collections import Counter
from csv import DictReader
from pathlib import Path
from subprocess import CompletedProcess

import httpx
import pytest
from pydantic import ValidationError
from typer.testing import CliRunner

import energy_llm_lab.llm_client as llm_client
from energy_llm_lab.baselines import CASES_FILENAME, CONFIG_FILENAME, TRAJECTORIES_DIRNAME
from energy_llm_lab.cli import app
from energy_llm_lab.config import read_toml
from energy_llm_lab.controllers import Method
from energy_llm_lab.curl_transport import CurlTransport
from energy_llm_lab.llm_client import (
    APIRetryConfig,
    GenerationFailure,
    LLMResponse,
    OpenAICompatibleLLM,
    OpenAIConfig,
)
from energy_llm_lab.prompts import PHYSICAL_CONTEXT, Message, Role
from energy_llm_lab.runner import (
    PROMPTS_FILENAME,
    RESPONSE_RETRIES_FILENAME,
    RESPONSES_FILENAME,
    PromptRecord,
    ResponseRecord,
    ResponseRetryRecord,
)
from energy_llm_lab.schema import ActionSchedule, SetpointSegment, Strategy

CONFIG = Path(__file__).resolve().parents[1] / "configs/llm-qwen2.5-1.5b.toml"
TEST_CONFIG = CONFIG.with_name("llm-qwen2.5-1.5b-test.toml")
VSEGPT_CONFIG = CONFIG.with_name("llm-vsegpt-qwen3.6.toml")


def test_output_budget_leaves_context_for_prompt() -> None:
    config = read_toml(CONFIG, OpenAIConfig)
    assert config.context_tokens is not None
    with pytest.raises(ValidationError, match="must leave room for the prompt"):
        OpenAIConfig.model_validate(dict(config, max_tokens=config.context_tokens))


def test_client_preserves_model_text_without_parsing(monkeypatch: pytest.MonkeyPatch) -> None:
    config = read_toml(CONFIG, OpenAIConfig)
    config = config.model_copy(update={"api_key_env": "STAND_TEST_KEY"})
    monkeypatch.setenv("STAND_TEST_KEY", "fake-test-key")
    model_text = ' ```json\n{"unfinished":\n'
    messages = (Message(role=Role.USER, content="test"),)

    def respond(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/chat/completions"
        assert request.headers["Authorization"] == "Bearer fake-test-key"
        assert json.loads(request.content) == {
            "model": config.model_id,
            "messages": [{"role": "user", "content": "test"}],
            "temperature": config.temperature,
            "max_tokens": config.max_tokens,
            "seed": config.seed,
            "stream": False,
            "response_format": {"type": "json_object"},
        }
        return httpx.Response(
            200,
            json={
                "id": "provider-response-1",
                "model": "provider/model-2026-05",
                "system_fingerprint": "provider-revision",
                "choices": [{"message": {"content": model_text}, "finish_reason": "length"}],
                "usage": {"prompt_tokens": 19, "completion_tokens": 12, "total_tokens": 31},
            },
        )

    with httpx.Client(transport=httpx.MockTransport(respond)) as http:
        result = OpenAICompatibleLLM(config, http).generate(messages, config.seed)
    assert result.raw_text == model_text
    assert result.finish_reason == "length"
    assert (result.input_tokens, result.output_tokens) == (19, 12)
    assert result.request_id == "provider-response-1"
    assert result.reported_model == "provider/model-2026-05"
    assert result.system_fingerprint == "provider-revision"


def test_request_retries_record_failures_without_regenerating_model_text(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = read_toml(CONFIG, OpenAIConfig).model_copy(
        update={"api_retry": APIRetryConfig(max_attempts=4, initial_delay_s=3, max_delay_s=5)}
    )
    bodies = []
    waits = []

    def respond(request: httpx.Request) -> httpx.Response:
        bodies.append(request.content)
        match len(bodies):
            case 1:
                raise httpx.ReadTimeout("temporary", request=request)
            case 2:
                return httpx.Response(504)
            case _:
                return httpx.Response(200, json={"choices": [{"message": {"content": "{"}}]})

    monkeypatch.setattr(llm_client, "sleep", waits.append)
    with httpx.Client(transport=httpx.MockTransport(respond)) as http:
        result = OpenAICompatibleLLM(config, http).generate((), config.seed)
    assert len(bodies) == 3
    assert len(set(bodies)) == 1
    assert waits == [3.0, 5.0]
    assert result.raw_text == "{"
    assert [(event.failure, event.http_status) for event in result.retry_history] == [
        (GenerationFailure.TIMEOUT, None),
        (GenerationFailure.HTTP_STATUS, 504),
    ]


def test_request_retry_limit_preserves_last_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    config = read_toml(CONFIG, OpenAIConfig).model_copy(
        update={"api_retry": APIRetryConfig(max_attempts=2, initial_delay_s=0, max_delay_s=0)}
    )
    sends = 0

    def offline(request: httpx.Request) -> httpx.Response:
        nonlocal sends
        sends += 1
        raise httpx.ConnectError("temporary", request=request)

    with httpx.Client(transport=httpx.MockTransport(offline)) as http:
        result = OpenAICompatibleLLM(config, http).generate((), config.seed)
    assert sends == 2
    assert result.failure is GenerationFailure.NETWORK
    assert len(result.retry_history) == 1


def test_remote_client_paces_requests_and_accepts_no_weights_digest(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = read_toml(VSEGPT_CONFIG, OpenAIConfig)
    assert config.weights_sha256 is None
    assert config.schedule == read_toml(TEST_CONFIG, OpenAIConfig).schedule
    assert config.api_key_env is not None
    monkeypatch.setenv(config.api_key_env, "fake-test-key")
    now = 100.0
    starts = []

    def sleep(seconds: float) -> None:
        nonlocal now
        now += seconds

    def respond(request: httpx.Request) -> httpx.Response:
        starts.append(now)
        assert request.headers["Authorization"] == "Bearer fake-test-key"
        return httpx.Response(200, json={"choices": [{"message": {"content": "{}"}}]})

    monkeypatch.setattr(llm_client, "monotonic", lambda: now)
    monkeypatch.setattr(llm_client, "sleep", sleep)
    with httpx.Client(transport=httpx.MockTransport(respond)) as http:
        client = OpenAICompatibleLLM(config, http)
        for _ in range(3):
            assert client.generate((), config.seed).raw_text == "{}"
    assert starts == pytest.approx([100.0, 102.2, 104.4])


def test_curl_direct_transport_passes_key_only_through_stdin(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    key = "fake-vsegpt-key"

    def run(command: list[str], *, input: bytes, capture_output: bool, check: bool):
        assert key.encode() in input
        assert all(key not in arg for arg in command)
        assert command[command.index("--noproxy") + 1] == "*"
        temp_path = Path(command[command.index("--data-binary") + 1][1:])
        assert json.loads(temp_path.read_bytes()) == {"model": "fixture"}
        return CompletedProcess(command, 0, b'{"choices": []}\n429 0.01 20', b"")

    monkeypatch.setattr("energy_llm_lab.curl_transport.which", lambda binary: "/usr/bin/curl")
    monkeypatch.setattr("energy_llm_lab.curl_transport.run", run)
    config = read_toml(VSEGPT_CONFIG, OpenAIConfig)
    with httpx.Client(transport=CurlTransport(config), trust_env=False) as client:
        result = client.post(
            "https://example.test/v1/chat/completions",
            headers={"Authorization": f"Bearer {key}"},
            json={"model": "fixture"},
        )
    assert result.status_code == 429
    assert result.json() == {"choices": []}


@pytest.mark.parametrize(
    ("statistics", "expected_calls"),
    [(b"000 0.000000 0", 2), (b"000 0.020000 19", 1), (b"200 0.020000 19", 1)],
)
def test_curl_retries_only_before_upload(
    monkeypatch: pytest.MonkeyPatch, statistics: bytes, expected_calls: int
) -> None:
    calls = 0

    def run(command: list[str], **kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            return CompletedProcess(command, 28, b"\n" + statistics, b"")
        return CompletedProcess(command, 0, b"{}\n200 0.020000 19", b"")

    monkeypatch.setattr("energy_llm_lab.curl_transport.which", lambda binary: "/usr/bin/curl")
    monkeypatch.setattr("energy_llm_lab.curl_transport.run", run)
    config = read_toml(VSEGPT_CONFIG, OpenAIConfig).model_copy(
        update={"request_interval_s": 0.0, "connect_retries": 2}
    )
    with httpx.Client(transport=CurlTransport(config), trust_env=False) as client:
        if expected_calls == 1:
            with pytest.raises(httpx.TimeoutException):
                client.post("https://example.test/v1/chat/completions", json={"model": "fixture"})
        else:
            result = client.post(
                "https://example.test/v1/chat/completions", json={"model": "fixture"}
            )
            assert result.status_code == 200
    assert calls == expected_calls


@pytest.mark.parametrize(
    ("outcome", "failure", "status"),
    [
        (httpx.ConnectError, GenerationFailure.NETWORK, None),
        (httpx.ReadTimeout, GenerationFailure.TIMEOUT, None),
        (503, GenerationFailure.HTTP_STATUS, 503),
        (200, GenerationFailure.INVALID_API_RESPONSE, None),
    ],
)
def test_client_preserves_distinct_failure_types(outcome, failure, status) -> None:
    config = read_toml(CONFIG, OpenAIConfig)

    def respond(request: httpx.Request) -> httpx.Response:
        if isinstance(outcome, int):
            return httpx.Response(outcome, json={"unexpected": "sensitive diagnostic"})
        raise outcome("sensitive diagnostic", request=request)

    with httpx.Client(transport=httpx.MockTransport(respond)) as http:
        response = OpenAICompatibleLLM(config, http).generate((), config.seed)
    assert response.failure is failure
    assert response.http_status == status
    assert response.raw_text is None
    assert response.input_tokens is None


def test_real_cli_archives_paired_attempts_and_replays_failures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def generate(self, messages, seed) -> LLMResponse:
        if PHYSICAL_CONTEXT in messages[-1].content:
            return LLMResponse(failure=GenerationFailure.NETWORK)
        inputs = json.loads(messages[-1].content.splitlines()[1])
        action = ActionSchedule(
            strategy=Strategy.SETPOINT_SCHEDULE,
            segments=(
                SetpointSegment(
                    start_min=0,
                    end_min=inputs["limits"]["horizon_minutes"],
                    setpoint_c=inputs["reference_setpoint_c"],
                ),
            ),
            explanation="Опорная уставка.",
        )
        return LLMResponse(raw_text=action.model_dump_json(), input_tokens=123, output_tokens=45)

    monkeypatch.setattr(OpenAICompatibleLLM, "generate", generate)
    runner = CliRunner()
    options = ["run-llm", "--llm-config", str(CONFIG), "--output-root", str(tmp_path)]
    held_out = runner.invoke(app, [*options, "--split", "test"])
    assert held_out.exit_code == 1
    assert not list(tmp_path.iterdir())

    result = runner.invoke(app, options)
    assert result.exit_code == 0, result.output
    path = Path(result.output.strip())
    config = read_toml(CONFIG, OpenAIConfig)
    resolved = json.loads((path / CONFIG_FILENAME).read_bytes())
    assert resolved["openai"] == dict(config.model_dump(mode="json"), response_retries=5)
    prompts = tuple(
        PromptRecord.model_validate_json(line)
        for line in (path / PROMPTS_FILENAME).read_text().splitlines()
    )
    responses = tuple(
        ResponseRecord.model_validate_json(line)
        for line in (path / RESPONSES_FILENAME).read_text().splitlines()
    )
    assert len(prompts) == len(responses) == 12
    for l0, l1 in zip(prompts[::2], prompts[1::2], strict=True):
        assert l0.attempt.scenario_id == l1.attempt.scenario_id
        assert (l0.attempt.method, l1.attempt.method) == (Method.L0, Method.L1)
        assert l0.seed == l1.seed == config.seed
        assert l0.messages[0] == l1.messages[0]
        l0_inputs = l0.messages[1].content.splitlines()
        l1_inputs = l1.messages[1].content.splitlines()
        assert l1_inputs[:2] == l0_inputs[:2]
        assert l1_inputs[-1] == l0_inputs[-1]
        assert PHYSICAL_CONTEXT in l1.messages[1].content
    metrics = (path / CASES_FILENAME).read_bytes()
    cases = list(DictReader(metrics.decode().splitlines()))
    for case in cases:
        if case["method"] == Method.L0:
            assert case["parse_ok"] == case["feasible"] == "True"
            assert float(case["saving_feasible_pct"]) == 0
            assert case["input_tokens"] == "123"
        if case["method"] == Method.L1:
            assert case["parse_ok"] == case["feasible"] == "False"
            assert case["failure_reason"] == GenerationFailure.NETWORK.value
            assert not case["saving_feasible_pct"]
    assert len(list((path / TRAJECTORIES_DIRNAME).glob("*/L0-01.csv"))) == 6
    assert not list((path / TRAJECTORIES_DIRNAME).glob("*/L1-01.csv"))

    def unexpected_generate(*args, **kwargs):
        pytest.fail("Replay must not contact the model")

    monkeypatch.setattr(OpenAICompatibleLLM, "generate", unexpected_generate)
    replay = runner.invoke(app, ["evaluate", str(path)])
    assert replay.exit_code == 0, replay.output
    assert (path / CASES_FILENAME).read_bytes() == metrics


def test_main_run_covers_all_scenarios_methods_and_repeats(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def offline(self, messages, seed) -> LLMResponse:
        return LLMResponse(failure=GenerationFailure.NETWORK)

    monkeypatch.setattr(OpenAICompatibleLLM, "generate", offline)
    cli = CliRunner()
    result = cli.invoke(
        app,
        [
            "run-llm",
            "--split",
            "test",
            "--llm-config",
            str(TEST_CONFIG),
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
    assert len(prompts) == len({record.attempt for record in prompts}) == 288
    assert Counter(record.attempt.method for record in prompts) == {
        Method.L0: 36,
        Method.L1: 36,
        Method.L1R: 108,
        Method.L2: 108,
    }
    with (path / CASES_FILENAME).open() as case_file:
        cases = list(DictReader(case_file))
    assert len({row["scenario_id"] for row in cases}) == 12
    assert {row["split"] for row in cases} == {"test"}
    assert Counter(row["method"] for row in cases) == {
        Method.TH: 12,
        Method.RULE: 12,
        Method.L0: 36,
        Method.L1: 36,
        Method.L1R: 36,
        Method.L2: 36,
    }
    responses = path / RESPONSES_FILENAME
    responses.write_text("\n".join(reversed(responses.read_text().splitlines())) + "\n")
    original = (path / CASES_FILENAME).read_bytes()
    replay = cli.invoke(app, ["evaluate", str(path)])
    assert replay.exit_code == 0, replay.output
    assert (path / CASES_FILENAME).read_bytes() == original


@pytest.mark.parametrize("settles", [True, False])
def test_invalid_model_responses_retry_and_are_replayed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, settles: bool
) -> None:
    config = read_toml(CONFIG, OpenAIConfig)
    valid_underheating = ActionSchedule(
        strategy=Strategy.SETPOINT_SCHEDULE,
        segments=(SetpointSegment(start_min=0, end_min=1440, setpoint_c=40),),
        explanation="Тестовая уставка.",
    )
    calls: list[int] = []

    def generate(self, messages: tuple[Message, ...], seed: int) -> LLMResponse:
        calls.append(seed)
        if len(calls) == 1:
            return LLMResponse(raw_text="{", input_tokens=10, output_tokens=1)
        if settles and len(calls) == 3:
            return LLMResponse(
                raw_text=valid_underheating.model_dump_json(), input_tokens=10, output_tokens=1
            )
        return LLMResponse(raw_text="{}", input_tokens=10, output_tokens=1)

    monkeypatch.setattr(OpenAICompatibleLLM, "generate", generate)
    cli = CliRunner()
    run = cli.invoke(
        app,
        [
            "run-llm",
            "--llm-config",
            str(CONFIG),
            "--output-root",
            str(tmp_path),
            "--method",
            Method.L0.value,
            "--scenario-id",
            "nominal-v1-two-peaks-dev-01",
        ],
    )
    assert run.exit_code == 0, run.output
    path = Path(run.output.strip())
    journal = [
        ResponseRetryRecord.model_validate_json(line)
        for line in (path / RESPONSE_RETRIES_FILENAME).read_text().splitlines()
    ]
    expected = 3 if settles else 6
    assert len(calls) == len(journal) == expected
    assert calls[0] == config.seed
    assert len(set(calls)) == expected
    assert [entry.index for entry in journal] == list(range(expected))
    assert journal[0].response.response.raw_text == "{"
    assert journal[1].response.response.raw_text == "{}"
    metrics = (path / CASES_FILENAME).read_bytes()
    case = next(row for row in DictReader(metrics.decode().splitlines()) if row["method"] == "L0")
    assert case["feasible"] == "False"
    assert case["parse_ok"] == str(settles)
    assert case["llm_calls"] == str(expected)
    assert case["input_tokens"] == str(10 * expected)
    replay = cli.invoke(app, ["evaluate", str(path)])
    assert replay.exit_code == 0, replay.output
    assert (path / CASES_FILENAME).read_bytes() == metrics
    assert len(calls) == expected
