from enum import StrEnum
from json import dumps
from os import getenv
from pathlib import Path
from threading import Lock
from time import monotonic, perf_counter, sleep
from typing import Self

import httpx
from pydantic import (
    Field,
    FiniteFloat,
    HttpUrl,
    NonNegativeFloat,
    NonNegativeInt,
    PositiveInt,
    ValidationError,
    model_validator,
)

from .config import StrictModel
from .controllers import REAL_LLM_METHODS, REVISION_METHODS, Method
from .prompts import Message, PromptInput
from .schema import ActionSchedule, ScheduleConfig, SetpointSegment, Strategy

DEFAULT_MOCK_PATH = Path("configs/mock.toml")
MOCK_MODEL_ID = "mock-llm-v1"
INVALID_JSON_FIXTURE = '{"strategy":"setpoint_schedule","segments":['
CHAT_COMPLETIONS_PATH = "/chat/completions"
DEFAULT_MAX_REQUESTS = 12
DEFAULT_RESPONSE_RETRIES = 5
MAX_RESPONSE_RETRIES = 10
MAX_REVISIONS = 2
TRANSIENT_HTTP_STATUSES = {408, 429, 502, 503, 504}


class MockMode(StrEnum):
    REFERENCE = "reference"
    UNDERHEAT = "underheat"
    MISSING_CLAIM = "missing-claim"
    INVALID_JSON = "invalid-json"
    INVALID_SCHEDULE = "invalid-schedule"
    TIMEOUT = "timeout"


class GenerationFailure(StrEnum):
    TIMEOUT = "timeout"
    NETWORK = "network"
    HTTP_STATUS = "http-status"
    INVALID_API_RESPONSE = "invalid-api-response"


class ResponseFormat(StrEnum):
    JSON_OBJECT = "json_object"


class Transport(StrEnum):
    HTTPX = "httpx"
    CURL = "curl"


class MockConfig(StrictModel):
    schedule: ScheduleConfig
    modes: tuple[MockMode, ...] = Field(min_length=1)
    reference_claim_pct: FiniteFloat = 0.0
    underheat_claim_pct: FiniteFloat = 35.0


class APIRetryConfig(StrictModel):
    max_attempts: PositiveInt
    initial_delay_s: NonNegativeFloat
    max_delay_s: NonNegativeFloat

    @model_validator(mode="after")
    def check_delay(self) -> Self:
        if self.max_delay_s < self.initial_delay_s:
            raise ValueError("The maximum retry delay must cover the initial retry delay")
        return self


class APIRetryEvent(StrictModel):
    failure: GenerationFailure
    http_status: int | None
    latency_s: NonNegativeFloat
    next_delay_s: NonNegativeFloat


class LLMResponse(StrictModel):
    raw_text: str | None = None
    failure: GenerationFailure | None = None
    input_tokens: NonNegativeInt | None = None
    output_tokens: NonNegativeInt | None = None
    finish_reason: str | None = None
    http_status: int | None = None
    request_id: str | None = None
    reported_model: str | None = None
    system_fingerprint: str | None = None
    retry_history: tuple[APIRetryEvent, ...] = ()

    @model_validator(mode="after")
    def check_outcome(self) -> Self:
        if (self.raw_text is None) == (self.failure is None):
            raise ValueError("Response must contain either text or a generation failure")
        return self


class OpenAIConfig(StrictModel):
    model_config = {"hide_input_in_errors": True}

    base_url: HttpUrl
    model_id: str = Field(min_length=1)
    model_revision: str | None = Field(default=None, min_length=1)
    weights_sha256: str | None = Field(default=None, pattern="^[a-f0-9]{64}$")
    server_version: str | None = Field(default=None, min_length=1)
    context_tokens: PositiveInt | None = None
    api_key_env: str | None = Field(default=None, pattern="^[A-Za-z_][A-Za-z0-9_]*$")
    temperature: FiniteFloat = Field(ge=0, le=2)
    max_tokens: PositiveInt
    timeout_s: FiniteFloat = Field(gt=0)
    connect_timeout_s: FiniteFloat | None = Field(default=None, gt=0)
    connect_retries: NonNegativeInt = 0
    transport: Transport = Transport.HTTPX
    api_retry: APIRetryConfig | None = None
    response_retries: NonNegativeInt = Field(default=0, le=MAX_RESPONSE_RETRIES)
    seed: NonNegativeInt
    replicates: PositiveInt
    workers: PositiveInt = 1
    request_interval_s: NonNegativeFloat = 0.0
    max_requests: PositiveInt = DEFAULT_MAX_REQUESTS
    methods: tuple[Method, ...] = Field(default=REAL_LLM_METHODS, min_length=1)
    revisions: NonNegativeInt = Field(default=MAX_REVISIONS, le=MAX_REVISIONS)
    response_format: ResponseFormat | None = None
    schedule: ScheduleConfig

    @model_validator(mode="after")
    def check_endpoint(self) -> Self:
        url = self.base_url
        if url.username or url.password or url.query or url.fragment:
            raise ValueError("Use an API base URL without credentials, query or fragment")
        if url.scheme != "https" and url.host not in {"127.0.0.1", "localhost", "[::1]"}:
            raise ValueError("Unencrypted API connections are supported only on loopback")
        return self

    @model_validator(mode="after")
    def check_methods(self) -> Self:
        if len(set(self.methods)) != len(self.methods) or not set(self.methods).issubset(
            (*REAL_LLM_METHODS, *REVISION_METHODS)
        ):
            raise ValueError("Select distinct LLM methods")
        return self

    @model_validator(mode="after")
    def check_token_budget(self) -> Self:
        if self.context_tokens is not None and self.max_tokens >= self.context_tokens:
            raise ValueError("The output token limit must leave room for the prompt")
        return self

    def revision_count(self, method: Method) -> int:
        return self.revisions if method in REVISION_METHODS else 0


class _APIResponseFormat(StrictModel):
    type: ResponseFormat


class _OpenAIRequest(StrictModel):
    model: str
    messages: tuple[Message, ...]
    temperature: FiniteFloat
    max_tokens: PositiveInt
    seed: NonNegativeInt
    stream: bool = False
    response_format: _APIResponseFormat | None = None


class _APIModel(StrictModel):
    model_config = {"extra": "ignore"}


class _APIMessage(_APIModel):
    content: str | None = None


class _APIChoice(_APIModel):
    message: _APIMessage
    finish_reason: str | None = None


class _APIUsage(_APIModel):
    prompt_tokens: NonNegativeInt | None = None
    completion_tokens: NonNegativeInt | None = None


class _APICompletion(_APIModel):
    id: str | None = None
    model: str | None = None
    system_fingerprint: str | None = None
    choices: tuple[_APIChoice, ...] = Field(min_length=1)
    usage: _APIUsage | None = None


class RequestPacer:
    def __init__(self, interval_s: float) -> None:
        self.interval_s = interval_s
        self._lock = Lock()
        self._next_request_at = 0.0

    def wait(self) -> None:
        if not self.interval_s:
            return
        with self._lock:
            delay = self._next_request_at - monotonic()
            if delay > 0:
                sleep(delay)
            self._next_request_at = monotonic() + self.interval_s


class OpenAICompatibleLLM:
    def __init__(self, config: OpenAIConfig, client: httpx.Client) -> None:
        self.config = config
        self.model_id = config.model_id
        self.client = client
        self.url = str(config.base_url).rstrip("/") + CHAT_COMPLETIONS_PATH
        self.headers: dict[str, str] = {}
        self.pacer = RequestPacer(
            config.request_interval_s if config.transport is Transport.HTTPX else 0.0
        )
        if config.api_key_env is not None:
            key = getenv(config.api_key_env)
            if not key:
                raise ValueError(f"Missing API key environment variable: {config.api_key_env}")
            self.headers["Authorization"] = f"Bearer {key}"

    def generate(self, messages: tuple[Message, ...], seed: int) -> LLMResponse:
        format_type = self.config.response_format
        request = _OpenAIRequest(
            model=self.config.model_id,
            messages=messages,
            temperature=self.config.temperature,
            max_tokens=self.config.max_tokens,
            seed=seed,
            response_format=_APIResponseFormat(type=format_type) if format_type else None,
        )
        retry = self.config.api_retry
        if retry is None:
            return self._send(request)

        failures: list[APIRetryEvent] = []
        delay = retry.initial_delay_s
        for number in range(1, retry.max_attempts + 1):
            started = perf_counter()
            result = self._send(request)
            latency_s = perf_counter() - started
            failure = result.failure
            retryable = failure in (GenerationFailure.TIMEOUT, GenerationFailure.NETWORK) or (
                failure is GenerationFailure.HTTP_STATUS
                and result.http_status in TRANSIENT_HTTP_STATUSES
            )
            if not retryable or number == retry.max_attempts:
                return result.model_copy(update={"retry_history": tuple(failures)})
            assert failure is not None
            failures.append(
                APIRetryEvent(
                    failure=failure,
                    http_status=result.http_status,
                    latency_s=latency_s,
                    next_delay_s=delay,
                )
            )
            sleep(delay)
            delay = min(2 * delay, retry.max_delay_s)
        raise RuntimeError("The API retry loop did not return a result")

    def _send(self, request: _OpenAIRequest) -> LLMResponse:
        self.pacer.wait()
        try:
            response = self.client.post(
                self.url,
                json=request.model_dump(mode="json", exclude_none=True),
                headers=self.headers,
                timeout=self.config.timeout_s,
            )
            response.raise_for_status()
        except httpx.TimeoutException:
            return LLMResponse(failure=GenerationFailure.TIMEOUT)
        except httpx.HTTPStatusError as error:
            return LLMResponse(
                failure=GenerationFailure.HTTP_STATUS, http_status=error.response.status_code
            )
        except httpx.RequestError:
            return LLMResponse(failure=GenerationFailure.NETWORK)

        try:
            completion = _APICompletion.model_validate_json(response.content)
        except ValidationError:
            return LLMResponse(failure=GenerationFailure.INVALID_API_RESPONSE)
        choice = completion.choices[0]
        usage = completion.usage
        return LLMResponse(
            raw_text=choice.message.content,
            failure=(
                GenerationFailure.INVALID_API_RESPONSE if choice.message.content is None else None
            ),
            finish_reason=choice.finish_reason,
            input_tokens=usage.prompt_tokens if usage else None,
            output_tokens=usage.completion_tokens if usage else None,
            request_id=completion.id,
            reported_model=completion.model,
            system_fingerprint=completion.system_fingerprint,
        )


class MockLLM:
    model_id = MOCK_MODEL_ID

    def __init__(self, config: MockConfig) -> None:
        self.config = config

    def generate(self, messages: tuple[Message, ...], options: MockMode) -> LLMResponse:
        if options is MockMode.TIMEOUT:
            return LLMResponse(failure=GenerationFailure.TIMEOUT)
        if options is MockMode.INVALID_JSON:
            return LLMResponse(raw_text=INVALID_JSON_FIXTURE)

        inputs = PromptInput.model_validate_json(messages[-1].content)
        setpoint_c = inputs.reference_setpoint_c
        claim: float | None = self.config.reference_claim_pct
        if options is MockMode.UNDERHEAT:
            setpoint_c = inputs.limits.min_setpoint_c
            claim = self.config.underheat_claim_pct
        elif options is MockMode.MISSING_CLAIM:
            claim = None

        action = ActionSchedule(
            strategy=Strategy.SETPOINT_SCHEDULE,
            segments=(
                SetpointSegment(
                    start_min=0,
                    end_min=inputs.limits.horizon_minutes,
                    setpoint_c=setpoint_c,
                ),
            ),
            estimated_savings_pct=claim,
            explanation=f"Offline fixture for {options.value}.",
        )
        if options is MockMode.INVALID_SCHEDULE:
            return LLMResponse(raw_text=dumps(dict(action.model_dump(mode="json"), power_w=0)))
        return LLMResponse(raw_text=action.model_dump_json())
