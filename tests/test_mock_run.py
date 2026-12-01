from csv import DictReader
from pathlib import Path

import pytest
from typer.testing import CliRunner

from energy_llm_lab.baselines import AGGREGATE_FILENAME, CASES_FILENAME, TRAJECTORIES_DIRNAME
from energy_llm_lab.cli import app
from energy_llm_lab.config import DEFAULT_EXPERIMENT_PATH
from energy_llm_lab.controllers import Method
from energy_llm_lab.llm_client import DEFAULT_MOCK_PATH, GenerationFailure, MockLLM, MockMode
from energy_llm_lab.runner import (
    CANDIDATES_FILENAME,
    PROMPTS_FILENAME,
    RESPONSES_FILENAME,
    ResponseRecord,
)
from energy_llm_lab.scenarios import DEFAULT_MANIFEST_PATH
from energy_llm_lab.schema import ParseFailure

ROOT = Path(__file__).resolve().parents[1]


def _run(tmp_path: Path) -> Path:
    result = CliRunner().invoke(
        app,
        [
            "run-llm",
            "--manifest",
            str(ROOT / DEFAULT_MANIFEST_PATH),
            "--experiment-config",
            str(ROOT / DEFAULT_EXPERIMENT_PATH),
            "--mock-config",
            str(ROOT / DEFAULT_MOCK_PATH),
            "--output-root",
            str(tmp_path),
        ],
    )
    assert result.exit_code == 0, result.output
    return Path(result.output.strip())


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as file:
        return list(DictReader(file))


def test_mock_outcomes_and_replay(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = _run(tmp_path)
    second = _run(tmp_path)
    for name in (PROMPTS_FILENAME, CANDIDATES_FILENAME):
        assert (path / name).read_bytes() == (second / name).read_bytes()
    first_responses, second_responses = (
        [
            ResponseRecord.model_validate_json(line).model_dump(exclude={"latency_s"})
            for line in (run_path / RESPONSES_FILENAME).read_text().splitlines()
        ]
        for run_path in (path, second)
    )
    assert first_responses == second_responses
    cases = _rows(path / CASES_FILENAME)
    mock = [case for case in cases if case["method"] == Method.MOCK.value]
    assert len(cases) == 48
    assert len(mock) == 36
    assert len(list((path / TRAJECTORIES_DIRNAME).glob("*/*.csv"))) == 30
    assert sum(case["failure_reason"] == ParseFailure.JSON.value for case in mock) == 6
    assert sum(case["failure_reason"] == ParseFailure.SCHEDULE.value for case in mock) == 6
    assert sum(case["failure_reason"] == GenerationFailure.TIMEOUT.value for case in mock) == 6
    assert sum(case["claim_missing"] == "True" for case in mock) == 6
    assert all(not case["E_candidate_kWh"] for case in mock if case["parse_ok"] == "False")
    assert all(not case["claim_abs_error_pp"] for case in mock if case["feasible"] == "False")
    assert all(not case["input_tokens"] and not case["output_tokens"] for case in mock)
    parsed_infeasible = [
        case for case in mock if case["parse_ok"] == "True" and case["feasible"] == "False"
    ]
    assert len(parsed_infeasible) == 6
    assert all(
        case["E_candidate_kWh"] and case["saving_raw_pct"] and not case["saving_feasible_pct"]
        for case in parsed_infeasible
    )
    aggregate = next(
        row for row in _rows(path / AGGREGATE_FILENAME) if row["method"] == Method.MOCK.value
    )
    assert int(aggregate["n_parse_ok"]) == 18
    assert int(aggregate["n_feasible"]) == 12
    assert int(aggregate["n_numeric_claims"]) == 12
    assert float(aggregate["claim_coverage_rate"]) == pytest.approx(1 / 3)
    assert float(aggregate["median_claim_abs_error_pp"]) == 2.0
    for response in first_responses:
        if response["attempt"]["fixture"] is MockMode.TIMEOUT:
            assert response["response"]["raw_text"] is None
        elif response["attempt"]["fixture"] is MockMode.INVALID_JSON:
            assert response["response"]["raw_text"]

    def unexpected_generate(*args, **kwargs):
        pytest.fail("Replay must not call MockLLM")

    monkeypatch.setattr(MockLLM, "generate", unexpected_generate)
    metrics = (path / CASES_FILENAME).read_bytes()
    (path / CASES_FILENAME).unlink()
    replay = CliRunner().invoke(app, ["evaluate", str(path)])
    assert replay.exit_code == 0, replay.output
    assert (path / CASES_FILENAME).read_bytes() == metrics

    archive = path / CANDIDATES_FILENAME
    archive.write_text("\n".join(archive.read_text().splitlines()[:-1]) + "\n")
    rejected = CliRunner().invoke(app, ["evaluate", str(path)])
    assert rejected.exit_code == 1
    assert "missing, duplicated or unexpected" in rejected.output
