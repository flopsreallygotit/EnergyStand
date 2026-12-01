from csv import DictReader
from pathlib import Path

from typer.testing import CliRunner

from energy_llm_lab.cli import app
from energy_llm_lab.config import DEFAULT_EXPERIMENT_PATH, read_toml
from energy_llm_lab.controllers import ExperimentConfig, Method
from energy_llm_lab.llm_client import DEFAULT_MOCK_PATH, MockConfig, MockMode
from energy_llm_lab.reports import BootstrapConfig, _bootstrap
from energy_llm_lab.robustness import ROBUSTNESS_FILENAME
from energy_llm_lab.runner import run_mock
from energy_llm_lab.scenarios import DEFAULT_MANIFEST_PATH, Family, ScenarioManifest, Split


def test_report_uses_saved_schedules_and_suppresses_savings_when_th_fails(tmp_path: Path) -> None:
    experiment = read_toml(DEFAULT_EXPERIMENT_PATH, ExperimentConfig)
    manifest = ScenarioManifest.model_validate_json(DEFAULT_MANIFEST_PATH.read_bytes())
    scenario = next(
        scenario
        for scenario in manifest.scenarios
        if scenario.split is Split.DEV and scenario.family is Family.STEADY_DRAW
    )
    mock = read_toml(DEFAULT_MOCK_PATH, MockConfig)
    archive = run_mock(
        manifest.model_copy(update={"scenarios": (scenario,)}),
        experiment.controller,
        mock.model_copy(update={"modes": (MockMode.REFERENCE, MockMode.INVALID_JSON)}),
        tmp_path,
        Split.DEV,
    )
    config = tmp_path / "robust_test.toml"
    config.write_text(
        "[stress]\nloss_fraction=0.2\nambient_delta_c=5\ninlet_delta_c=300\nflow_fraction=0.15\n"
        "[bootstrap]\nseed=1729\nsamples=10\nconfidence=0.95\n"
    )
    output = tmp_path / "analysis"
    report = CliRunner().invoke(
        app,
        [
            "report",
            "--analysis-config",
            str(config),
            "--output",
            str(output),
            str(archive),
        ],
    )
    assert report.exit_code == 0, report.output
    with (output / ROBUSTNESS_FILENAME).open() as file:
        rows = list(DictReader(file))
    assert len(rows) == 16 * 4
    assert {int(row["variant"]) for row in rows} == set(range(1, 17))
    failed_th = {row["variant"] for row in rows if row["baseline_feasible"] == "False"}
    assert failed_th
    assert all(not row["saving_feasible_pct"] for row in rows if row["variant"] in failed_th)
    reference = {row["variant"]: row for row in rows if row["method"] == Method.TH}
    for row in rows:
        if row["method"] == Method.MOCK and row["replicate"] == "1":
            assert row["E_candidate_kWh"] == reference[row["variant"]]["E_candidate_kWh"]
        if row["method"] == Method.MOCK and row["replicate"] == "2":
            assert not row["E_candidate_kWh"]
            assert row["failure_reason"] == "invalid_json"


def test_cluster_bootstrap_respects_family_boundaries() -> None:
    config = BootstrapConfig(seed=1729, samples=1000, confidence=0.95)
    families = {Family.STEADY_DRAW: [100.0, 100.0], Family.LONG_IDLE: [0.0, 0.0]}
    assert _bootstrap(families, config) == (50, 50)
    assert _bootstrap({Family.STEADY_DRAW: [100.0]}, config) == (None, None)
