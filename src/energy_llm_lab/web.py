from csv import DictReader
from enum import StrEnum
from logging import getLogger
from pathlib import Path
from re import fullmatch
from threading import Lock
from typing import Annotated, TypeVar

from fastapi import FastAPI, HTTPException, Query, status
from fastapi import Path as ApiPath
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, FiniteFloat, NonNegativeInt

from .baselines import (
    AGGREGATE_FILENAME,
    CASES_FILENAME,
    CONFIG_FILENAME,
    DEFAULT_RESULTS_ROOT,
    ENVIRONMENT_FILENAME,
    MANIFEST_FILENAME,
    RUN_README_FILENAME,
    TRAJECTORIES_DIRNAME,
    Aggregate,
    CaseMetrics,
    ResolvedRun,
    aggregate_cases,
    run_baselines,
    selected_scenarios,
)
from .config import DEFAULT_EXPERIMENT_PATH, Interval, SimulationConfig, StrictModel, read_toml
from .controllers import ExperimentConfig, Method
from .llm_client import DEFAULT_MOCK_PATH, MockConfig
from .physics import ThermalStep
from .runner import CANDIDATES_FILENAME, PROMPTS_FILENAME, RESPONSES_FILENAME, run_mock
from .scenarios import DEFAULT_MANIFEST_PATH, Family, Scenario, ScenarioManifest, Split

ASSET_ROOT = Path(__file__).with_name("web_assets")
RUN_PATTERN = "[0-9]{8}T[0-9]{6}Z-[0-9a-f]{32}"
SCENARIO_PATTERN = "[a-z0-9]+(?:-[a-z0-9]+)*"
COMPLETION_FILES = (
    RUN_README_FILENAME,
    CASES_FILENAME,
    AGGREGATE_FILENAME,
    CONFIG_FILENAME,
    MANIFEST_FILENAME,
)
LOG = getLogger(__name__)

RunId = Annotated[str, ApiPath(pattern=f"^{RUN_PATTERN}$")]
ScenarioId = Annotated[str, ApiPath(pattern=f"^{SCENARIO_PATTERN}$")]
Row = TypeVar("Row", bound=StrictModel)


class RunMode(StrEnum):
    BASELINES = "baselines"
    MOCK = "mock"


class Artifact(StrEnum):
    CASES = CASES_FILENAME
    AGGREGATES = AGGREGATE_FILENAME
    MANIFEST = MANIFEST_FILENAME
    CONFIG = CONFIG_FILENAME
    ENVIRONMENT = ENVIRONMENT_FILENAME
    PROMPTS = PROMPTS_FILENAME
    RESPONSES = RESPONSES_FILENAME
    CANDIDATES = CANDIDATES_FILENAME


class WebPaths(StrictModel):
    experiment: Path = DEFAULT_EXPERIMENT_PATH
    manifest: Path = DEFAULT_MANIFEST_PATH
    mock: Path = DEFAULT_MOCK_PATH
    results: Path = DEFAULT_RESULTS_ROOT


class RunRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    mode: RunMode
    split: Split


class RunSummary(StrictModel):
    run_id: str
    mode: RunMode
    split: Split | None


class WebScenario(StrictModel):
    scenario_id: str
    family: Family
    split: Split
    description: str
    horizon_s: int
    service_min_c: FiniteFloat
    max_temperature_c: FiniteFloat
    demand: tuple[Interval, ...]


class RunDetails(RunSummary):
    simulation: SimulationConfig
    scenarios: tuple[WebScenario, ...]
    aggregates: tuple[Aggregate, ...]
    cases: tuple[CaseMetrics, ...]
    artifacts: tuple[Artifact, ...]


class Trajectory(StrictModel):
    times_s: tuple[int, ...]
    temperatures_c: tuple[FiniteFloat, ...]
    energy_kwh: tuple[FiniteFloat, ...]


def _csv_rows(path: Path, model: type[Row]) -> list[Row]:
    with path.open(encoding="utf-8", newline="") as file:
        return [
            model.model_validate({key: value or None for key, value in row.items()}, strict=False)
            for row in DictReader(file)
        ]


def _complete(path: Path) -> bool:
    return (
        path.is_dir()
        and not path.is_symlink()
        and all((path / filename).is_file() for filename in COMPLETION_FILES)
    )


def _summary(resolved: ResolvedRun) -> RunSummary:
    mode = RunMode.MOCK if resolved.mock is not None else RunMode.BASELINES
    return RunSummary(run_id=resolved.run_id, mode=mode, split=resolved.split)


def _read_resolved(path: Path) -> ResolvedRun:
    resolved = ResolvedRun.model_validate_json((path / CONFIG_FILENAME).read_bytes())
    if resolved.run_id != path.name:
        raise ValueError("Resolved run ID differs from directory name")
    return resolved


def _web_scenario(scenario: Scenario) -> WebScenario:
    return WebScenario(
        scenario_id=scenario.scenario_id,
        family=scenario.family,
        split=scenario.split,
        description=scenario.description,
        horizon_s=scenario.horizon_s,
        service_min_c=scenario.plant.service_min_c,
        max_temperature_c=scenario.plant.max_temperature_c,
        demand=tuple(
            Interval(start_s=segment.start_s, end_s=segment.end_s)
            for segment in scenario.conditions.segments
            if segment.value.flow_kg_s > 0
        ),
    )


def _existing_file(directory: Path, path: Path) -> Path:
    if not path.is_file() or not path.resolve().is_relative_to(directory.resolve()):
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Artifact not found")
    return path


def create_app(paths: WebPaths | None = None) -> FastAPI:
    paths = paths or WebPaths()
    run_lock = Lock()
    app = FastAPI(title="Energy LLM Lab", docs_url=None, redoc_url=None)
    app.mount("/assets", StaticFiles(directory=ASSET_ROOT), name="assets")

    def completed_run(run_id: str) -> Path:
        directory = paths.results / run_id
        if not _complete(directory):
            raise HTTPException(status.HTTP_404_NOT_FOUND, "Completed run not found")
        return directory

    @app.get("/", response_class=FileResponse, include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(ASSET_ROOT / "index.html", media_type="text/html")

    @app.get("/health", include_in_schema=False)
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/api/runs")
    def history() -> tuple[RunSummary, ...]:
        summaries = []
        if paths.results.is_dir():
            for path in sorted(paths.results.iterdir(), reverse=True):
                if fullmatch(RUN_PATTERN, path.name) and _complete(path):
                    try:
                        summaries.append(_summary(_read_resolved(path)))
                    except (OSError, ValueError):
                        LOG.warning("Skipping unreadable run %s", path.name, exc_info=True)
        return tuple(summaries)

    @app.post("/api/runs", status_code=status.HTTP_201_CREATED)
    def launch(request: RunRequest) -> RunSummary:
        if not run_lock.acquire(blocking=False):
            raise HTTPException(status.HTTP_409_CONFLICT, "A run is already in progress")
        try:
            experiment = read_toml(paths.experiment, ExperimentConfig)
            manifest = ScenarioManifest.model_validate_json(paths.manifest.read_bytes())
            if request.mode is RunMode.MOCK:
                mock = read_toml(paths.mock, MockConfig)
                path = run_mock(manifest, experiment.controller, mock, paths.results, request.split)
            else:
                path = run_baselines(manifest, experiment.controller, paths.results, request.split)
            return _summary(_read_resolved(path))
        except (OSError, ValueError, RuntimeError) as error:
            LOG.exception("Failed to complete %s run on %s", request.mode, request.split)
            raise HTTPException(
                status.HTTP_500_INTERNAL_SERVER_ERROR, "Run failed; see the container log"
            ) from error
        finally:
            run_lock.release()

    @app.get("/api/runs/{run_id}")
    def details(run_id: RunId) -> RunDetails:
        path = completed_run(run_id)
        resolved = _read_resolved(path)
        manifest = ScenarioManifest.model_validate_json((path / MANIFEST_FILENAME).read_bytes())
        cases = _csv_rows(path / CASES_FILENAME, CaseMetrics)
        methods = tuple(dict.fromkeys(case.method for case in cases))
        return RunDetails(
            **_summary(resolved).model_dump(),
            simulation=resolved.simulation,
            scenarios=tuple(
                _web_scenario(scenario) for scenario in selected_scenarios(manifest, resolved.split)
            ),
            aggregates=tuple(aggregate_cases(method, cases) for method in methods),
            cases=tuple(cases),
            artifacts=tuple(artifact for artifact in Artifact if (path / artifact.value).is_file()),
        )

    @app.get("/api/runs/{run_id}/scenarios/{scenario_id}/trajectory")
    def trajectory(
        run_id: RunId,
        scenario_id: ScenarioId,
        method: Method,
        replicate: Annotated[NonNegativeInt, Query()] = 0,
    ) -> Trajectory:
        path = completed_run(run_id)
        if (method is Method.MOCK) != (replicate > 0):
            raise HTTPException(status.HTTP_404_NOT_FOUND, "Trajectory not found")
        suffix = f"-{replicate:02d}" if method is Method.MOCK else ""
        source = _existing_file(
            path, path / TRAJECTORIES_DIRNAME / scenario_id / f"{method.value}{suffix}.csv"
        )
        steps = _csv_rows(source, ThermalStep)
        if not steps:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "Trajectory has no steps")
        return Trajectory(
            times_s=(steps[0].start_s, *(step.end_s for step in steps)),
            temperatures_c=(
                steps[0].start_temperature_c,
                *(step.end_temperature_c for step in steps),
            ),
            energy_kwh=(0.0, *(step.cumulative_energy_kwh for step in steps)),
        )

    @app.get("/api/runs/{run_id}/artifacts/{artifact}", response_class=FileResponse)
    def download(run_id: RunId, artifact: Artifact) -> FileResponse:
        path = completed_run(run_id)
        source = _existing_file(path, path / artifact.value)
        return FileResponse(source, filename=artifact.value)

    return app
