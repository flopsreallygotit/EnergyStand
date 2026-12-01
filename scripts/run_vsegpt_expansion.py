"""Run the VseGPT extension and report from the saved archives."""

from decimal import Decimal
from fcntl import LOCK_EX, LOCK_NB, flock
from hashlib import sha256
from os import getenv
from pathlib import Path
from subprocess import check_output
from tarfile import open as tar_open
from typing import Annotated

import typer
from pydantic import Field, NonNegativeInt, PositiveInt

from energy_llm_lab.baselines import RUN_README_FILENAME, _environment, selected_scenarios
from energy_llm_lab.config import DEFAULT_EXPERIMENT_PATH, StrictModel, read_toml
from energy_llm_lab.controllers import ExperimentConfig, Method
from energy_llm_lab.llm_client import MAX_RESPONSE_RETRIES, OpenAIConfig
from energy_llm_lab.reports import (
    DEFAULT_ANALYSIS_PATH,
    TARIFF_FILENAME,
    AnalysisConfig,
    Tariff,
    summarize_nominal,
    write_analysis,
)
from energy_llm_lab.robustness import load_archive
from energy_llm_lab.runner import (
    RESPONSE_RETRIES_FILENAME,
    RESPONSES_FILENAME,
    ResponseRecord,
    ResponseRetryRecord,
    _read_records,
    load_run_inputs,
    run_openai,
)
from energy_llm_lab.scenarios import ScenarioManifest, Split

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_STUDY = ROOT / "configs/vsegpt-expansion.toml"
DEFAULT_OUTPUT = ROOT / "results/vsegpt-expansion"
SOURCE_DIR = ROOT / "src/energy_llm_lab"
SOURCES = (Path("pyproject.toml"), Path("uv.lock"), Path("scripts") / Path(__file__).name)


class VseGPTTariff(Tariff):
    model_id: str = Field(pattern=r"^[a-z0-9.-]+/[a-z0-9.-]+$")
    source: str = "https://vsegpt.ru/Docs/Models"
    currency: str = "RUB"
    tokens_per_unit: PositiveInt = 1000

    def estimate(self, input_tokens: int, output_tokens: int) -> Decimal:
        return (
            self.prompt_per_unit * input_tokens + self.completion_per_unit * output_tokens
        ) / self.tokens_per_unit


class Study(StrictModel):
    profile: Path
    manifest: Path
    methods: tuple[Method, ...]
    response_retries: NonNegativeInt = Field(le=MAX_RESPONSE_RETRIES)
    budget_rub: Decimal = Field(gt=0)
    reference_input_tokens: PositiveInt
    reference_output_tokens: PositiveInt
    reference_runs: tuple[Path, ...] = ()
    models: tuple[VseGPTTariff, ...] = Field(min_length=1)


class StudySnapshot(StrictModel):
    study: Study
    profile: OpenAIConfig
    experiment: ExperimentConfig
    analysis: AnalysisConfig
    manifest_sha256: str
    source_sha256: str
    launcher_sha256: str


def save_snapshot(output: Path, snapshot: StudySnapshot, manifest_bytes: bytes) -> None:
    path = output / "study.resolved.json"
    if path.exists():
        saved = StudySnapshot.model_validate_json(path.read_bytes())
        if saved != snapshot:
            raise ValueError("Изменились настройки или исходный код. Укажите новый каталог.")
        if (output / "scenario_manifest.json").read_bytes() != manifest_bytes:
            raise ValueError("Сохранённый манифест сценариев изменён.")
        return

    (output / "scenario_manifest.json").write_bytes(manifest_bytes)
    (output / "git-head.txt").write_bytes(check_output(["git", "rev-parse", "HEAD"], cwd=ROOT))
    archive_path = output / "source-snapshot.tar.gz"
    with tar_open(archive_path, "w:gz") as archive:
        for file in sorted(SOURCE_DIR.rglob("*")):
            if file.is_file() and "__pycache__" not in file.parts:
                archive.add(file, arcname=file.relative_to(ROOT))
        for path_to_archive in SOURCES:
            archive.add(ROOT / path_to_archive, arcname=path_to_archive)
    digest = sha256(archive_path.read_bytes()).hexdigest()
    (output / "source-snapshot.sha256").write_text(f"{digest}  {archive_path.name}\n")
    path.write_text(snapshot.model_dump_json(indent=2) + "\n")


def collect(
    output: Path,
    snapshot: StudySnapshot,
    manifest: ScenarioManifest,
) -> None:
    study = snapshot.study
    reference_scenarios = selected_scenarios(manifest, Split.TEST)
    references = []
    for relative in study.reference_runs:
        path = ROOT / relative
        if not path.is_dir():
            typer.echo(f"Предыдущий архив отсутствует: {path}", err=True)
            continue
        resolved, scenarios = load_run_inputs(path)
        if (
            scenarios != reference_scenarios
            or resolved.controller != snapshot.experiment.controller
            or resolved.simulation != manifest.simulation
        ):
            raise ValueError(f"Предыдущий архив несовместим со сценарием исследования: {path}")
        references.append(path)

    completed: list[Path] = []
    pending: list[tuple[VseGPTTariff, OpenAIConfig, Path]] = []
    failures: list[str] = []
    spent = Decimal(0)
    for tariff in study.models:
        config = OpenAIConfig.model_validate(
            {**snapshot.profile.model_dump(), "model_id": tariff.model_id}
        )
        folder = output / "runs" / tariff.model_id
        archives = sorted(folder.glob(f"*/{RUN_README_FILENAME}"))
        if len(archives) > 1:
            raise ValueError(f"Найдено несколько завершённых архивов: {folder}")
        if archives:
            run = archives[0].parent
            completed.append(run)
            spent += check_archive(run, tariff, failures)
        else:
            pending.append((tariff, config, folder))
        if folder.is_dir():
            for run in sorted(folder.iterdir()):
                if run.is_dir() and run not in completed:
                    spent += partial_cost(run, tariff)
    if pending:
        key_env = snapshot.profile.api_key_env
        if not key_env or not getenv(key_env):
            raise ValueError("Отсутствует ключ VseGPT. Передайте .env через uv --env-file.")

    for tariff, config, folder in pending:
        estimate = tariff.estimate(study.reference_input_tokens, study.reference_output_tokens)
        if spent + estimate > study.budget_rub:
            failures.append(f"{tariff.model_id}: превышен расчётный бюджет следующего прогона")
            continue
        typer.echo(f"Начало: {tariff.model_id}, оценка {estimate:.2f} ₽.")
        existing = set(folder.iterdir()) if folder.is_dir() else set()
        try:
            run = run_openai(manifest, snapshot.experiment.controller, config, folder, Split.TEST)
        except (OSError, ValueError) as error:
            failures.append(f"{tariff.model_id}: {error}")
            typer.echo(failures[-1], err=True)
            if folder.is_dir():
                for partial in set(folder.iterdir()) - existing:
                    spent += partial_cost(partial, tariff)
            continue
        completed.append(run)
        spent += check_archive(run, tariff, failures)
        typer.echo(f"Сохранено: {run}. Расчётные затраты серии {spent:.2f} ₽.")

    if completed:
        write_analysis([*references, *completed], output / "report", snapshot.analysis, plots=True)
    typer.echo(f"Завершено моделей: {len(completed)}/{len(study.models)}.")
    if failures:
        typer.echo("\n".join(failures), err=True)
        raise typer.Exit(1)


def check_archive(path: Path, tariff: VseGPTTariff, failures: list[str]) -> Decimal:
    archive = load_archive(path)
    tariff_path = path / TARIFF_FILENAME
    if not tariff_path.is_file():
        tariff_path.write_text(tariff.model_dump_json(indent=2) + "\n")
    rows = [row for row in summarize_nominal(archive) if row.n_parse_ok is not None]
    for row in rows:
        if row.n_parse_ok == 0:
            failures.append(f"{tariff.model_id}, {row.method}: ни одного корректного ответа")
    return sum(
        (row.estimated_cost_reported or Decimal(0) for row in rows),
        start=Decimal(0),
    )


def partial_cost(path: Path, tariff: VseGPTTariff) -> Decimal:
    retries_path = path / RESPONSE_RETRIES_FILENAME
    replies_path = path / RESPONSES_FILENAME
    retries = (
        tuple(_read_records(retries_path, ResponseRetryRecord)) if retries_path.is_file() else ()
    )
    retried = {retry.prompt.attempt for retry in retries}
    records = [retry.response for retry in retries]
    if replies_path.is_file():
        records.extend(
            row for row in _read_records(replies_path, ResponseRecord) if row.attempt not in retried
        )
    return tariff.estimate(
        sum(row.response.input_tokens or 0 for row in records),
        sum(row.response.output_tokens or 0 for row in records),
    )


def main(
    study_path: Annotated[
        Path, typer.Option("--study", exists=True, dir_okay=False)
    ] = DEFAULT_STUDY,
    output: Annotated[Path, typer.Option(file_okay=False)] = DEFAULT_OUTPUT,
    dry_run: Annotated[bool, typer.Option(help="Показать план без запросов к VseGPT.")] = False,
) -> None:
    study = read_toml(study_path, Study)
    if len({tariff.model_id for tariff in study.models}) != len(study.models):
        raise ValueError("Идентификаторы моделей должны различаться.")
    profile = read_toml(ROOT / study.profile, OpenAIConfig)
    profile = OpenAIConfig.model_validate(
        {
            **profile.model_dump(),
            "methods": study.methods,
            "response_retries": study.response_retries,
        }
    )
    manifest_bytes = (ROOT / study.manifest).read_bytes()
    manifest = ScenarioManifest.model_validate_json(manifest_bytes)
    n_scenarios = len(selected_scenarios(manifest, Split.TEST))
    requests = (
        n_scenarios
        * profile.replicates
        * sum(1 + profile.revision_count(method) for method in profile.methods)
    )
    if requests > profile.max_requests:
        raise ValueError(f"{requests} этапов превышают лимит профиля {profile.max_requests}.")
    if dry_run:
        typer.echo(
            f"{n_scenarios} сценариев, {profile.replicates} повтора, {requests} этапов на модель."
        )
        for tariff in study.models:
            cost = tariff.estimate(study.reference_input_tokens, study.reference_output_tokens)
            typer.echo(f"{tariff.model_id} — {cost:.2f} ₽")
        return

    snapshot = StudySnapshot(
        study=study,
        profile=profile,
        experiment=read_toml(ROOT / DEFAULT_EXPERIMENT_PATH, ExperimentConfig),
        analysis=read_toml(ROOT / DEFAULT_ANALYSIS_PATH, AnalysisConfig),
        manifest_sha256=sha256(manifest_bytes).hexdigest(),
        source_sha256=_environment().source_sha256,
        launcher_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
    )
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    with (output / "batch.lock").open("a") as lock:
        try:
            flock(lock, LOCK_EX | LOCK_NB)
        except BlockingIOError as error:
            raise ValueError(f"В этот каталог уже пишет другой процесс: {output}") from error
        save_snapshot(output, snapshot, manifest_bytes)
        collect(output, snapshot, manifest)


if __name__ == "__main__":
    typer.run(main)
