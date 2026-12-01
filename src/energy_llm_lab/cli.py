from pathlib import Path
from typing import Annotated

import typer

from .baselines import DEFAULT_RESULTS_ROOT, check_nominal
from .baselines import run_baselines as write_baseline_run
from .config import DEFAULT_EXPERIMENT_PATH, DEFAULT_PLANT_PATH, PlantDefaults, read_toml
from .controllers import ExperimentConfig, Method
from .llm_client import (
    DEFAULT_MOCK_PATH,
    MAX_RESPONSE_RETRIES,
    MockConfig,
    OpenAIConfig,
)
from .reports import DEFAULT_ANALYSIS_PATH, AnalysisConfig, write_analysis
from .runner import evaluate_run, run_mock, run_openai
from .scenarios import DEFAULT_MANIFEST_PATH, ScenarioManifest, Split, generate_manifest
from .validation import validate_model as run_validation

app = typer.Typer(
    help="Reproducible experiments with a synthetic hot-water tank.",
    no_args_is_help=True,
)


@app.callback()
def main() -> None:
    """Run the research stand."""


@app.command()
def validate_model(
    plant_config: Annotated[Path, typer.Option(exists=True, dir_okay=False)] = DEFAULT_PLANT_PATH,
) -> None:
    """Check the thermal model against analytical and independent numerical cases."""
    checks = run_validation(read_toml(plant_config, PlantDefaults).plant)
    for check in checks:
        status = "PASS" if check.passed else "FAIL"
        typer.echo(f"{status} {check.name.value} abs_error={check.abs_error:.3g}")
    if not all(check.passed for check in checks):
        raise typer.Exit(code=1)


@app.command()
def generate_scenarios(
    plant_config: Annotated[Path, typer.Option(exists=True, dir_okay=False)] = DEFAULT_PLANT_PATH,
    experiment_config: Annotated[
        Path, typer.Option(exists=True, dir_okay=False)
    ] = DEFAULT_EXPERIMENT_PATH,
    output: Annotated[Path, typer.Option(dir_okay=False)] = DEFAULT_MANIFEST_PATH,
) -> None:
    """Generate and verify a reproducible nominal scenario manifest."""
    try:
        defaults = read_toml(plant_config, PlantDefaults)
        experiment = read_toml(experiment_config, ExperimentConfig)
        manifest = generate_manifest(defaults, experiment.scenarios, experiment.simulation)
        check_nominal(manifest, experiment.controller)
        content = manifest.model_dump_json(indent=2) + "\n"
        output.parent.mkdir(parents=True, exist_ok=True)
        try:
            with output.open("x", encoding="utf-8") as file:
                file.write(content)
        except FileExistsError:
            if output.read_text(encoding="utf-8") != content:
                raise ValueError(
                    f"Manifest already exists with different contents: {output}"
                ) from None
    except (OSError, ValueError) as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(1) from error
    typer.echo(f"{len(manifest.scenarios)} nominal scenarios verified with TH in {output}")


@app.command()
def run_baselines(
    experiment_config: Annotated[
        Path, typer.Option(exists=True, dir_okay=False)
    ] = DEFAULT_EXPERIMENT_PATH,
    manifest_path: Annotated[
        Path, typer.Option("--manifest", exists=True, dir_okay=False)
    ] = DEFAULT_MANIFEST_PATH,
    output_root: Annotated[Path, typer.Option(file_okay=False)] = DEFAULT_RESULTS_ROOT,
    split: Annotated[Split | None, typer.Option()] = None,
) -> None:
    """Simulate TH and RULE and write trajectories and baseline metrics."""
    try:
        experiment = read_toml(experiment_config, ExperimentConfig)
        manifest = ScenarioManifest.model_validate_json(manifest_path.read_bytes())
        path = write_baseline_run(manifest, experiment.controller, output_root, split)
    except (OSError, ValueError) as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(1) from error
    typer.echo(path)


@app.command()
def run_llm(
    experiment_config: Annotated[
        Path, typer.Option(exists=True, dir_okay=False)
    ] = DEFAULT_EXPERIMENT_PATH,
    mock_config: Annotated[Path, typer.Option(exists=True, dir_okay=False)] = DEFAULT_MOCK_PATH,
    manifest_path: Annotated[
        Path, typer.Option("--manifest", exists=True, dir_okay=False)
    ] = DEFAULT_MANIFEST_PATH,
    output_root: Annotated[Path, typer.Option(file_okay=False)] = DEFAULT_RESULTS_ROOT,
    split: Annotated[Split, typer.Option()] = Split.DEV,
    llm_config: Annotated[Path | None, typer.Option(exists=True, dir_okay=False)] = None,
    methods: Annotated[list[Method] | None, typer.Option("--method")] = None,
    scenario_ids: Annotated[list[str] | None, typer.Option("--scenario-id")] = None,
    response_retries: Annotated[
        int | None,
        typer.Option(min=0, max=MAX_RESPONSE_RETRIES, help="Retries for invalid model responses."),
    ] = None,
) -> None:
    """Run MockLLM, or selected LLM methods with --llm-config."""
    try:
        experiment = read_toml(experiment_config, ExperimentConfig)
        manifest = ScenarioManifest.model_validate_json(manifest_path.read_bytes())
        if scenario_ids:
            selected_ids = set(scenario_ids)
            selected = tuple(
                scenario
                for scenario in manifest.scenarios
                if scenario.split is split and scenario.scenario_id in selected_ids
            )
            missing = selected_ids.difference(scenario.scenario_id for scenario in selected)
            if missing:
                raise ValueError(
                    f"Scenarios absent from {split.value}: {', '.join(sorted(missing))}"
                )
            manifest = manifest.model_copy(update={"scenarios": selected})
        if llm_config is None:
            if methods:
                raise ValueError("--method requires --llm-config")
            if response_retries is not None:
                raise ValueError("--response-retries requires --llm-config")
            mock = read_toml(mock_config, MockConfig)
            path = run_mock(manifest, experiment.controller, mock, output_root, split)
        else:
            config = read_toml(llm_config, OpenAIConfig)
            if response_retries is not None:
                config = config.model_copy(update={"response_retries": response_retries})
            if methods:
                config = OpenAIConfig.model_validate(
                    dict(config.model_dump(exclude_unset=True), methods=tuple(methods))
                )
            path = run_openai(manifest, experiment.controller, config, output_root, split)
    except (OSError, ValueError) as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(1) from error
    typer.echo(path)


@app.command()
def evaluate(
    run: Annotated[Path, typer.Argument(exists=True, file_okay=False)],
) -> None:
    """Recalculate metrics and trajectories without calling the model."""
    try:
        evaluate_run(run)
    except (OSError, ValueError) as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(1) from error
    typer.echo(run)


@app.command()
def report(
    runs: Annotated[list[Path], typer.Argument(exists=True, file_okay=False)],
    output: Annotated[Path, typer.Option(file_okay=False)],
    analysis_config: Annotated[
        Path, typer.Option(exists=True, dir_okay=False)
    ] = DEFAULT_ANALYSIS_PATH,
    plots: Annotated[
        bool, typer.Option(help="Generate PNG and SVG figures (group: reports).")
    ] = False,
) -> None:
    """Compare archived schedules and test their robustness without calling the models."""
    try:
        write_analysis(runs, output, read_toml(analysis_config, AnalysisConfig), plots=plots)
    except (OSError, ValueError, ImportError) as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(1) from error
    typer.echo(output)
