from collections.abc import Iterable
from csv import DictWriter
from datetime import UTC, datetime
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from platform import platform, python_version
from statistics import median
from uuid import uuid4

from pydantic import FiniteFloat, NonNegativeInt

from .config import SimulationConfig, StrictModel
from .controllers import (
    BASELINE_METHODS,
    ControllerConfig,
    Method,
    baseline_schedule,
    simulate_schedule,
)
from .evaluator import Evaluation, Violation, assess, evaluate
from .llm_client import MockConfig, OpenAIConfig
from .physics import SimulationResult
from .scenarios import Scenario, ScenarioManifest, Split

DEFAULT_RESULTS_ROOT = Path("results")
CONFIG_FILENAME = "config.resolved.json"
ENVIRONMENT_FILENAME = "environment.json"
MANIFEST_FILENAME = "scenario_manifest.json"
CASES_FILENAME = "case_metrics.csv"
AGGREGATE_FILENAME = "aggregate_metrics.csv"
TRAJECTORIES_DIRNAME = "trajectories"
RUN_README_FILENAME = "README.md"
REPLICATE_BASELINE = 0


class CaseMetrics(StrictModel):
    run_id: str
    scenario_id: str
    replicate: NonNegativeInt = REPLICATE_BASELINE
    method: Method
    model_id: str | None = None
    prompt_version: str | None = None
    split: Split
    parse_ok: bool | None = None
    feasible: bool
    baseline_feasible: bool
    failure_reason: str | None
    E_base_kWh: FiniteFloat
    E_candidate_kWh: FiniteFloat | None = None
    saving_raw_pct: FiniteFloat | None = None
    saving_feasible_pct: FiniteFloat | None = None
    claimed_saving_pct: FiniteFloat | None = None
    claim_abs_error_pp: FiniteFloat | None = None
    terminal_delta_C: FiniteFloat | None = None
    service_violation_minutes: FiniteFloat | None = None
    overheat_c: FiniteFloat | None = None
    power_excess_w: FiniteFloat | None = None
    latency_s: FiniteFloat | None = None
    input_tokens: NonNegativeInt | None = None
    output_tokens: NonNegativeInt | None = None
    sim_tool_calls: NonNegativeInt = 0
    llm_calls: NonNegativeInt = 0
    claim_missing: bool | None = None


class Aggregate(StrictModel):
    method: Method
    n: NonNegativeInt
    n_feasible: NonNegativeInt
    n_baseline_feasible: NonNegativeInt
    n_saving_evaluable: NonNegativeInt
    median_energy_kwh: FiniteFloat | None
    median_saving_feasible_pct: FiniteFloat | None
    n_parse_ok: NonNegativeInt | None
    n_numeric_claims: NonNegativeInt | None
    parse_success_rate: FiniteFloat | None
    feasibility_rate: FiniteFloat
    claim_coverage_rate: FiniteFloat | None
    median_claim_abs_error_pp: FiniteFloat | None


class ResolvedRun(StrictModel):
    run_id: str
    controller: ControllerConfig
    simulation: SimulationConfig
    scenario_manifest_sha256: str
    split: Split | None
    mock: MockConfig | None = None
    openai: OpenAIConfig | None = None


class RunEnvironment(StrictModel):
    source_sha256: str
    python: str
    platform: str
    distributions: dict[str, str]


def run_baseline(
    scenario: Scenario, method: Method, config: ControllerConfig, step_s: int
) -> SimulationResult:
    schedule = baseline_schedule(method, scenario, config)
    return simulate_schedule(scenario, schedule, config, step_s)


def check_nominal(manifest: ScenarioManifest, controller: ControllerConfig) -> None:
    failures: list[str] = []
    for scenario in manifest.scenarios:
        reference = run_baseline(scenario, Method.TH, controller, manifest.simulation.step_s)
        status = assess(reference, scenario.plant, manifest.simulation, reference.end_temperature_c)
        if not status.feasible:
            failures.append(f"{scenario.scenario_id} ({_violations(status.violations)})")
    if failures:
        raise ValueError(f"Infeasible nominal TH scenarios: {', '.join(failures)}")


def _violations(violations: tuple[Violation, ...]) -> str | None:
    return ",".join(violation.value for violation in violations) if violations else None


def case_from_evaluation(
    run_id: str, scenario: Scenario, method: Method, evaluation: Evaluation
) -> CaseMetrics:
    status = evaluation.candidate
    return CaseMetrics(
        run_id=run_id,
        scenario_id=scenario.scenario_id,
        split=scenario.split,
        method=method,
        feasible=status.feasible,
        baseline_feasible=evaluation.baseline.feasible,
        failure_reason=_violations(status.violations),
        E_base_kWh=evaluation.energy_base_kwh,
        E_candidate_kWh=evaluation.energy_candidate_kwh,
        saving_raw_pct=evaluation.saving_raw_pct,
        saving_feasible_pct=evaluation.saving_feasible_pct,
        terminal_delta_C=status.terminal_delta_c,
        service_violation_minutes=status.service_violation_minutes,
        overheat_c=status.overheat_c,
        power_excess_w=status.power_excess_w,
    )


def write_csv(path: Path, records: Iterable[StrictModel]) -> None:
    rows = iter(records)
    first = next(rows)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = DictWriter(file, fieldnames=list(type(first).model_fields))
        writer.writeheader()
        writer.writerow(first.model_dump(mode="json"))
        writer.writerows(row.model_dump(mode="json") for row in rows)


def _write_json(path: Path, data: StrictModel) -> str:
    content = data.model_dump_json(indent=2) + "\n"
    path.write_text(content, encoding="utf-8")
    return sha256(content.encode()).hexdigest()


def _environment() -> RunEnvironment:
    digest = sha256()
    for source in sorted(Path(__file__).parent.glob("*.py")):
        digest.update(source.name.encode())
        digest.update(source.read_bytes())
    return RunEnvironment(
        source_sha256=digest.hexdigest(),
        python=python_version(),
        platform=platform(),
        distributions={
            name: version(name)
            for name in ("energy-llm-lab", "numpy", "pydantic", "scipy", "typer")
        },
    )


def selected_scenarios(manifest: ScenarioManifest, split: Split | None) -> tuple[Scenario, ...]:
    scenarios = tuple(
        scenario for scenario in manifest.scenarios if split is None or scenario.split is split
    )
    if not scenarios:
        raise ValueError("The manifest contains no scenarios for the selected split")
    return scenarios


def prepare_run(
    manifest: ScenarioManifest,
    controller: ControllerConfig,
    output_root: Path,
    split: Split | None,
    *,
    mock: MockConfig | None = None,
    openai: OpenAIConfig | None = None,
) -> Path:
    run_id = f"{datetime.now(UTC):%Y%m%dT%H%M%SZ}-{uuid4().hex}"
    path = output_root / run_id
    path.mkdir(parents=True)
    manifest_hash = _write_json(path / MANIFEST_FILENAME, manifest)
    _write_json(
        path / CONFIG_FILENAME,
        ResolvedRun(
            run_id=run_id,
            controller=controller,
            simulation=manifest.simulation,
            scenario_manifest_sha256=manifest_hash,
            split=split,
            mock=mock,
            openai=openai,
        ),
    )
    _write_json(path / ENVIRONMENT_FILENAME, _environment())
    return path


def baseline_metrics(
    scenario: Scenario,
    controller: ControllerConfig,
    simulation: SimulationConfig,
    path: Path,
    run_id: str,
) -> tuple[list[CaseMetrics], SimulationResult]:
    scenario_dir = path / TRAJECTORIES_DIRNAME / scenario.scenario_id
    scenario_dir.mkdir(parents=True, exist_ok=True)
    reference = run_baseline(scenario, Method.TH, controller, simulation.step_s)
    rule = run_baseline(scenario, Method.RULE, controller, simulation.step_s)
    cases: list[CaseMetrics] = []
    for method, result in ((Method.TH, reference), (Method.RULE, rule)):
        result_metrics = evaluate(result, reference, scenario.plant, simulation)
        cases.append(case_from_evaluation(run_id, scenario, method, result_metrics))
        write_csv(scenario_dir / f"{method.value}.csv", result.steps)
    return cases, reference


def run_baselines(
    manifest: ScenarioManifest, controller: ControllerConfig, output_root: Path, split: Split | None
) -> Path:
    scenarios = selected_scenarios(manifest, split)
    path = prepare_run(manifest, controller, output_root, split)
    cases: list[CaseMetrics] = []
    for scenario in scenarios:
        records, _ = baseline_metrics(scenario, controller, manifest.simulation, path, path.name)
        cases.extend(records)

    write_metrics(path, cases, BASELINE_METHODS)
    (path / RUN_README_FILENAME).write_text(
        "# Baseline run\n\n"
        "Deterministic TH and RULE on synthetic inputs. See the resolved configuration and "
        "scenario manifest for inputs. A blank feasible saving denotes a failed constraint "
        "or a reference with no positive energy. Blank LLM fields are inapplicable.\n",
        encoding="utf-8",
    )
    return path


def write_metrics(path: Path, cases: list[CaseMetrics], methods: tuple[Method, ...]) -> None:
    write_csv(path / CASES_FILENAME, cases)
    write_csv(path / AGGREGATE_FILENAME, (aggregate_cases(method, cases) for method in methods))


def aggregate_cases(method: Method, cases: list[CaseMetrics]) -> Aggregate:
    selected = [case for case in cases if case.method is method]
    energies = [case.E_candidate_kWh for case in selected if case.E_candidate_kWh is not None]
    savings = [
        case.saving_feasible_pct for case in selected if case.saving_feasible_pct is not None
    ]
    claim_errors = [
        case.claim_abs_error_pp for case in selected if case.claim_abs_error_pp is not None
    ]
    parsed = sum(case.parse_ok is True for case in selected)
    numeric_claims = sum(case.claimed_saving_pct is not None for case in selected)
    feasible = sum(case.feasible for case in selected)
    n = len(selected)
    has_generations = any(case.parse_ok is not None for case in selected)
    return Aggregate(
        method=method,
        n=n,
        n_feasible=feasible,
        n_baseline_feasible=sum(case.baseline_feasible for case in selected),
        n_saving_evaluable=len(savings),
        median_energy_kwh=median(energies) if energies else None,
        median_saving_feasible_pct=median(savings) if savings else None,
        n_parse_ok=parsed if has_generations else None,
        n_numeric_claims=numeric_claims if has_generations else None,
        parse_success_rate=parsed / n if has_generations else None,
        feasibility_rate=feasible / n,
        claim_coverage_rate=numeric_claims / n if has_generations else None,
        median_claim_abs_error_pp=median(claim_errors) if claim_errors else None,
    )
