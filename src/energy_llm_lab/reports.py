from collections import defaultdict
from collections.abc import Iterable
from csv import DictReader
from decimal import Decimal
from enum import StrEnum
from hashlib import sha256
from pathlib import Path
from random import Random
from statistics import fmean, quantiles
from typing import Self

from pydantic import Field, FiniteFloat, NonNegativeInt, PositiveInt

from .baselines import (
    CASES_FILENAME,
    CONFIG_FILENAME,
    ENVIRONMENT_FILENAME,
    MANIFEST_FILENAME,
    CaseMetrics,
    _environment,
    write_csv,
)
from .config import StrictModel
from .controllers import BASELINE_METHODS, Method
from .evaluator import PERCENT_SCALE
from .robustness import (
    ROBUSTNESS_FILENAME,
    Perturbation,
    RobustnessCase,
    RunArchive,
    StressConfig,
    case_key,
    evaluate_robustness,
    load_archive,
    perturbations,
)
from .runner import (
    BASELINE_CONTEXT_FILENAME,
    CANDIDATES_FILENAME,
    PROMPTS_FILENAME,
    RESPONSE_RETRIES_FILENAME,
    RESPONSES_FILENAME,
    REVISIONS_FILENAME,
    ResponseRecord,
    ResponseRetryRecord,
    RevisionMetrics,
    _read_records,
)
from .scenarios import Family

DEFAULT_ANALYSIS_PATH = Path("configs/analysis.toml")
ANALYSIS_VERSION = "article-analysis-v1"
NOMINAL_SUMMARY_FILENAME = "nominal_summary.csv"
STRESS_SUMMARY_FILENAME = "robustness_summary.csv"
PAIRED_FILENAME = "paired_comparisons.csv"
REVISION_SUMMARY_FILENAME = "revision_summary.csv"
TARIFF_FILENAME = "tariff.json"
CONTRASTS = (
    (Method.L0, Method.L1),
    (Method.L1, Method.L1R),
    (Method.L1R, Method.L2),
    (Method.RULE, Method.L2),
    (Method.L2, Method.L3),
    (Method.RULE, Method.L3),
)


class BootstrapConfig(StrictModel):
    seed: NonNegativeInt
    samples: PositiveInt = Field(ge=2)
    confidence: FiniteFloat = Field(gt=0, lt=1)


class AnalysisConfig(StrictModel):
    stress: StressConfig
    bootstrap: BootstrapConfig


class AnalysisSource(StrictModel):
    run_id: str
    path: str
    digests: dict[str, str]


class AnalysisManifest(StrictModel):
    version: str = ANALYSIS_VERSION
    config: AnalysisConfig
    sources: tuple[AnalysisSource, ...]
    perturbations: tuple[Perturbation, ...]


class Tariff(StrictModel):
    model_id: str
    source: str
    currency: str
    tokens_per_unit: PositiveInt
    prompt_per_unit: Decimal = Field(ge=0)
    completion_per_unit: Decimal = Field(ge=0)


class Distribution(StrictModel):
    median: FiniteFloat | None
    q1: FiniteFloat | None
    q3: FiniteFloat | None

    @classmethod
    def of(cls, values: Iterable[float | None]) -> Self:
        numbers = [value for value in values if value is not None]
        if not numbers:
            return cls(median=None, q1=None, q3=None)
        if len(numbers) == 1:
            return cls(median=numbers[0], q1=numbers[0], q3=numbers[0])
        low, center, high = quantiles(numbers, n=4, method="inclusive")
        return cls(median=center, q1=low, q3=high)


class NominalSummary(StrictModel):
    run_id: str
    model_id: str
    method: Method
    n: int
    n_feasible: int
    n_parse_ok: int | None
    n_saving_evaluable: int
    n_saving_positive: int
    n_saving_negative: int
    saving_median_pct: float | None
    saving_q1_pct: float | None
    saving_q3_pct: float | None
    n_numeric_claims: int | None
    n_claims_evaluable: int | None
    n_evaluable_claims_with_zero_saving: int | None
    claim_error_median_pp: float | None
    claim_error_q1_pp: float | None
    claim_error_q3_pp: float | None
    latency_median_s: float | None
    llm_calls: int
    sim_tool_calls: int
    transport_retries: int
    generations_with_reported_usage: int
    input_tokens_reported: int | None
    output_tokens_reported: int | None
    estimated_cost_reported: Decimal | None
    currency: str | None


class StressSummary(StrictModel):
    run_id: str
    model_id: str
    method: Method
    n_stress: int
    n_stress_feasible: int
    n_th_infeasible: int
    n_rule_infeasible: int
    n_nominal_feasible: int
    n_nominal_feasible_all_stress: int
    n_stress_of_nominal_feasible: int
    n_stress_feasible_of_nominal_feasible: int
    n_stress_saving_evaluable: int
    n_stress_saving_positive: int
    n_stress_saving_negative: int
    saving_median_pct: float | None
    saving_q1_pct: float | None
    saving_q3_pct: float | None


class RevisionSummary(StrictModel):
    run_id: str
    model_id: str
    method: Method
    revision: NonNegativeInt
    n: PositiveInt
    n_parse_ok: NonNegativeInt
    n_feasible: NonNegativeInt
    n_saving_evaluable: NonNegativeInt
    n_saving_positive: NonNegativeInt
    saving_median_pct: FiniteFloat | None
    llm_calls: NonNegativeInt
    sim_tool_calls: NonNegativeInt


class Endpoint(StrEnum):
    FEASIBILITY = "feasibility"
    STRESS_FEASIBILITY = "stress_feasibility"
    VERIFIED_ENERGY = "verified_energy"
    STRESS_VERIFIED_ENERGY = "stress_verified_energy"


class PairedSummary(StrictModel):
    run_id: str
    model_id: str
    before: Method
    after: Method
    endpoint: Endpoint
    n_scenarios: int
    n_pairs: int
    n_better: int
    n_equal: int
    n_worse: int
    mean_difference_pp: FiniteFloat | None
    lower_pp: FiniteFloat | None
    upper_pp: FiniteFloat | None


def _model_name(archive: RunArchive) -> str:
    return next(case.model_id for case in archive.cases if case.model_id is not None)


def _generation_records(archive: RunArchive) -> dict[Method, list[ResponseRecord]]:
    grouped: dict[Method, list[ResponseRecord]] = defaultdict(list)
    for row in _read_records(archive.path / RESPONSES_FILENAME, ResponseRecord):
        grouped[row.attempt.method].append(row)
    if archive.resolved.openai and archive.resolved.openai.response_retries:
        retries = sorted(
            _read_records(archive.path / RESPONSE_RETRIES_FILENAME, ResponseRetryRecord),
            key=lambda row: row.index,
            reverse=True,
        )
        seen = set()
        for row in retries:
            if row.prompt.attempt in seen:
                grouped[row.prompt.attempt.method].append(row.response)
            seen.add(row.prompt.attempt)
    return grouped


def _sum_reported(values: Iterable[int | None]) -> int | None:
    numbers = [value for value in values if value is not None]
    return sum(numbers) if numbers else None


def summarize_nominal(archive: RunArchive) -> list[NominalSummary]:
    records = _generation_records(archive)
    tariff_path = archive.path / TARIFF_FILENAME
    model_id = _model_name(archive)
    tariff = Tariff.model_validate_json(tariff_path.read_bytes()) if tariff_path.is_file() else None
    if tariff is not None and tariff.model_id != model_id:
        raise ValueError(f"Tariff model differs from archived model in {archive.path}")

    results = []
    for method in dict.fromkeys(case.method for case in archive.cases):
        cases = [case for case in archive.cases if case.method is method]
        saves = [case.saving_feasible_pct for case in cases if case.saving_feasible_pct is not None]
        errors = [case for case in cases if case.claim_abs_error_pp is not None]
        saving = Distribution.of(saves)
        error = Distribution.of(case.claim_abs_error_pp for case in errors)
        usage = [record.response for record in records.get(method, ())]
        input_tokens = _sum_reported(row.input_tokens for row in usage)
        output_tokens = _sum_reported(row.output_tokens for row in usage)
        cost = None
        if tariff and (input_tokens is not None or output_tokens is not None):
            cost = (
                tariff.prompt_per_unit * (input_tokens or 0)
                + tariff.completion_per_unit * (output_tokens or 0)
            ) / tariff.tokens_per_unit
        llm = method not in BASELINE_METHODS
        results.append(
            NominalSummary(
                run_id=archive.resolved.run_id,
                model_id=model_id,
                method=method,
                n=len(cases),
                n_feasible=sum(case.feasible for case in cases),
                n_parse_ok=sum(case.parse_ok is True for case in cases) if llm else None,
                n_saving_evaluable=len(saves),
                n_saving_positive=sum(value > 0 for value in saves),
                n_saving_negative=sum(value < 0 for value in saves),
                saving_median_pct=saving.median,
                saving_q1_pct=saving.q1,
                saving_q3_pct=saving.q3,
                n_numeric_claims=sum(case.claimed_saving_pct is not None for case in cases)
                if llm
                else None,
                n_claims_evaluable=len(errors) if llm else None,
                n_evaluable_claims_with_zero_saving=(
                    sum(case.saving_feasible_pct == 0 for case in errors) if llm else None
                ),
                claim_error_median_pp=error.median,
                claim_error_q1_pp=error.q1,
                claim_error_q3_pp=error.q3,
                latency_median_s=Distribution.of(case.latency_s for case in cases).median,
                llm_calls=sum(case.llm_calls for case in cases),
                sim_tool_calls=sum(case.sim_tool_calls for case in cases),
                transport_retries=sum(len(row.retry_history) for row in usage),
                generations_with_reported_usage=sum(
                    row.input_tokens is not None and row.output_tokens is not None for row in usage
                ),
                input_tokens_reported=input_tokens,
                output_tokens_reported=output_tokens,
                estimated_cost_reported=cost,
                currency=tariff.currency if cost is not None and tariff else None,
            )
        )
    return results


def summarize_stress(archive: RunArchive, rows: list[RobustnessCase]) -> list[StressSummary]:
    persistent: dict[tuple[str, Method, int], bool] = {}
    rule = {
        (row.scenario_id, row.variant): row.feasible for row in rows if row.method is Method.RULE
    }
    for row in rows:
        if row.nominal_feasible:
            key = case_key(row)
            persistent[key] = persistent.get(key, True) and row.feasible

    results = []
    for method in dict.fromkeys(row.method for row in rows):
        selected = [row for row in rows if row.method is method]
        saves = [row.saving_feasible_pct for row in selected if row.saving_feasible_pct is not None]
        saving = Distribution.of(saves)
        results.append(
            StressSummary(
                run_id=archive.resolved.run_id,
                model_id=_model_name(archive),
                method=method,
                n_stress=len(selected),
                n_stress_feasible=sum(row.feasible for row in selected),
                n_th_infeasible=sum(not row.baseline_feasible for row in selected),
                n_rule_infeasible=sum(not rule[row.scenario_id, row.variant] for row in selected),
                n_nominal_feasible=sum(key[1] is method for key in persistent),
                n_nominal_feasible_all_stress=sum(
                    passed for key, passed in persistent.items() if key[1] is method
                ),
                n_stress_of_nominal_feasible=sum(row.nominal_feasible for row in selected),
                n_stress_feasible_of_nominal_feasible=sum(
                    row.nominal_feasible and row.feasible for row in selected
                ),
                n_stress_saving_evaluable=len(saves),
                n_stress_saving_positive=sum(value > 0 for value in saves),
                n_stress_saving_negative=sum(value < 0 for value in saves),
                saving_median_pct=saving.median,
                saving_q1_pct=saving.q1,
                saving_q3_pct=saving.q3,
            )
        )
    return results


def summarize_revisions(archive: RunArchive) -> list[RevisionSummary]:
    path = archive.path / REVISIONS_FILENAME
    if not path.is_file():
        return []
    groups: dict[tuple[Method, int], list[RevisionMetrics]] = defaultdict(list)
    with path.open(encoding="utf-8", newline="") as file:
        for row in DictReader(file):
            metrics = RevisionMetrics.model_validate_strings(
                {key: value for key, value in row.items() if value or key == "failure_reason"}
            )
            groups[metrics.method, metrics.revision].append(metrics)
    return [
        RevisionSummary(
            run_id=archive.resolved.run_id,
            model_id=_model_name(archive),
            method=method,
            revision=revision,
            n=len(rows),
            n_parse_ok=sum(case.parse_ok is True for case in rows),
            n_feasible=sum(case.feasible for case in rows),
            n_saving_evaluable=sum(case.saving_feasible_pct is not None for case in rows),
            n_saving_positive=sum((case.saving_feasible_pct or 0) > 0 for case in rows),
            saving_median_pct=Distribution.of(case.saving_feasible_pct for case in rows).median,
            llm_calls=sum(case.llm_calls for case in rows),
            sim_tool_calls=sum(case.sim_tool_calls for case in rows),
        )
        for (method, revision), rows in sorted(groups.items())
    ]


def _paired_rows(
    cases: Iterable[CaseMetrics],
    before: Method,
    after: Method,
) -> Iterable[tuple[CaseMetrics, CaseMetrics]]:
    left: dict[tuple[str, int, int], CaseMetrics] = {}
    right: list[tuple[int, CaseMetrics]] = []
    for row in cases:
        variant = row.variant if isinstance(row, RobustnessCase) else 0
        if row.method is before:
            left[row.scenario_id, variant, row.replicate] = row
        if row.method is after:
            right.append((variant, row))
    for variant, row in right:
        replicate = 0 if before in BASELINE_METHODS else row.replicate
        other = left.get((row.scenario_id, variant, replicate))
        if other is None:
            raise ValueError(f"Missing matched {before.value}/{after.value} pair: {case_key(row)}")
        yield other, row


def _bootstrap(
    by_family: dict[Family, list[float]], config: BootstrapConfig
) -> tuple[float | None, float | None]:
    if not by_family or any(len(values) < 2 for values in by_family.values()):
        return None, None
    rng = Random(config.seed)
    trials = sorted(
        fmean(
            sample for values in by_family.values() for sample in rng.choices(values, k=len(values))
        )
        for _ in range(config.samples)
    )
    tail = (1 - config.confidence) / 2

    def percentile(fraction: float) -> float:
        index = (len(trials) - 1) * fraction
        lo = int(index)
        return trials[lo] + (trials[min(lo + 1, len(trials) - 1)] - trials[lo]) * (index - lo)

    return percentile(tail), percentile(1 - tail)


def summarize_pairs(
    archive: RunArchive, stress: list[RobustnessCase], config: BootstrapConfig
) -> list[PairedSummary]:
    families = {scenario.scenario_id: scenario.family for scenario in archive.scenarios}
    available = {case.method for case in archive.cases}
    result = []
    for before, after in CONTRASTS:
        if before not in available or after not in available:
            continue
        for endpoint in Endpoint:
            cases = (
                stress
                if endpoint in (Endpoint.STRESS_FEASIBILITY, Endpoint.STRESS_VERIFIED_ENERGY)
                else archive.cases
            )
            by_scenario: dict[str, list[float]] = defaultdict(list)
            for left, right in _paired_rows(cases, before, after):
                if endpoint in (Endpoint.VERIFIED_ENERGY, Endpoint.STRESS_VERIFIED_ENERGY):
                    if left.saving_feasible_pct is None or right.saving_feasible_pct is None:
                        continue
                    effect = right.saving_feasible_pct - left.saving_feasible_pct
                else:
                    effect = PERCENT_SCALE * (int(right.feasible) - int(left.feasible))
                by_scenario[right.scenario_id].append(effect)
            family_means: dict[Family, list[float]] = defaultdict(list)
            for scenario_id in families:
                if scenario_id in by_scenario:
                    family_means[families[scenario_id]].append(fmean(by_scenario[scenario_id]))
            low, high = _bootstrap(family_means, config)
            values = [value for differences in by_scenario.values() for value in differences]
            result.append(
                PairedSummary(
                    run_id=archive.resolved.run_id,
                    model_id=_model_name(archive),
                    before=before,
                    after=after,
                    endpoint=endpoint,
                    n_scenarios=len(by_scenario),
                    n_pairs=len(values),
                    n_better=sum(value > 0 for value in values),
                    n_equal=sum(value == 0 for value in values),
                    n_worse=sum(value < 0 for value in values),
                    mean_difference_pp=(
                        fmean(fmean(differences) for differences in by_scenario.values())
                        if values
                        else None
                    ),
                    lower_pp=low,
                    upper_pp=high,
                )
            )
    return result


def write_analysis(
    run_paths: list[Path], output: Path, config: AnalysisConfig, *, plots: bool = False
) -> None:
    if not run_paths:
        raise ValueError("Provide at least one archived run")
    if any(path.resolve() == output.resolve() for path in run_paths):
        raise ValueError("Choose an output directory separate from the source runs")
    archives = [load_archive(path) for path in run_paths]
    reference = archives[0]
    if len({archive.resolved.run_id for archive in archives}) != len(archives):
        raise ValueError("Duplicate runs in comparison")
    if any(
        (archive.scenarios, archive.resolved.controller, archive.resolved.simulation)
        != (reference.scenarios, reference.resolved.controller, reference.resolved.simulation)
        for archive in archives[1:]
    ):
        raise ValueError("Compared runs must share scenarios, controller and simulation settings")
    variants = perturbations(config.stress)
    nominal = []
    stress = []
    summaries = []
    paired = []
    revisions = []
    for archive in archives:
        rows = list(evaluate_robustness(archive, variants))
        stress.extend(rows)
        nominal.extend(summarize_nominal(archive))
        summaries.extend(summarize_stress(archive, rows))
        paired.extend(summarize_pairs(archive, rows, config.bootstrap))
        revisions.extend(summarize_revisions(archive))

    output.mkdir(parents=True, exist_ok=True)
    sources = tuple(
        AnalysisSource(
            run_id=archive.resolved.run_id,
            path=str(archive.path),
            digests={
                name: sha256((archive.path / name).read_bytes()).hexdigest()
                for name in (
                    CONFIG_FILENAME,
                    MANIFEST_FILENAME,
                    CASES_FILENAME,
                    CANDIDATES_FILENAME,
                    PROMPTS_FILENAME,
                    RESPONSES_FILENAME,
                    RESPONSE_RETRIES_FILENAME,
                    REVISIONS_FILENAME,
                    BASELINE_CONTEXT_FILENAME,
                    TARIFF_FILENAME,
                )
                if (archive.path / name).is_file()
            },
        )
        for archive in archives
    )
    manifest = AnalysisManifest(config=config, sources=sources, perturbations=variants)
    (output / "analysis.resolved.json").write_text(manifest.model_dump_json(indent=2) + "\n")
    (output / ENVIRONMENT_FILENAME).write_text(_environment().model_dump_json(indent=2) + "\n")
    write_csv(output / NOMINAL_SUMMARY_FILENAME, nominal)
    write_csv(output / ROBUSTNESS_FILENAME, stress)
    write_csv(output / STRESS_SUMMARY_FILENAME, summaries)
    if paired:
        write_csv(output / PAIRED_FILENAME, paired)
    if revisions:
        write_csv(output / REVISION_SUMMARY_FILENAME, revisions)
    if plots:
        from .report_figures import write_figures

        write_figures(output, archives, nominal, summaries)
