from csv import DictReader
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.figure import Figure

from .baselines import TRAJECTORIES_DIRNAME, CaseMetrics
from .controllers import BASELINE_METHODS, Method
from .physics import ThermalStep
from .reports import NominalSummary, StressSummary
from .robustness import RunArchive

PLOT_DPI = 180
SECONDS_PER_HOUR = 3600
NOMINAL_COLOR = "#356079"
STRESS_COLOR = "#bd663a"
PERSISTENT_COLOR = "#62988a"


def _save(figure: Figure, path: Path) -> None:
    figure.savefig(path.with_suffix(".png"), dpi=PLOT_DPI)
    with matplotlib.rc_context({"svg.hashsalt": path.name}):
        figure.savefig(path.with_suffix(".svg"), metadata={"Date": None})
    plt.close(figure)


def _plot_feasibility(
    output: Path, nominal: list[NominalSummary], stress: list[StressSummary]
) -> None:
    by_run = {(row.run_id, row.method): row for row in stress}
    ids = list(dict.fromkeys(row.run_id for row in nominal))
    figure, axes = plt.subplots(
        len(ids), 1, figsize=(8, 2.75 * len(ids)), sharex=False, squeeze=False, layout="constrained"
    )
    for run_id, (axis,) in zip(ids, axes, strict=True):
        rows = [row for row in nominal if row.run_id == run_id]
        positions = range(len(rows))
        variants = [by_run[row.run_id, row.method] for row in rows]
        for offset, ratios, color, label in (
            (-0.25, [row.n_feasible / row.n for row in rows], NOMINAL_COLOR, "Номинальные условия"),
            (
                0,
                [row.n_stress_feasible / row.n_stress for row in variants],
                STRESS_COLOR,
                "По всем проверкам с отклонениями",
            ),
            (
                0.25,
                [
                    item.n_nominal_feasible_all_stress / row.n
                    for row, item in zip(rows, variants, strict=True)
                ],
                PERSISTENT_COLOR,
                "В номинальных и во всех изменённых условиях",
            ),
        ):
            axis.bar(
                [position + offset for position in positions],
                [100 * ratio for ratio in ratios],
                width=0.23,
                color=color,
                label=label,
            )
        axis.set(
            title=rows[0].model_id,
            ylim=(0, 108),
            ylabel="Осуществимость, %",
            xticks=list(positions),
            xticklabels=[row.method.value for row in rows],
            yticks=[0, 25, 50, 75, 100],
        )
        axis.grid(axis="y", color="#e5eaec", linewidth=0.7)
        axis.set_axisbelow(True)
    axes[0, 0].legend(loc="lower left", bbox_to_anchor=(0, 1.12), fontsize=8, frameon=False)
    _save(figure, output / "feasibility")


def _load_trajectory(archive: RunArchive, row: CaseMetrics) -> list[ThermalStep]:
    name = (
        row.method.value if row.method in BASELINE_METHODS else f"{row.method}-{row.replicate:02d}"
    )
    path = archive.path / TRAJECTORIES_DIRNAME / row.scenario_id / f"{name}.csv"
    with path.open(encoding="utf-8", newline="") as file:
        return [ThermalStep.model_validate_strings(step) for step in DictReader(file)]


def _plot_trajectory(output: Path, archives: list[RunArchive]) -> None:
    saving_cases = [
        (archive, case)
        for archive in archives
        for case in archive.cases
        if case.method not in BASELINE_METHODS and (case.saving_feasible_pct or 0) > 0
    ]
    if not saving_cases:
        return
    archive, accepted = max(saving_cases, key=lambda pair: pair[1].saving_feasible_pct or 0)
    scenario = next(item for item in archive.scenarios if item.scenario_id == accepted.scenario_id)
    peers = [row for row in archive.cases if row.scenario_id == scenario.scenario_id]
    reference = next(row for row in peers if row.method is Method.TH)
    failed = max(
        (row for row in peers if not row.feasible and row.parse_ok),
        key=lambda row: (row.service_violation_minutes or 0, abs(row.terminal_delta_C or 0)),
        default=None,
    )
    figure, (temperature, energy) = plt.subplots(
        2, 1, figsize=(8, 5.8), sharex=True, layout="constrained"
    )
    curves = [
        (reference, NOMINAL_COLOR, "Опорный термостат TH"),
        (accepted, PERSISTENT_COLOR, f"{accepted.method}, повтор {accepted.replicate}, допустим"),
    ]
    if failed is not None:
        curves.append(
            (failed, STRESS_COLOR, f"{failed.method}, повтор {failed.replicate}, нарушение")
        )
    for row, color, label in curves:
        steps = _load_trajectory(archive, row)
        times = [steps[0].start_s / SECONDS_PER_HOUR]
        times.extend(step.end_s / SECONDS_PER_HOUR for step in steps)
        temperatures = [steps[0].start_temperature_c, *(step.end_temperature_c for step in steps)]
        temperature.plot(times, temperatures, linewidth=1, color=color, label=label)
        energy.plot(times, [0, *(step.cumulative_energy_kwh for step in steps)], color=color)
    for segment in scenario.conditions.segments:
        if segment.value.flow_kg_s > 0:
            start, end = segment.start_s / SECONDS_PER_HOUR, segment.end_s / SECONDS_PER_HOUR
            temperature.axvspan(start, end, color="#dce9ee", alpha=0.65, zorder=0)
            threshold = scenario.plant.service_min_c
            temperature.hlines(threshold, start, end, linestyles="dashed", color="#566872")
    temperature.set(ylabel="Температура воды, °C")
    temperature.legend(loc="best", fontsize=8, frameon=False)
    energy.set(ylabel="Расход энергии, кВт·ч", xlabel="Время от начала расчёта, ч")
    for axis in (temperature, energy):
        axis.grid(axis="y", color="#e5eaec", linewidth=0.7)
        axis.set_axisbelow(True)
    figure.suptitle(f"{accepted.model_id} · {scenario.scenario_id}", fontsize=10)
    _save(figure, output / "trajectories")


def write_figures(
    output: Path,
    archives: list[RunArchive],
    nominal: list[NominalSummary],
    stress: list[StressSummary],
) -> None:
    _plot_feasibility(output, nominal, stress)
    _plot_trajectory(output, archives)
