import csv
import re
import tarfile
from collections import defaultdict
from decimal import Decimal
from operator import itemgetter
from pathlib import Path
from statistics import median

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, ScalarFormatter

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "report"
DATA = REPORT / "data"
FIGURES = REPORT / "figures"
RESULTS = ROOT / "current_results"
CPU_LOG = RESULTS / "starling/starling-timings.tar.gz"
GPU_LOG = RESULTS / "polus/cuda-sweep-1672367.out"
LENGTHS = ("1", "3.141592653589793")
GRIDS = (128, 256, 512, 768, 1024)
NAMES = {"seq": "Последовательная", "openmp": "OpenMP", "mpi": "MPI",
         "mpi-openmp": "MPI + OpenMP", "cuda": "MPI + CUDA"}
KEY_FIELDS = ("cluster", "mode", "N", "L", "check_error", "ranks", "threads", "repeat")
TIME_FIELDS = {
    "Compute time": "compute_s",
    "Initialization time": "init_s",
    "Finalization time": "final_s",
    "Total time": "program_s",
}
BASE_PHASES = {
    "Component precompute": "components_ms",
    "Initial layer computation": "initial_layer_ms",
}
LAYER_PHASES = {
    "Interior computation": "interior_ms",
    "Boundary computation": "boundary_ms",
}
OMP_PHASES = {**BASE_PHASES, "Layer computation": "layers_ms"}
MPI_PHASES = {
    **BASE_PHASES,
    **LAYER_PHASES,
    "Boundary exchange": "exchange_ms",
    "Boundary exchange posting": "posting_ms",
    "Boundary exchange wait": "wait_ms",
    "Final MPI reduction": "mpi_reduce_ms",
}
GPU_PHASES = {
    **BASE_PHASES,
    **LAYER_PHASES,
    "Component preparation and upload": "component_setup_ms",
    "Components host to device": "components_h2d_ms",
    "Boundary exchange (rank average)": "exchange_ms",
    "Boundary exchange stall (rank average)": "stall_ms",
    "Boundary device to host (rank average)": "boundary_d2h_ms",
    "Boundary host to device (rank average)": "boundary_h2d_ms",
    "Boundary MPI exchange (rank average)": "mpi_exchange_ms",
    "Boundary MPI wait (rank average)": "wait_ms",
    "Error computation": "error_compute_ms",
    "Error reduction": "error_reduce_ms",
    "Error GPU reduction": "gpu_reduce_ms",
    "Error device to host": "error_d2h_ms",
    "Error MPI reduction": "mpi_reduce_ms",
}
NUMBER = r"[\d.eE+-]+"


def result(text, phases):
    times = dict(re.findall(rf"^([^:\n]+): ({NUMBER})s$", text, re.M))
    if "Compute time" not in times:
        times["Compute time"] = times["Total time"]
        times["Total time"] = times["Total program time"]
    values = {field: float(times[label]) for label, field in TIME_FIELDS.items()}
    values["max_error"] = float(re.search(rf"^Max error: ({NUMBER})$", text, re.M)[1])
    stages = dict(re.findall(rf"^\* (.+): ({NUMBER}) ms$", text, re.M))
    values.update({field: float(stages[label]) for label, field in phases.items()})
    return values


def load():
    runs = {}
    cpu_pattern = re.compile(
        r"(seq|openmp|mpi|mpi-openmp)_N(\d+)_L([^_]+)_E(\d+)_P(\d+)_T(\d+)_R(\d+)\.out"
    )
    with tarfile.open(CPU_LOG) as archive:
        for member in archive:
            if Path(member.name).parent != Path("starling"):
                continue
            match = cpu_pattern.fullmatch(Path(member.name).name)
            if match:
                mode, n, length, error, ranks, threads, repeat = match.groups()
                key = ("Starling", mode, int(n), length, int(error), int(ranks), int(threads), int(repeat))
                assert key not in runs
                phases = MPI_PHASES if mode.startswith("mpi") else OMP_PHASES
                runs[key] = result(archive.extractfile(member).read().decode(), phases)
    large_openmp = {key for key in runs if key[1] == "openmp" and key[2] in GRIDS[3:]}
    if large_openmp:
        expected = {("Starling", "openmp", n, length, check, 1, 32, repeat)
                    for n in GRIDS[3:] for length in LENGTHS
                    for check in (0, 1) for repeat in range(1, 9)}
        assert large_openmp == expected
    assert len(runs) - len(large_openmp) == 2272, len(runs)

    gpu_pattern = (
        r"^START main-cuda N=(\d+) L=(\S+) ranks=(\d+) check_error=(\d+) repeat=(\d+)\n"
        r"(.*?)^DONE main-cuda N=\1 L=\2 ranks=\3 check_error=\4 repeat=\5$"
    )
    for match in re.finditer(gpu_pattern, GPU_LOG.read_text(), re.M | re.S):
        n, length, ranks, error, repeat, body = match.groups()
        key = ("Polus", "cuda", int(n), length, int(error), int(ranks), 1, int(repeat))
        assert key not in runs
        values = result(body, GPU_PHASES)
        values["error_ms"] = values["error_compute_ms"] + values["error_reduce_ms"]
        runs[key] = values
    assert len(runs) - len(large_openmp) == 2380
    return runs


RUNS = load()
GROUPS = defaultdict(list)
for (_, mode, n, length, error, ranks, threads, _), row in RUNS.items():
    GROUPS[mode, n, length, error, ranks, threads].append(row)
assert len(GROUPS) in (320, 328)
assert all(len(rows) == (3 if key[0] == "cuda" else 8) for key, rows in GROUPS.items())
assert all(min(row["compute_s"] for row in rows) > 0 for rows in GROUPS.values())


def value(mode, n, length, error, ranks, threads=1, field="compute_s"):
    rows = GROUPS.get((mode, n, length, error, ranks, threads))
    return median(row[field] for row in rows) if rows else None


def best_cpu(n, length, error, field="program_s"):
    return min((median(row[field] for row in rows), mode, ranks, threads)
               for (mode, size, L, check, ranks, threads), rows in GROUPS.items()
               if (size, L, check) == (n, length, error) and mode not in ("seq", "cuda"))


def write_csv():
    cpu_fields = tuple(dict.fromkeys((*OMP_PHASES.values(), *MPI_PHASES.values())))
    gpu_fields = tuple(GPU_PHASES.values())
    exports = [
        (DATA / "runs.csv", None, tuple(dict.fromkeys((*cpu_fields, *gpu_fields)))),
        (RESULTS / "cpu_starling_results.csv", "Starling", cpu_fields),
        (RESULTS / "cuda_polus_results.csv", "Polus", gpu_fields),
    ]
    for path, cluster, phase_fields in exports:
        fields = (*TIME_FIELDS.values(), "max_error", *phase_fields)
        with path.open("w", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow([*KEY_FIELDS, *fields])
            for key, row in sorted(RUNS.items()):
                if cluster is None or key[0] == cluster:
                    writer.writerow([*key, *(row.get(field, "") for field in fields)])


COLORS = {"openmp": "#007F86", "mpi": "#275598", "mpi-openmp": "#9B4F1F",
          "seq": "#62556E", "cuda": "#007F86"}
MARKERS = {"openmp": "o", "mpi": "s", "mpi-openmp": "^"}
ERROR_LINE_STYLES = ((0, "--"), (1, "-"))
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 11,
                     "axes.titleweight": "bold", "axes.titlepad": 9,
                     "text.color": "#222222", "axes.labelcolor": "#222222",
                     "axes.edgecolor": "#91a4b0", "xtick.color": "#333333",
                     "ytick.color": "#333333", "xtick.major.size": 2, "ytick.major.size": 2,
                     "legend.facecolor": "white", "legend.edgecolor": "none",
                     "lines.linewidth": 1.8,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42, "legend.frameon": False})

def error_mode(error):
    return "с вычислением ошибки" if error else "без вычисления ошибки"

def save(fig, name):
    fig.savefig(FIGURES / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)

def grid(ax):
    ax.grid(axis="y", alpha=.22)
    ax.set_axisbelow(True)

def label_series(ax, series_values, metric):
    for error, series in enumerate(series_values):
        other = series_values[1 - error]
        for workers, time in series.items():
            paired = other.get(workers, time)
            above = time > paired or (time == paired and error == 1)
            digits = 2 if metric == "time" and time < .1 else 3
            label = format(Decimal(f"{time:.{digits}g}"), "f").replace(".", ",")
            horizontal = {48: -2, 64: 2}.get(workers, 0)
            ax.annotate(label, (workers, time), xytext=(horizontal, 3 if above else -3),
                        textcoords="offset points", ha="center",
                        va="bottom" if above else "top", fontsize=6.7, color="#263238",
                        bbox={"facecolor": "white", "edgecolor": "none", "pad": .1})


def scaling_plot(length, name, mode, metric):
    sizes = GRIDS[:3]
    config = {
        "openmp": ("Потоки OpenMP", [2, 4, 8, 16, 32, 48, 96]),
        "mpi": ("MPI-процессы", [2, 4, 8, 16, 32, 48, 64, 96]),
        "mpi-openmp": ("MPI-процессы (по 4 потока на процесс)", [1, 2, 4, 8, 16, 24]),
    }
    xlabel, ticks = config[mode]
    fig, axes = plt.subplots(len(sizes), 2, figsize=(9.2, 1.65 * len(sizes) + 1.05),
                             sharey="row", layout="constrained")
    fields = ("program_s", "compute_s")
    for n, row in zip(sizes, axes):
        for ax, field in zip(row, fields):
            series_values = []
            for error, style in ERROR_LINE_STYLES:
                baseline = value("seq", n, length, error, 1, field=field)
                if metric == "time" and baseline is not None:
                    ax.axhline(baseline, color=COLORS["seq"], linestyle=style,
                               label=NAMES["seq"] if error else None)
                points = []
                for case in GROUPS:
                    if case[:4] != (mode, n, length, error):
                        continue
                    _, _, _, _, ranks, threads = case
                    count = threads if mode == "openmp" else ranks
                    time = value(*case, field=field)
                    if metric != "time":
                        time = baseline / time
                        if metric == "efficiency":
                            time /= ranks * threads
                    points.append((count, time))
                counts, times = zip(*sorted(points))
                series_values.append(dict(zip(counts, times)))
                ax.plot(counts, times, style, color=COLORS[mode], marker=MARKERS.get(mode, "o"),
                        markersize=4, label=NAMES[mode] if error else None)
            label_series(ax, series_values, metric)
            ax.margins(x=.09, y=.25)
            ax.set(yscale="log" if metric == "time" else "linear")
            if field == "program_s":
                ylabel = {"time": "Время, с", "speedup": "Ускорение", "efficiency": "Эффективность"}[metric]
                ax.set_ylabel(f"N = {n}\n{ylabel}")
            ax.set_xscale("log")
            ax.xaxis.set_major_locator(FixedLocator(ticks))
            ax.xaxis.set_major_formatter(ScalarFormatter())
            grid(ax)
    axes[0, 0].set_title("Полное время" if metric == "time" else "По полному времени")
    axes[0, 1].set_title("Время расчёта" if metric == "time" else "По времени расчёта")
    for ax in axes[-1]:
        ax.set_xlabel(xlabel)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    for error, style in ERROR_LINE_STYLES:
        handle, = axes[0, 0].plot([], [], style, color="#444444")
        handles.append(handle)
        labels.append(error_mode(error))
    fig.legend(handles, labels, loc="outside lower center", ncol=3, fontsize=9)
    save(fig, name)


def gpu_metric_plot(name, metric):
    sizes = GRIDS if metric == "time" else GRIDS[:3]
    fig, axes = plt.subplots(len(sizes), 2, figsize=(9.2, 1.45 * len(sizes) + 1),
                             sharey="row" if metric == "time" else False, layout="constrained")
    length = LENGTHS[1]
    fields = ("program_s", "compute_s")
    color = COLORS["cuda"]
    for n, row in zip(sizes, axes):
        limits = []
        for column, (ax, field) in enumerate(zip(row, fields)):
            bar_heights = []
            for error, style in ERROR_LINE_STYLES:
                baseline = value("seq", n, length, error, 1, field=field)
                if metric == "time" and baseline is not None:
                    ax.axhline(baseline, color=COLORS["seq"], linestyle=style,
                               label=f"Последовательная, {error_mode(error)}", zorder=1)
                    limits.append(baseline)

                positions, heights = [], []
                for devices in (1, 2):
                    time = value("cuda", n, length, error, devices, field=field)
                    if time is None:
                        continue
                    height = time if metric == "time" else baseline / time
                    positions.append(devices + (.16 if error else -.16))
                    heights.append(height)
                bar_heights.extend(heights)
                bars = ax.bar(positions, heights, width=.29, color=color if error else "white",
                              edgecolor=color, hatch=None if error else "////", linewidth=.8,
                              label=error_mode(error), zorder=2)
                labels = [format(Decimal(f"{height:.3g}"), "f").replace(".", ",") for height in heights]
                near_baseline = metric == "time" and baseline is not None and max(heights) > .65 * baseline
                ax.bar_label(bars, labels=labels, padding=-9 if near_baseline else 2, fontsize=8,
                             bbox={"facecolor": "white", "edgecolor": "none", "pad": .1})

            ax.set(xlim=(.5, 2.5), xticks=(1, 2), xticklabels=("1 GPU", "2 GPU"))
            if column == 0:
                ylabel = "Время, с" if metric == "time" else "Ускорение"
                ax.set_ylabel(f"N = {n}\n{ylabel}")
            if metric == "time":
                limits.extend(bar_heights)
                ax.set_yscale("log")
            else:
                ax.set_ylim(0, max(bar_heights) * 1.26)
            grid(ax)
        if metric == "time":
            row[0].set_ylim(min(limits) * .55, max(limits) * 1.32)
    axes[0, 0].set_title("Полное время" if metric == "time" else "По полному времени")
    axes[0, 1].set_title("Время расчёта" if metric == "time" else "По времени расчёта")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=2, fontsize=9)
    save(fig, name)


def gpu_relative_speed_plot():
    length = LENGTHS[1]
    sizes = [n for n in GRIDS if all(value("cuda", n, length, error, devices) is not None
                                    for error in (0, 1) for devices in (1, 2))]
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.65), sharey=True, layout="constrained")
    fields = ("program_s", "compute_s")
    titles = ("По полному времени", "По времени расчёта")
    color = COLORS["cuda"]
    extent = 100
    for ax, field, title in zip(axes, fields, titles):
        for error, offset in ((0, -.21), (1, .21)):
            differences = [100 * (value("cuda", n, length, error, 1, field=field) /
                                  value("cuda", n, length, error, 2, field=field) - 1) for n in sizes]
            extent = max(extent, *(abs(difference) for difference in differences))
            bars = ax.bar([i + offset for i in range(len(sizes))], differences, width=.32,
                          color=color if error else "white", edgecolor=color,
                          hatch=None if error else "////", linewidth=.8, label=error_mode(error), zorder=2)
            labels = [f"{difference:+.0f}%".replace("-", "−") for difference in differences]
            ax.bar_label(bars, labels=labels, padding=3, fontsize=9)
        ax.axhline(0, color="#555555", linewidth=1)
        ax.set(title=title, xlabel="N", xticks=range(len(sizes)), xticklabels=sizes)
        grid(ax)
    axes[0].set(ylim=(-extent * 1.16, extent * 1.16), ylabel="Изменение скорости, %")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=2, fontsize=9)
    save(fig, "gpu-relative-speed")


def cpu_plot(length, metric, name, modes):
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.2), layout="constrained")
    workers = [2, 4, 8, 16, 32, 48, 96]
    field = "program_s"
    for n, ax in zip(GRIDS[:3], axes):
        for error, style in ERROR_LINE_STYLES:
            baseline = value("seq", n, length, error, 1, field=field)
            for mode in modes:
                points = sorted((p * t, median(run[field] for run in runs))
                                for (m, size, L, check, p, t), runs in GROUPS.items()
                                if (m, size, L, check) == (mode, n, length, error))
                values = [baseline / time / (p if metric == "efficiency" else 1)
                          for p, time in points]
                label = error_mode(error)
                if len(modes) > 1:
                    label = f"{NAMES[mode]}, {label}"
                ax.plot([p for p, _ in points], values, linestyle=style,
                        marker=MARKERS[mode], markersize=3.2, color=COLORS[mode], label=label)
        ax.axvline(48, color="#888888", linestyle=":", linewidth=1)
        ax.set(xscale="log", title=f"N = {n}", xlabel="CPU-исполнители")
        ax.xaxis.set_major_locator(FixedLocator(workers))
        ax.xaxis.set_major_formatter(ScalarFormatter())
        grid(ax)
    axes[0].set_ylabel("Эффективность E" if metric == "efficiency" else "Ускорение S")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=2, fontsize=9)
    save(fig, name)


def cpu_mpi_comparison_plot():
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.2), sharey=True, layout="constrained")
    length = LENGTHS[1]
    hybrid_ranks = (2, 4, 8, 16)
    colors = ("#275598", "#007F86", "#9B4F1F")
    for ax, mpi_rank_factor, title in zip(
        axes, (1, 4), ("Одинаковое число MPI-процессов", "Одинаковое число исполнителей")
    ):
        ax.axhline(1, color="#555555", linestyle=":", linewidth=1)
        for series, (n, color) in enumerate(zip(GRIDS[:3], colors)):
            ratios = [value("mpi", n, length, 1, ranks * mpi_rank_factor, field="program_s") /
                      value("mpi-openmp", n, length, 1, ranks, 4, field="program_s")
                      for ranks in hybrid_ranks]
            ax.bar([i + (series - 1) * .23 for i in range(len(hybrid_ranks))],
                   ratios, width=.21, color=color, label=f"N = {n}")
        ax.set(title=title, xlabel="MPI-процессы" if mpi_rank_factor == 1 else "CPU-исполнители",
               xticks=range(len(hybrid_ranks)), xticklabels=[r * mpi_rank_factor for r in hybrid_ranks])
        grid(ax)
    axes[0].set_ylabel("Время MPI / время MPI + OpenMP")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=3, fontsize=9)
    save(fig, "cpu-mpi-comparison")

def comparison_speedup_plot():
    length = LENGTHS[1]
    fig, axes = plt.subplots(2, 2, figsize=(9.2, 5), sharey=True, layout="constrained")
    fields = ("program_s", "compute_s")
    for error, row in enumerate(axes):
        for ax, field in zip(row, fields):
            ax.axhline(1, color="#888888", linestyle=":", linewidth=1)
            for devices, color, offset in ((1, "#275598", -.19), (2, "#007F86", .19)):
                points = []
                for position, n in enumerate(GRIDS):
                    time = value("cuda", n, length, error, devices, field=field)
                    if time is not None:
                        cpu_time = best_cpu(n, length, error, field)[0]
                        points.append((position + offset, cpu_time / time))
                x, speedups = zip(*points)
                bars = ax.bar(x, speedups, width=.33, color=color, label=f"{devices} GPU")
                labels = [f"{speedup:.2f}".rstrip("0").rstrip(".").replace(".", ",") for speedup in speedups]
                ax.bar_label(bars, labels=labels, padding=2, fontsize=8,
                             bbox={"facecolor": "white", "edgecolor": "none", "pad": .1})
            ax.set(xticks=range(len(GRIDS)), xticklabels=GRIDS)
            ax.margins(y=.16)
            grid(ax)
        row[0].set_ylabel(("С проверкой" if error else "Без проверки") + "\nУскорение")
    axes[0, 0].set_title("По полному времени")
    axes[0, 1].set_title("По времени расчёта")
    for ax in axes[-1]:
        ax.set_xlabel("N")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=2, fontsize=9)
    save(fig, "cpu-gpu-speedup")


def max_error(mode, n, length):
    samples = [run["max_error"] for (m, size, L, check, _, _), runs in GROUPS.items()
               if (m, size, L, check) == (mode, n, length, 1) for run in runs]
    return max(samples, default=None)


def error_plot(name="error", sizes=GRIDS, modes=("cuda",)):
    figsize = (8.5, 3.35) if modes == ("cuda",) else (4.4, 3.05)
    fig, ax = plt.subplots(figsize=figsize, layout="constrained")
    for length, color in zip(LENGTHS, ("#275598", "#007F86")):
        if modes == ("cuda",):
            errors = [value("cuda", n, length, 1, 2, field="max_error") for n in sizes]
        else:
            errors = [max(err for mode in modes if (err := max_error(mode, n, length)) is not None)
                      for n in sizes]
        ax.plot(sizes, errors, "o-", color=color, label="L = " + ("1" if length == "1" else "π"))
    ax.set(yscale="log", xlabel="N", ylabel="Максимальная погрешность", xticks=sizes)
    ax.legend()
    grid(ax)
    save(fig, name)


def phases_plot():
    fig, ax = plt.subplots(figsize=(8, 3.2), layout="constrained")
    for error, color, offset in [(0, "#275598", -.19), (1, "#007F86", .19)]:
        percentages = []
        for n in GRIDS:
            runs = GROUPS["cuda", n, "1", error, 2, 1]
            percentages.append(median(
                100 * (run["exchange_ms"] - run["stall_ms"]) / run["exchange_ms"]
                for run in runs
            ))
        bars = ax.bar([i + offset for i in range(len(GRIDS))], percentages,
                      width=.34, color=color, label=error_mode(error))
        ax.bar_label(bars, labels=[f"{p:.1f}".rstrip("0").rstrip(".").replace(".", ",") + "%" for p in percentages],
                     padding=3, fontsize=9)
    ax.set(xlabel="N", ylabel="Скрытая доля обмена, %", ylim=(0, 110),
           xticks=range(len(GRIDS)), xticklabels=GRIDS, yticks=range(0, 101, 20))
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.18), ncol=2, fontsize=9)
    grid(ax)
    save(fig, "gpu-exchange")

def gpu_stage_share_plot():
    stages = [
        ("interior_ms", "Расчёт внутренних узлов", "#275598"),
        ("stall_ms", "Ожидание данных", "#9B4F1F"),
        ("boundary_ms", "Расчёт границ", "#62556E"),
        ("error_ms", "Вычисление и редукция ошибки", "#007F86"),
    ]
    durations = [
        [value("cuda", n, "1", 1, 2, field=field) for field, _, _ in stages]
        for n in GRIDS
    ]
    fig, ax = plt.subplots(figsize=(8, 3.35), layout="constrained")
    bases = [0.0] * len(GRIDS)
    for index, (_, label, color) in enumerate(stages):
        shares = [100 * row[index] / sum(row) for row in durations]
        bars = ax.bar(range(len(GRIDS)), shares, bottom=bases, width=.6,
                      color=color, label=label)
        labels = [f"{share:.0f}%" if share >= 8 else "" for share in shares]
        ax.bar_label(bars, labels=labels, label_type="center", color="white")
        bases = [base + share for base, share in zip(bases, shares)]
    ax.set(xlabel="N", ylabel="Доля времени, %", ylim=(0, 100),
           xticks=range(len(GRIDS)), xticklabels=GRIDS)
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.18), ncol=2)
    grid(ax)
    save(fig, "gpu-stage-shares")


def time_breakdown_plot(cases, detail, name):
    lifetime = [("Инициализация", "init_s"), ("Расчёт", "compute_s"),
                ("Завершение", "final_s")]
    colors = ("#62556E", "#007F86", "#275598", "#9B4F1F", "#795623", "#8A3D62")
    panels = [(lifetime, "Всё выполнение")]
    if detail:
        panels.append((detail, "Доли измеренных этапов расчёта"))
    height = max(5.2, 1.85 + .8 * len(cases)) if detail else 1.5 + .45 * len(cases)
    fig, axes = plt.subplots(len(panels), 1, figsize=(10, height),
                             squeeze=False, layout="constrained")
    for ax, (fields, title) in zip(axes[:, 0], panels):
        fields = [(step, field) for step, field in fields
                  if any(field in GROUPS[case][0] for _, case in cases)]
        labeled = set()
        for row, (_, case) in enumerate(cases):
            times = [median(run.get(field, 0) for run in GROUPS[case]) for _, field in fields]
            total = sum(times)
            left = 0
            callouts = []
            for (step, _), time, color in zip(fields, times, colors):
                if not time:
                    continue
                share = 100 * time / total
                center = left + share / 2
                ax.barh(row, share, left=left, height=.42, color=color,
                        label=step if step not in labeled else None)
                labeled.add(step)
                percent = (f"{share:.0f}%" if share >= 10 else f"{share:.1f}%").replace(".", ",")
                if share < .05:
                    percent = "<0,1%"
                if share >= 7:
                    ax.text(center, row, percent, color="white", ha="center", va="center", fontsize=9)
                else:
                    callouts.append((center, percent))
                left += share
            positions = []
            for center, _ in callouts:
                positions.append(max(center, positions[-1] + 8 if positions else 2))
            if positions and positions[-1] > 98:
                for index in reversed(range(len(positions))):
                    limit = 98 if index == len(positions) - 1 else positions[index + 1] - 8
                    positions[index] = min(positions[index], limit)
            for (center, percent), position in zip(callouts, positions):
                ax.annotate(percent, (center, row + .21), (position, row + .48),
                            ha="center", va="top", fontsize=8,
                            arrowprops={"arrowstyle": "-", "color": "#535353", "lw": .6,
                                        "shrinkA": 0, "shrinkB": 0})
        ax.set(title=title, xlim=(0, 100), xticks=[0, 25, 50, 75, 100],
               xticklabels=["0%", "25%", "50%", "75%", "100%"],
               yticks=range(len(cases)), yticklabels=[label for label, _ in cases],
               ylim=(len(cases) - .14, -.34))
        ax.legend(loc="upper center", bbox_to_anchor=(.5, -.18), ncol=3, fontsize=8)
    save(fig, name)

def fmt(number):
    if number is None:
        return "--"
    formatted = format(Decimal(f"{number:.3g}"), "f")
    if "." in formatted:
        formatted = formatted.rstrip("0").rstrip(".")
    return formatted.replace(".", "{,}")

def fmt_time(seconds):
    if seconds is None:
        return "--"
    if seconds < .1:
        return f"{fmt(1000 * seconds)}~мс"
    return f"{fmt(seconds)}~с"

def table_row(*cells):
    return " & ".join(map(str,cells)) + r" \\" + "\n"

def result_table(columns, caption, headers, rows, groups=None, *, label=None):
    def centered_header(cells):
        return table_row(*(cell if cell.startswith(r"\multicolumn")
                           else rf"\multicolumn{{1}}{{|c|}}{{{cell}}}"
                           for cell in cells))

    head = r"\hline"
    if groups:
        head += centered_header(groups) + r"\hline"
    head += centered_header(headers) + r"\hline" + "\n"
    body = [row + r"\hline" + "\n" for row in rows]
    spacing = 1.0 if len(rows) > 12 else 1.08
    column_spec = "|".join(columns)
    caption_label = rf"\label{{{label}}}" if label else ""
    return (
        rf"\begingroup\setlength{{\tabcolsep}}{{{3.5 if groups else 4}pt}}" + "\n"
        + rf"\renewcommand{{\arraystretch}}{{{spacing}}}" + "\n"
        + rf"\begin{{longtable}}{{|{column_spec}|}}" + "\n"
        + rf"\caption{{{caption}}}{caption_label} \\" + "\n"
        + head + r"\endfirsthead" + "\n"
        + rf"\caption[]{{{caption} (продолжение)}} \\" + "\n"
        + head + r"\endhead" + "\n"
        + r"\endfoot" + "\n"
        + "".join(body) + r"\end{longtable}\endgroup" + "\n"
    )

# Compare the two error modes within each grid and resource configuration.
case_order = itemgetter(1, 2, 4, 5, 3)


def write_run_tables():
    layouts = [
        ("cpu-openmp-table", "OpenMP", ("seq", "openmp"), ("Потоки",), (5,), GRIDS[:3]),
        ("cpu-openmp-full-table", "OpenMP", ("seq", "openmp"), ("Потоки",), (5,), GRIDS),
        ("cpu-mpi-table", "MPI", ("mpi",), ("MPI-процессы",), (4,), GRIDS),
        ("cpu-mpi-openmp-table", "MPI + OpenMP", ("mpi-openmp",), ("MPI-процессы", "Потоки"), (4, 5), GRIDS),
        ("gpu-results-table", "MPI + CUDA", ("cuda",), ("GPU",), (4,), GRIDS),
    ]
    fields = ("program_s", "compute_s")
    for name, title, modes, resources, resource_indices, sizes in layouts:
        headers = [*resources, "$N^3$", "$L$", "Проверка", "Полное", "Расчёт",
                   "Полное", "Расчёт", "Погрешность"]
        n_parameters = len(resources) + 3
        groups = [rf"\multicolumn{{{n_parameters}}}{{|c|}}{{Гиперпараметры}}",
                  r"\multicolumn{2}{c|}{Время, с}", r"\multicolumn{2}{c|}{Ускорение}",
                  r"\multicolumn{1}{c|}{}"]
        cases = sorted((case for case in GROUPS if case[0] in modes and case[1] in sizes), key=case_order)
        rows = []
        for case in cases:
            mode, n, length, check, _, _ = case
            times = [value(*case, field=field) for field in fields]
            baseline = [value("seq", n, length, check, 1, field=field) for field in fields]
            speedup = [fmt(reference / time if reference is not None else None)
                       for reference, time in zip(baseline, times)]
            error = max_error(mode, n, length) if check else None
            rows.append(table_row(*(case[i] for i in resource_indices), f"${n}^3$", label_length(length),
                                  label_error(check), *(fmt(time) for time in times),
                                  *speedup, scientific(error)))
        caption = f"{title}. Время, ускорение и погрешность"
        (REPORT / f"{name}.tex").write_text(result_table("r" * len(headers), caption, headers, rows, groups))


def write_cpu_comparison_tables():
    modes = ("seq", "openmp", "mpi", "mpi-openmp")
    fields = ("program_s", "compute_s")
    length = LENGTHS[1]
    headers = ["$N$", "Реализация", "Время, с", r"$p\times t$", "$S$",
               "Время, с", r"$p\times t$", "$S$"]
    groups = [r"\multicolumn{2}{|c|}{}", r"\multicolumn{3}{c|}{Полное время}",
              r"\multicolumn{3}{c|}{Время расчёта}"]
    for stage in range(1, 5):
        rows = []
        sizes = GRIDS if stage == 4 else GRIDS[:3]
        for n in sizes:
            for mode in modes[:stage + 1]:
                cases = [case for case in GROUPS if case[:4] == (mode, n, length, 1)]
                if not cases:
                    continue
                cells = [n, NAMES[mode]]
                for field in fields:
                    time, ranks, threads = min((value(*case, field=field), *case[4:]) for case in cases)
                    baseline = value("seq", n, length, 1, 1, field=field)
                    cells.extend((fmt(time), f"${ranks}\\times {threads}$",
                                  fmt(baseline / time if baseline is not None else None)))
                rows.append(table_row(*cells))
        caption = "Лучшие конфигурации CPU по полному времени и времени расчёта"
        (REPORT / f"stage-{stage}-cpu-comparison.tex").write_text(
            result_table("rlrrrrrr", caption, headers, rows, groups))


def label_length(length):
    return "$1$" if length == "1" else r"$\pi$"


def label_error(check):
    return "да" if check else "нет"


def scientific(number):
    if number is None:
        return "--"
    significand, exponent = f"{number:.2e}".split("e")
    return "$" + f"{significand.replace('.', '{,}')} \\cdot 10^{{{int(exponent)}}}$"


def write_table(name, title, headers, rows, columns=None, *, label=None):
    spec = columns or "r" * len(headers)
    (REPORT / f"{name}.tex").write_text(result_table(spec, title, headers, rows, label=label))


def write_phase_table(name, title, cases, headers, prefix, fields, *, label=None):
    rows = []
    for case in cases:
        cells = [fmt((1000 if field.endswith("_s") else 1) * value(*case, field=field))
                 for _, field in fields]
        rows.append(table_row(*prefix(case), *cells))
    write_table(name, title, [*headers, *(heading for heading, _ in fields)], rows, label=label)


def write_cpu_phases():
    totals = [("Расчёт", "compute_s"), ("Заверш.", "final_s"), ("Полное", "program_s")]
    setup = [(r"\shortstack{Предподсчёт \\ коэффициентов}", "components_ms"), ("Слой 0", "initial_layer_ms")]
    work = [("Внутр.", "interior_ms"), ("Грань", "boundary_ms")]
    messages = [("Вызовы", "posting_ms"), ("Ожидание", "wait_ms"),
                ("Обмен", "exchange_ms"), ("Редукция", "mpi_reduce_ms")]

    openmp_settings = {case[1]: case[4:] for _, case in fastest_profiles("openmp", LENGTHS[1], GRIDS[:3])}
    for mode, settings in (("seq", {(1, 1)}), ("openmp", set()),
                           ("mpi", {(48, 1)}), ("mpi-openmp", {(8, 4), (24, 4)})):
        length = LENGTHS[1] if mode in ("seq", "openmp") else LENGTHS[0]
        tex_length = r"\pi" if length == LENGTHS[1] else "1"
        cases = sorted((case for case in GROUPS
                        if case[0] == mode and case[2] == length
                        and (case[4:] == openmp_settings.get(case[1]) if mode == "openmp"
                             else case[4:] in settings)), key=case_order)

        def prefix(case):
            _, n, _, error, ranks, threads = case
            return n, f"{ranks}/{threads}", label_error(error)

        headers = ["$N$", "$p/t$", "Проверка"]
        timed_work = work if mode.startswith("mpi") else [("Шаги", "layers_ms")]
        fields = [("Иниц.", "init_s"), *setup, *timed_work, *totals]
        write_phase_table(f"cpu-{mode}-phases", f"{NAMES[mode]}. Время этапов при $L={tex_length}$, мс",
                          cases, headers, prefix, fields)
        if mode.startswith("mpi"):
            write_phase_table(f"cpu-{mode}-exchange", f"{NAMES[mode]}. Коммуникации при $L=1$, мс",
                              cases, headers, prefix, messages, label=f"tab:{mode}-exchange")


def write_errors():
    names = {**NAMES, "mpi-openmp": r"\shortstack[r]{MPI + \\ OpenMP}",
             "cuda": r"\shortstack[r]{MPI + \\ CUDA}"}
    for modes, sizes, name in [
        (("seq", "openmp"), GRIDS[:3], "openmp-errors"),
        (("seq", "openmp", "mpi"), GRIDS, "mpi-errors"),
        (("seq", "openmp", "mpi", "mpi-openmp"), GRIDS, "mpi-openmp-errors"),
        (("seq", "openmp", "mpi", "mpi-openmp", "cuda"), GRIDS, "error-table"),
    ]:
        lines = [r"\begin{tabular}{rr" + "r" * len(modes) + "}" + "\n",
                 r"\toprule" + "\n",
                 table_row("$N$", "$L$", *(names[mode] for mode in modes)),
                 r"\midrule" + "\n"]
        for n in sizes:
            for length in LENGTHS:
                errors = [None if mode == "openmp" and n in GRIDS[3:] and "cuda" not in modes
                          else max_error(mode, n, length) for mode in modes]
                lines.append(table_row(n, label_length(length), *(scientific(error) for error in errors)))
        lines += [r"\bottomrule" + "\n", r"\end{tabular}" + "\n"]
        (REPORT / f"{name}.tex").write_text("".join(lines))


def write_gpu_tables():
    cases = sorted((case for case in GROUPS if case[0] == "cuda"), key=case_order)

    def prefix(case):
        _, n, length, error, devices, _ = case
        return n, label_length(length), label_error(error), devices

    headers = ["$N$", "$L$", "Проверка", "GPU"]
    write_phase_table("gpu-lifetime-table", "MPI + CUDA. Инициализация и завершение, мс",
                      cases, headers, prefix, [("Инициализация", "init_s"), ("Завершение", "final_s")])

    write_phase_table("gpu-phases-table", "MPI + CUDA. Вычислительные этапы, мс", cases, headers, prefix,
                      [(r"\shortstack{Предподсчёт \\ коэффициентов}", "components_ms"), ("Слой 0", "initial_layer_ms"), ("Внутр.", "interior_ms"),
                       ("Грань", "boundary_ms"), ("Ошибка", "error_compute_ms"), ("Ред. GPU", "gpu_reduce_ms")])
    two_gpu_cases = [case for case in cases if case[4] == 2]
    write_phase_table("gpu-exchange-table", "MPI + CUDA. Обмен границами между двумя GPU, мс",
                      two_gpu_cases, headers[:-1], lambda case: prefix(case)[:-1],
                      [("GPU → CPU", "boundary_d2h_ms"), ("MPI", "mpi_exchange_ms"), ("MPI ждёт", "wait_ms"),
                       ("CPU → GPU", "boundary_h2d_ms"), ("Обмен", "exchange_ms"), ("Простой", "stall_ms")])
    write_phase_table("gpu-aux-transfer-table", "MPI + CUDA. Передачи коэффициентов и максимума ошибки, мс",
                      cases, headers, prefix, [(r"\shortstack{Коэффициенты \\ CPU → GPU}", "components_h2d_ms"),
                                               ("Ошибка GPU → CPU", "error_d2h_ms"), ("Ред. MPI", "mpi_reduce_ms")])

    length = LENGTHS[1]
    for field, name, title in (
        ("program_s", "comparison-table", "Полное время"),
        ("compute_s", "comparison-compute-table", "Время расчёта"),
    ):
        comparison = []
        for n in GRIDS:
            for error in (0, 1):
                t_cpu, mode, ranks, threads = best_cpu(n, length, error, field)
                t1 = value("cuda", n, length, error, 1, field=field)
                t2 = value("cuda", n, length, error, 2, field=field)
                comparison.append(table_row(n, label_error(error), f"{NAMES[mode]} ({ranks}/{threads})",
                                            fmt_time(t_cpu), fmt_time(t1), fmt_time(t2),
                                            fmt(t_cpu / t1 if t1 else None), fmt(t_cpu / t2)))
        write_table(name, title + r" и ускорение GPU относительно лучшей конфигурации CPU, $L=\pi$",
                    ["$N$", "Проверка", "Лучший CPU ($p/t$)", "CPU", "1 GPU", "2 GPU", "$S_{1}$", "$S_{2}$"],
                    comparison, columns="rrlrrrrr")


def fastest_profiles(mode, length=LENGTHS[0], sizes=GRIDS):
    label = {"openmp": "OpenMP ({threads} пот.)", "mpi": "MPI ({ranks} проц.)",
             "mpi-openmp": "MPI + OpenMP ({ranks} × {threads})", "cuda": "{ranks} GPU"}[mode]
    profiles = []
    for n in sizes:
        cases = [case for case in GROUPS if case[:4] == (mode, n, length, 1)]
        if cases:
            fastest = min(cases, key=lambda case: value(*case, field="program_s"))
            ranks, threads = fastest[4:]
            profiles.append((f"N = {n}, " + label.format(ranks=ranks, threads=threads), fastest))
    return profiles


def write_scaling_figures():
    for stage, mode in enumerate(("openmp", "mpi", "mpi-openmp"), 1):
        scaling_plot(LENGTHS[1], f"stage-{stage}-cpu-time", mode, "time")
        for metric in ("speedup", "efficiency"):
            scaling_plot(LENGTHS[1], f"{mode}-{metric}", mode, metric)
    gpu_metric_plot("gpu-time", "time")
    gpu_metric_plot("gpu-scaling", "speedup")
    gpu_relative_speed_plot()


def write_breakdown_figures():
    seq_profiles = [(f"N = {n}, последовательная", ("seq", n, LENGTHS[1], 1, 1, 1))
                    for n in GRIDS[:3]]
    setup = [("Предподсчёт коэффициентов", "components_ms"), ("Начальный слой", "initial_layer_ms")]
    openmp_detail = [*setup, ("Расчёт шагов", "layers_ms")]
    time_breakdown_plot(seq_profiles + fastest_profiles("openmp", LENGTHS[1], GRIDS[:3]), openmp_detail, "stage-1-cpu-breakdown")
    cpu_detail = [*setup, ("Внутренность", "interior_ms"), ("Границы", "boundary_ms"),
                  ("Ожидание MPI", "wait_ms")]
    for stage, mode in ((2, "mpi"), (3, "mpi-openmp")):
        time_breakdown_plot(fastest_profiles(mode), cpu_detail, f"stage-{stage}-cpu-breakdown")
    gpu_detail = [("Начальный слой", "initial_layer_ms"), ("Внутренность", "interior_ms"),
                  ("Границы", "boundary_ms"), ("Простой из-за обмена", "stall_ms"),
                  ("Расчёт ошибки", "error_compute_ms"), ("Редукция ошибки", "error_reduce_ms")]
    time_breakdown_plot(fastest_profiles("cuda"), gpu_detail, "gpu-time-breakdown")


if __name__ == "__main__":
    FIGURES.mkdir(exist_ok=True)
    write_csv()
    write_run_tables()
    write_cpu_comparison_tables()
    write_cpu_phases()
    write_errors()
    write_gpu_tables()
    write_scaling_figures()
    write_breakdown_figures()
    cpu_plot(LENGTHS[1], "speedup", "cpu-speedup-pi", ("openmp", "mpi", "mpi-openmp"))
    cpu_plot(LENGTHS[1], "efficiency", "cpu-efficiency-pi", ("openmp", "mpi", "mpi-openmp"))
    cpu_mpi_comparison_plot()
    comparison_speedup_plot()
    error_plot("cpu-error-openmp", GRIDS[:3], ("seq", "openmp"))
    error_plot("cpu-error-mpi", GRIDS, ("seq", "openmp", "mpi"))
    error_plot()
    phases_plot()
    gpu_stage_share_plot()
