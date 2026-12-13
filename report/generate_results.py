import csv
import re
import tarfile
from collections import defaultdict
from decimal import Decimal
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
CPU_ARCHIVE = ROOT / "current_results/starling/raw-results.tar.gz"
CPU_LARGE = DATA / "starling-mpi-large-53691.out"
GPU_LOG = ROOT / "current_results/polus/cuda-reduce-final-MUB091Rq.log"
LENGTHS = ("1", "3.141592653589793")
CONDITIONS = [(length, error) for length in LENGTHS for error in (0, 1)]
GRIDS = (128, 256, 512, 768, 1024)
NAMES = {"seq": "Последовательная", "openmp": "OpenMP", "mpi": "MPI",
         "mpi-openmp": "MPI + OpenMP", "cuda": "MPI + CUDA"}
PHASES = {
    "Initialization": "initialization_ms",
    "Interior computation": "interior_ms",
    "Boundary exchange (rank average)": "exchange_ms",
    "Boundary exchange stall (rank average)": "stall_ms",
    "Boundary computation": "boundary_ms",
    "Error reduction": "error_ms",
    "Cleanup": "cleanup_ms",
}
NUMBER = r"[\d.eE+-]+"

def result(text):
    error = re.search(rf"^Max error: ({NUMBER})$", text, re.M)
    total = re.search(rf"^Total time: ({NUMBER})s$", text, re.M)
    compute = re.search(rf"^Total compute time: ({NUMBER})s$", text, re.M)
    assert error and total
    values = {"max_error": float(error[1]), "compute_s": float((compute or total)[1])}
    if compute:
        values["total_s"] = float(total[1])
        for label, field in PHASES.items():
            label_pattern = r"Error (?:reduction|check)" if label == "Error reduction" else re.escape(label)
            phase = re.search(rf"^\* {label_pattern}: ({NUMBER}) ms$", text, re.M)
            assert phase, label
            values[field] = float(phase[1])
    return values

def read_batch(path, executable, mode, cluster):
    pattern = (rf"^START {executable} N=(\d+) L=(\S+) ranks=(\d+) check_error=(\d+) repeat=(\d+)"
               rf"\n(.*?)^DONE {executable} N=\1 L=\2 ranks=\3 check_error=\4 repeat=\5$")
    for match in re.finditer(pattern, path.read_text(), re.M | re.S):
        n, length, ranks, error, repeat, body = match.groups()
        yield (cluster, mode, int(n), length, int(error), int(ranks), 1, int(repeat)), result(body)

def load():
    runs = {}
    pattern = re.compile(r"(seq|openmp|mpi|mpi-openmp)_N(\d+)_L([^_]+)_E(\d+)_P(\d+)_T(\d+)_R(\d+)\.out")
    with tarfile.open(CPU_ARCHIVE) as archive:
        for member in archive:
            match = pattern.fullmatch(Path(member.name).name)
            if match:
                mode, n, length, error, ranks, threads, repeat = match.groups()
                key = ("Starling", mode, int(n), length, int(error), int(ranks), int(threads), int(repeat))
                assert key not in runs
                runs[key] = result(archive.extractfile(member).read().decode())
    assert len(runs) == 2208, len(runs)
    for path, executable, mode, cluster, expected in [
        (CPU_LARGE, "main-mpi", "mpi", "Starling", 12),
        (GPU_LOG, "main-cuda", "cuda", "Polus", 108),
    ]:
        batch = dict(read_batch(path, executable, mode, cluster))
        assert len(batch) == expected
        assert not runs.keys() & batch.keys()
        runs.update(batch)
    return runs

RUNS = load()
GROUPS = defaultdict(list)
for (_, mode, n, length, error, ranks, threads, _), row in RUNS.items():
    GROUPS[mode, n, length, error, ranks, threads].append(row)
assert len(GROUPS) == 316
assert all(len(rows) == (3 if key[0] == "cuda" or key[1] > 512 else 8)
           for key, rows in GROUPS.items())
assert all(min(row["compute_s"] for row in rows) > 0 for rows in GROUPS.values())

def value(mode, n, length, error, ranks, threads=1, field="compute_s"):
    rows = GROUPS.get((mode, n, length, error, ranks, threads))
    return median(row[field] for row in rows) if rows else None

def best_cpu(n, length, error):
    return min((median(row["compute_s"] for row in rows), mode, ranks, threads)
               for (mode, size, L, check, ranks, threads), rows in GROUPS.items()
               if (size, L, check) == (n, length, error) and mode not in ("seq", "cuda"))

def write_csv():
    keys = ["cluster", "mode", "N", "L", "check_error", "ranks", "threads", "repeat"]
    fields = ["compute_s", "total_s", "max_error", *PHASES.values()]
    with (DATA / "runs.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(keys + fields)
        for key, row in sorted(RUNS.items()):
            writer.writerow([*key, *(row.get(field, "") for field in fields)])

COLORS = {"openmp": "#007F86", "mpi": "#275598", "mpi-openmp": "#9B4F1F",
          "seq": "#62556E", "cuda": "#007F86"}
MARKERS = {"openmp": "o", "mpi": "s", "mpi-openmp": "^"}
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

def cpu_plot(length, metric, name):
    fig, axes = plt.subplots(2, 3, figsize=(10, 5.35), layout="constrained")
    workers = [2, 4, 8, 16, 32, 48, 96]
    for error, row in enumerate(axes):
        for n, ax in zip(GRIDS[:3], row):
            baseline = value("seq", n, length, error, 1)
            for mode in ("openmp", "mpi", "mpi-openmp"):
                points = sorted((p*t, median(run["compute_s"] for run in runs))
                                for (m, size, L, check, p, t), runs in GROUPS.items()
                                if (m, size, L, check) == (mode, n, length, error))
                ax.plot([p for p, _ in points],
                        [baseline / time / (p if metric == "efficiency" else 1) for p, time in points],
                        marker=MARKERS[mode], markersize=3.2, color=COLORS[mode], label=NAMES[mode])
            ax.axvline(48, color="#888888", linestyle=":", linewidth=1)
            ax.set(xscale="log", title=f"N = {n}\n{error_mode(error)}")
            ax.xaxis.set_major_locator(FixedLocator(workers))
            ax.xaxis.set_major_formatter(ScalarFormatter())
            ax.set_xlabel("CPU-исполнители")
            grid(ax)
    for ax in axes[:, 0]:
        ax.set_ylabel("Эффективность E" if metric == "efficiency" else "Ускорение S")
    axes[0, 0].legend(loc="best", fontsize=9)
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
            ratios = [value("mpi", n, length, 1, ranks * mpi_rank_factor) /
                      value("mpi-openmp", n, length, 1, ranks, 4) for ranks in hybrid_ranks]
            ax.bar([i + (series - 1) * .23 for i in range(len(hybrid_ranks))],
                   ratios, width=.21, color=color, label=f"N = {n}")
        ax.set(title=title, xlabel="MPI-процессы" if mpi_rank_factor == 1 else "CPU-исполнители",
               xticks=range(len(hybrid_ranks)), xticklabels=[r * mpi_rank_factor for r in hybrid_ranks],
               ylim=(0, 3.5))
        grid(ax)
    axes[0].set_ylabel("Время MPI / время MPI + OpenMP")
    axes[1].legend(loc="upper right", fontsize=9)
    save(fig, "cpu-mpi-comparison")

def gpu_plot():
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.35), layout="constrained")
    length = LENGTHS[1]
    sizes = GRIDS[:3]
    variants = [(devices, error) for devices in (1, 2) for error in (0, 1)]
    for col, ax in enumerate(axes):
        for series, (devices, error) in enumerate(variants):
            speedups = [value("seq", n, length, error, 1) /
                        value("cuda", n, length, error, devices) for n in sizes]
            heights = [speedup / devices for speedup in speedups] if col else speedups
            color = "#275598" if devices == 1 else "#007F86"
            bars = ax.bar([i + (series - 1.5) * .19 for i in range(len(sizes))], heights,
                          width=.17, color="white" if error else color, edgecolor=color,
                          hatch="////" if error else None, label=f"{devices} GPU, {error_mode(error)}")
            ax.bar_label(bars, fmt="%.0f", padding=2, fontsize=9)
        ax.set(title="В расчёте на одну GPU" if col else "Относительно последовательного CPU",
               xlabel="N", ylabel="Ускорение, ×", xticks=range(len(sizes)), xticklabels=sizes)
        ax.set_ylim(0, 155 if col else 295)
        grid(ax)
    handles, labels = axes[0].get_legend_handles_labels()
    axes[0].legend(handles, labels, loc="upper left", bbox_to_anchor=(-.03, -.22),
                   ncol=2, fontsize=9)
    save(fig, "gpu-scaling")

def comparison_plot():
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.4), sharey=True, layout="constrained")
    length = "1"
    for error, ax in enumerate(axes):
        ns = GRIDS
        ax.plot(ns, [best_cpu(n, length, error)[0] for n in ns], "s-", color="#9B4F1F", label="Лучший CPU")
        for devices, color in [(1, "#275598"), (2, "#007F86")]:
            sizes = [n for n in ns if value("cuda", n, length, error, devices) is not None]
            ax.plot(sizes, [value("cuda", n, length, error, devices) for n in sizes],
                    "o-", color=color, label=f"{devices} GPU")
        ax.set(yscale="log", title=error_mode(error), xlabel="N", ylabel="Время расчёта, с", xticks=ns)
        grid(ax)
    axes[0].legend(fontsize=9)
    save(fig, "cpu-gpu-comparison")

def comparison_speedup_plot(field, name):
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.4), sharey=True, layout="constrained")
    for error, ax in enumerate(axes):
        ax.axhline(1, color="#888888", linestyle=":", linewidth=1)
        for devices, color, offset in [(1, "#275598", -.19), (2, "#007F86", .19)]:
            points = []
            for position, n in enumerate(GRIDS):
                time = value("cuda", n, "1", error, devices, field=field)
                if time is not None:
                    points.append((position + offset, best_cpu(n, "1", error)[0] / time))
            x, speedups = zip(*points)
            bars = ax.bar(x, speedups, width=.34, color=color, label=f"{devices} GPU")
            ax.bar_label(bars, labels=[f"{speedup:.2f}".rstrip("0").rstrip(".").replace(".", ",") for speedup in speedups],
                         padding=2, fontsize=9)
        ax.set(title=error_mode(error), xlabel="N", xticks=range(len(GRIDS)), xticklabels=GRIDS)
        ax.set_ylim(0, 10.6)
        grid(ax)
    axes[0].set_ylabel("Ускорение относительно Starling")
    axes[1].legend(fontsize=9, loc="upper right")
    save(fig, name)

def error_plot():
    fig, ax = plt.subplots(figsize=(7, 3.5), layout="constrained")
    for length, color in zip(LENGTHS, ("#275598", "#007F86")):
        ax.plot(GRIDS, [value("cuda", n, length, 1, 2, field="max_error") for n in GRIDS],
                "o-", color=color, label="L = " + ("1" if length == "1" else "π"))
    ax.set(yscale="log", xlabel="N", ylabel=r"Максимальная абсолютная ошибка MPI и MPI + CUDA. Звёздочкой отмечены значения CUDA, подставленные при отсутствии замера MPI", xticks=GRIDS)
    ax.legend()
    grid(ax)
    save(fig, "error")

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

def result_table(columns, caption, headers, rows, subheaders=None):
    def centered_header(cells):
        return table_row(*(cell if cell.startswith(r"\multicolumn")
                           else rf"\multicolumn{{1}}{{|c|}}{{{cell}}}"
                           for cell in cells))

    if subheaders:
        fixed_columns = len(headers) - 4
        headers = [rf"\multirow{{2}}{{*}}{{{cell}}}" for cell in headers[:fixed_columns]] + headers[fixed_columns:]
        head = r"\hline" + centered_header(headers)
        head += rf"\cline{{{fixed_columns + 1}-{len(columns)}}}" + "\n"
        head += centered_header(subheaders) + r"\hline" + "\n"
    else:
        head = r"\hline" + centered_header(headers) + r"\hline" + "\n"
    body = [row + r"\hline" + "\n" for row in rows]
    spacing = 1.03 if len(rows) > 30 else 1.16 if len(rows) > 12 else 1.25
    column_spec = "|".join(columns)
    return (
        r"\begingroup\setlength{\tabcolsep}{4pt}" + "\n"
        + rf"\renewcommand{{\arraystretch}}{{{spacing}}}" + "\n"
        + rf"\begin{{longtable}}{{|{column_spec}|}}" + "\n"
        + rf"\caption{{{caption}}} \\" + "\n"
        + head + r"\endfirsthead" + "\n"
        + rf"\caption[]{{{caption} (продолжение)}} \\" + "\n"
        + head + r"\endhead" + "\n"
        + r"\endfoot" + "\n"
        + "".join(body) + r"\end{longtable}\endgroup" + "\n"
    )

def write_cpu_tables():
    conditions = [r"$L=1$, выкл.", r"$L=1$, вкл.", r"$L=\pi$, выкл.", r"$L=\pi$, вкл."]
    layouts = {
        "seq": ([], lambda p, t: []),
        "mpi": (["Процессы"], lambda p, t: [p]),
        "openmp": (["Потоки"], lambda p, t: [t]),
        "mpi-openmp": (["Процессы", "Потоки на процесс"], lambda p, t: [p, t]),
    }
    for mode, (headers, parameters) in layouts.items():
        rows = []
        is_parallel = mode != "seq"
        configurations = sorted({(n, p, t) for m, n, _, _, p, t in GROUPS if m == mode})
        for n, p, t in configurations:
            cells = []
            for length, error in CONDITIONS:
                time = value(mode, n, length, error, p, t)
                base = value("seq", n, length, error, 1)
                cells.append(fmt_time(time))
                if is_parallel:
                    cells.append(fmt(base / time if base is not None and time is not None else None))
            rows.append(table_row(n, *parameters(p, t), *cells))
        caption = (f"{NAMES[mode]}. Время расчёта и ускорение относительно последовательной версии"
                   if is_parallel else "Последовательная версия. Время расчёта")
        column_headers = ["$N$", *headers]
        subheaders = None
        if is_parallel:
            column_headers += [rf"\multicolumn{{2}}{{|c|}}{{{condition}}}" for condition in conditions]
            subheaders = [""] * (1 + len(headers)) + ["$T$", "$S$"] * len(conditions)
        else:
            column_headers += conditions
        columns = 1 + len(headers) + len(conditions) * (2 if is_parallel else 1)
        (REPORT / f"cpu-{mode}-table.tex").write_text(
            result_table("r" * columns, caption, column_headers, rows, subheaders))

def write_tables():
    write_cpu_tables()
    gpu, phases = [], []
    for n in GRIDS:
        for length,error in CONDITIONS:
            for devices in (1,2):
                k = ("cuda",n,length,error,devices)
                time = value(*k)
                if time is None:
                    continue
                total = value(*k,field="total_s")
                base = value("seq",n,length,error,1)
                p1 = value("cuda",n,length,error,1)
                prefix = (n, "$1$" if length == "1" else r"$\pi$", "да" if error else "нет", devices)
                gpu.append(table_row(*prefix,fmt_time(time),fmt_time(total),fmt(base/time if base else None),
                                     fmt(base/time/devices if base else None),fmt(p1/time if p1 else None)))
                phases.append(table_row(*prefix,*(fmt(value(*k, field=field)) for field in PHASES.values())))
    main = []
    errors = []
    for n in GRIDS:
        for e in (0,1):
            t_cpu, mode,p,t = best_cpu(n,"1",e)
            t1 = value("cuda",n,"1",e,1)
            t2 = value("cuda",n,"1",e,2)
            main.append(table_row(n,"да" if e else "нет",f"{NAMES[mode]} ({p} / {t})",fmt_time(t_cpu),fmt_time(t1),fmt_time(t2),
                                  fmt(t_cpu/t1 if t1 else None),fmt(t_cpu/t2)))
        def scientific(x):
            if x is None:
                return "--"
            mantissa, exponent = f"{x:.2e}".split("e")
            return f"${mantissa.rstrip('0').rstrip('.').replace('.', '{,}')} \\cdot 10^{{{int(exponent)}}}$"
        for length in LENGTHS:
            pe = value("mpi",n,length,1,48,field="max_error")
            ce = value("cuda",n,length,1,2,field="max_error")
            cpu_error = scientific(pe)
            if pe is None and ce is not None:
                cpu_error = scientific(ce) + r"\textsuperscript{*}"
            errors.append(table_row(n, "$1$" if length == "1" else r"$\pi$", cpu_error, scientific(ce)))
    (REPORT/"comparison-table.tex").write_text(result_table("rrlrrrrr","Время расчёта и ускорение GPU относительно лучшей конфигурации CPU, $L=1$",
        ["$N$",r"Расчёт ошибки","Лучший CPU ($p/t$)","CPU","1 GPU","2 GPU","$S_{1}$","$S_{2}$"],main))
    (REPORT/"error-table.tex").write_text(result_table("rrrr",r"Максимальная абсолютная ошибка MPI и MPI + CUDA. Звёздочкой отмечены значения CUDA, подставленные при отсутствии замера MPI",
        ["$N$","$L$","MPI, 48 процессов","MPI + CUDA, 2 GPU"],errors))
    (REPORT/"gpu-results-table.tex").write_text(
        result_table("rrrrrrrrr","MPI + CUDA. Время цикла, полное время, ускорение и эффективность относительно последовательной версии",
                   ["$N$","$L$",r"Расчёт ошибки","GPU","Расчёт","Всего","$S$","$E$","$S_{1\\to p}$"],gpu))
    (REPORT/"gpu-phases-table.tex").write_text(
        result_table("rrrrrrrrrrr","MPI + CUDA. Время этапов и ожидания данных после расчёта внутренних узлов, мс",
                   ["$N$","$L$",r"Расчёт ошибки","GPU","Иниц.","Внутр.","Обмен","Простой","Граница","Ошибка","Очистка"],phases))

if __name__ == "__main__":
    FIGURES.mkdir(exist_ok=True)
    write_csv()
    write_tables()
    cpu_plot(LENGTHS[1], "speedup", "cpu-speedup-pi")
    cpu_plot(LENGTHS[1], "efficiency", "cpu-efficiency-pi")
    cpu_mpi_comparison_plot()
    gpu_plot()
    comparison_plot()
    comparison_speedup_plot("compute_s", "cpu-gpu-speedup")
    comparison_speedup_plot("total_s", "cpu-gpu-total-speedup")
    error_plot()
    phases_plot()
    gpu_stage_share_plot()
