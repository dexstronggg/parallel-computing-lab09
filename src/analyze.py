import csv
from pathlib import Path
from statistics import mean, stdev

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

out = Path("report")
sizes = [1, 2, 4, 8, 16]


def read(name):
    with (out / f"{name}.csv").open() as stream:
        return list(csv.DictReader(stream))


def write(name, lines):
    (out / f"{name}.md").write_text("\n".join(lines)+"\n", encoding="utf-8")


def tables():
    metrics = {}
    lines = ["| p | Время, с | Станд. отклонение, с | Ускорение | Эффективность, % | Макс. расхождение |",
             "|---:|---:|---:|---:|---:|---:|"]
    with (out / "metrics.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow("case n m p mean_s sd_s speedup efficiency_pct max_diff".split())
        for p in sizes:
            records = read(f"p{p}")
            for case in dict.fromkeys(r["case"] for r in records):
                rows = [r for r in records if r["case"] == case]
                assert sorted(int(r["trial"]) for r in rows) == [1, 2, 3]
                values = [float(r["seconds"]) for r in rows]
                error = max(float(r["max_diff"]) for r in rows)
                assert min(values) > 0 and error < 1e-8
                t, sd = mean(values), stdev(values)
                s = metrics[case, 1][0]/t if p > 1 else 1.
                e = 100*s/p
                n, m = rows[0]["n"], rows[0]["m"]
                metrics[case, p] = t, sd, s, e, n, m
                writer.writerow([case, n, m, p, t, sd, s, e, error])
                if case == "main":
                    lines.append(f"| {p} | {t:.4f} | {sd:.4f} | {s:.3f} | {e:.2f} | {error:.2e} |")
    write("main", lines)
    extra = ["| N | M | Последовательно, с | 4 процесса, с | Ускорение |",
             "|---:|---:|---:|---:|---:|"]
    for case in ("small_n", "mid_n", "main", "short", "mid_m"):
        t, _, s, _, n, m = metrics[case, 4]
        extra.append(f"| {n} | {m} | {metrics[case, 1][0]:.4f} | {t:.4f} | {s:.3f} |")
    write("sizes", extra)
    profile = ["| p | Весь расчёт, с | Соседние точки, с | Обмены прогонки, с | Раздача и сбор слоёв, с | Доля вызовов MPI, % |",
               "|---:|---:|---:|---:|---:|---:|"]
    for p in sizes[1:]:
        data = read(f"profile{p}")
        assert len(data) == 3
        t, h, b, d = [mean(float(r[key]) for r in data)
                      for key in ("seconds", "halo", "interface", "distribution")]
        profile.append(f"| {p} | {t:.4f} | {h:.4f} | {b:.4f} | {d:.4f} | {100*(h+b+d)/t:.1f} |")
    write("profile", profile)
    compare = ["| Схема | M | Последовательно, с | 4 процесса, с | Ускорение MPI | Отклонение от ROS1 при M = 10 000 |",
               "|:---|---:|---:|---:|---:|---:|"]
    errors = {r["case"]: float(r["max_diff"]) for r in read("refine")}
    for case, name in (("explicit", "Явная"), ("implicit", "ROS1")):
        t, _, s, _, _, m = metrics[case, 4]
        compare.append(f"| {name} | {m} | {metrics[case, 1][0]:.4f} | {t:.4f} | {s:.3f} | {errors[case]:.2e} |")
    write("compare", compare)
    return metrics


def save(fig, ax, name):
    ax.grid(alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(out / f"{name}.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def plots(metrics):
    for index, name, label in [(0, "time", "Время, с"), (2, "speedup", "Ускорение, раз"),
                               (3, "efficiency", "Эффективность, %")]:
        fig, ax = plt.subplots(figsize=(7.8, 4), layout="constrained")
        data = [metrics["main", p][index] for p in sizes]
        sd = [metrics["main", p][1] for p in sizes] if index == 0 else None
        ax.errorbar(sizes, data, yerr=sd, color="#126C76", marker="o",
                    capsize=4, linewidth=2)
        ax.axhline(data[0], color="#AD451A", linestyle="--", label="Последовательная версия")
        ax.set_xticks(sizes)
        ax.set_xlabel("Число процессов")
        ax.set_ylabel(label)
        ax.set_ylim(0, max(data)*1.24)
        for i, (p, v) in enumerate(zip(sizes, data)):
            top = v + sd[i] if index == 0 else v
            ax.annotate(f"{v:.2f}", (p, top), xytext=(0, 8), textcoords="offset points",
                        ha="center", bbox=dict(facecolor="white", edgecolor="none", pad=0.6))
        ax.legend(loc="upper center", frameon=False)
        save(fig, ax, name)
    values = np.load(out / "main.npy")
    x = np.linspace(0, 1, values.shape[1])
    fig, ax = plt.subplots(figsize=(8, 4.3), layout="constrained")
    for i, color, style in zip([0, 5, 10, 20], ["#627185", "#CE6415", "#087E74", "#482E91"],
                               ["--", "-.", ":", "-"]):
        ax.plot(x, values[i], style, color=color, label=f"t = {i/10:g}", linewidth=2)
    ax.set_xlabel("Координата x")
    ax.set_ylabel("Значение u(x, t)")
    ax.legend(loc="upper left", ncol=2, frameon=False)
    save(fig, ax, "solution")


if __name__ == "__main__":
    plots(tables())
