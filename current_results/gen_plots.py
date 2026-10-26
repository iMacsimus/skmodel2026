#!/usr/bin/env python3
import os
import sys
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Принудительно используем фоновый режим без GUI
import matplotlib.pyplot as plt

def clean_numeric(series):
    return pd.to_numeric(
        series.astype(str).str.extract(r"([-+]?[0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?)")[0]
    )

def save_plot(fig, filename):
    try:
        fig.tight_layout()
        fig.savefig(filename, dpi=150)
        plt.close(fig)
        print(f"  [OK] Сохранен: {filename} (размер: {os.path.getsize(filename)} байт)")
    except Exception as e:
        print(f"  [ERROR] Не удалось сохранить {filename}: {e}")

def main(csv_path):
    if not os.path.exists(csv_path):
        print(f"Файл {csv_path} не найден!")
        return

    print(f"Читаем {csv_path}...")
    df = pd.read_csv(csv_path)

    # Очистка и приведение типов
    df["Nitems"] = pd.to_numeric(df["Nitems"], errors="coerce")
    df["Threads"] = pd.to_numeric(df["Threads"], errors="coerce")
    df["Max error"] = clean_numeric(df["Max error"])
    df["Total time"] = clean_numeric(df["Total time"])
    df["L"] = df["L"].astype(str).str.strip()

    unique_L = sorted(df["L"].unique(), key=lambda x: float(x))
    print(f"Найдены уникальные L: {unique_L}")

    for L_val in unique_L:
        print(f"\n--- Обработка L = {L_val} ---")
        sub = df[df["L"] == L_val].copy()
        grids = sorted(sub["Nitems"].unique())
        Ltag = L_val.replace(".", "_")

        # 1) Ошибка от сетки
        err_by_grid = sub.groupby("Nitems")["Max error"].mean().reset_index()
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(err_by_grid["Nitems"], err_by_grid["Max error"], marker="o", color="blue")
        ax.set_xlabel("Grid resolution (Nitems)")
        ax.set_ylabel("Max error")
        ax.set_title(f"Max error vs grid (L = {L_val})")
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.grid(True, which="both", ls="--", alpha=0.5)
        save_plot(fig, f"error_vs_grid_L{Ltag}.png")

        # 2) Время от потоков
        fig, ax = plt.subplots(figsize=(7, 5))
        for grid in grids:
            g = sub[sub["Nitems"] == grid]
            tb = g.groupby("Threads")["Total time"].mean().reset_index()
            ax.plot(tb["Threads"], tb["Total time"], marker="o", label=f"Nitems={grid}")
        ax.set_xlabel("Threads")
        ax.set_ylabel("Total time (s)")
        ax.set_title(f"Time vs threads (L = {L_val})")
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.grid(True, which="both", ls="--", alpha=0.5)
        ax.legend(title="Grid")
        save_plot(fig, f"time_vs_threads_L{Ltag}.png")

        # 3) Ошибка от потоков
        fig, ax = plt.subplots(figsize=(7, 5))
        has_data = False
        for grid in grids:
            g = sub[sub["Nitems"] == grid]
            eb = g.groupby("Threads")["Max error"].mean().reset_index()
            
            print(f"  Nitems={grid}: потоков={len(eb)}, ошибки={eb['Max error'].tolist()}")
            
            if len(eb) > 0:
                ax.plot(eb["Threads"], eb["Max error"],
                        marker="o", markersize=6, linewidth=1.5,
                        label=f"Nitems={grid}")
                has_data = True

        if has_data:
            ax.set_xlabel("Threads")
            ax.set_ylabel("Max error")
            ax.set_title(f"Max error vs threads (L = {L_val})")
            ax.set_xscale("log", base=2)
            ax.set_yscale("log")
            ax.grid(True, which="both", ls="--", alpha=0.5)
            ax.legend(title="Grid")
            save_plot(fig, f"error_vs_threads_L{Ltag}.png")
        else:
            plt.close(fig)
            print(f"  [WARNING] Нет данных для построения error_vs_threads для L={L_val}")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(f"Использование: python3 {sys.argv[0]} <results.csv>")
        sys.exit(1)
    main(sys.argv[1])