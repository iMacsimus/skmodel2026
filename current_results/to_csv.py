#!/usr/bin/env python3
import csv
import sys

def parse_results(input_path, output_path):
    # Имена колонок в том порядке, в котором они идут в файле
    fields = [
        "Nitems", "L", "Check error", "Threads",
        "Precision", "Max error", "Total time"
    ]

    # Сюда будем собирать строки
    rows = []
    current = {}

    with open(input_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue

            # Разделяем по первому двоеточию
            if ":" not in line:
                continue
            key, value = line.split(":", 1)
            key = key.strip()
            value = value.strip()

            # Если встретили новую запись Nitems — сохраняем предыдущую
            if key == "Nitems" and current:
                rows.append(current)
                current = {}

            current[key] = value

    # Не забыть последнюю запись
    if current:
        rows.append(current)

    # Записываем CSV
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            # На случай, если в каком-то блоке не хватает поля
            writer.writerow({k: row.get(k, "") for k in fields})

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(f"Usage: {sys.argv[0]} <input.txt> [output.csv]")
        sys.exit(1)

    input_file = sys.argv[1]
    output_file = sys.argv[2] if len(sys.argv) > 2 else "results.csv"

    parse_results(input_file, output_file)
    print(f"Done: {output_file}")