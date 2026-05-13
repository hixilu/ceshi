from __future__ import annotations

import csv
import re
from pathlib import Path

import requests


CVRPLIB_BASE_URL = "https://galgos.inf.puc-rio.br/cvrplib/index.php/en"
BENCHMARK_DIR = Path("data/benchmarks")
SOLUTION_DIR = BENCHMARK_DIR / "solutions"
BEST_KNOWN_PATH = BENCHMARK_DIR / "best_known.csv"

DEFAULT_INSTANCES = (
    "A-n32-k5",
    "A-n33-k5",
    "A-n34-k5",
    "A-n36-k5",
    "A-n39-k5",
    "A-n45-k6",
    "A-n53-k7",
    "A-n60-k9",
    "A-n80-k10",
    "B-n31-k5",
    "B-n34-k5",
    "B-n39-k5",
    "B-n45-k5",
    "B-n50-k7",
    "B-n57-k7",
    "B-n68-k9",
    "B-n78-k10",
    "E-n22-k4",
    "E-n30-k3",
    "E-n51-k5",
    "E-n76-k7",
    "P-n16-k8",
    "P-n19-k2",
    "P-n20-k2",
    "P-n45-k5",
    "P-n76-k4",
    "X-n101-k25",
)


def main() -> None:
    BENCHMARK_DIR.mkdir(parents=True, exist_ok=True)
    SOLUTION_DIR.mkdir(parents=True, exist_ok=True)

    id_by_name = fetch_instance_id_map()
    existing_references = read_best_known()
    downloaded: list[tuple[str, float, str]] = []

    for name in DEFAULT_INSTANCES:
        instance_id = id_by_name.get(name)
        if instance_id is None:
            raise RuntimeError(f"Could not find CVRPLIB id for instance {name}.")

        instance_text = fetch_text(f"{CVRPLIB_BASE_URL}/download/instance/{instance_id}")
        solution_text = fetch_text(f"{CVRPLIB_BASE_URL}/download/instanceSolution/{instance_id}")
        cost = parse_solution_cost(solution_text)

        (BENCHMARK_DIR / f"{name}.vrp").write_text(instance_text, encoding="utf-8", newline="\n")
        (SOLUTION_DIR / f"{name}.sol").write_text(solution_text, encoding="utf-8", newline="\n")
        downloaded.append((name, cost, "CVRPLIB official BKS solution"))
        print(f"downloaded {name:<12} id={instance_id:<4} cost={cost:g}")

    merged = existing_references | {name: (cost, reference) for name, cost, reference in downloaded}
    write_best_known(merged)
    print(f"updated {BEST_KNOWN_PATH} with {len(downloaded)} CVRPLIB rows")


def fetch_instance_id_map() -> dict[str, int]:
    html = fetch_text(f"{CVRPLIB_BASE_URL}/plots/4")
    id_by_name: dict[str, int] = {}
    pattern = re.compile(r'<option[^>]*value="/cvrplib/index\.php/en/plots/(\d+)"[^>]*>\s*([^<]+?)\s*</option>', re.DOTALL)
    for match in pattern.finditer(html):
        instance_id = int(match.group(1))
        name = match.group(2).strip()
        id_by_name[name] = instance_id
    if not id_by_name:
        raise RuntimeError("Could not parse CVRPLIB instance id map from plots page.")
    return id_by_name


def fetch_text(url: str) -> str:
    response = requests.get(url, timeout=60)
    response.raise_for_status()
    return response.text.replace("\r\n", "\n").replace("\r", "\n")


def parse_solution_cost(solution_text: str) -> float:
    for line in solution_text.splitlines():
        match = re.match(r"\s*Cost\s*(?::|=)?\s*([0-9]+(?:\.[0-9]+)?)\s*$", line, flags=re.IGNORECASE)
        if match:
            return float(match.group(1))
    raise RuntimeError("Could not parse Cost line from solution text.")


def read_best_known() -> dict[str, tuple[float, str]]:
    if not BEST_KNOWN_PATH.exists():
        return {}
    rows: dict[str, tuple[float, str]] = {}
    with BEST_KNOWN_PATH.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for raw in reader:
            name = raw.get("benchmark_name", "").strip()
            objective = raw.get("objective", "").strip()
            if not name or not objective:
                continue
            rows[name] = (float(objective), raw.get("reference", "").strip())
    return rows


def write_best_known(rows: dict[str, tuple[float, str]]) -> None:
    with BEST_KNOWN_PATH.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["benchmark_name", "objective", "reference"])
        writer.writeheader()
        for name in sorted(rows):
            objective, reference = rows[name]
            writer.writerow(
                {
                    "benchmark_name": name,
                    "objective": f"{objective:g}",
                    "reference": reference,
                }
            )


if __name__ == "__main__":
    main()
