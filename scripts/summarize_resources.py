"""Print time and net GPU energy per method, with the compressor's own cost added."""

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def mean_by_id(rows, value):
    """Average the repeats of each example."""
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["id"]].append(value(row))
    return {key: statistics.mean(values) for key, values in grouped.items()}


def compressor_names(method):
    """Translation is reported twice, because the translator can run on the CPU or the GPU."""
    if method == "baseline":
        return []
    if method.startswith("translate_mt"):
        return ["translate_mt_cpu", "translate_mt_cuda"]
    return [method]


def summarize(rows, compressors):
    """Rows of one model and task group -> one line per method and compressor device."""
    methods = defaultdict(list)
    for row in rows:
        methods[row["method"]].append(row)
    result, base = [], None
    for method in sorted(methods, key=lambda name: name != "baseline"):
        runs = methods[method]
        seconds = mean_by_id(runs, lambda row: row["answer_seconds"])
        joules = mean_by_id(runs, lambda row: row["answer_gpu"]["gpu_energy_net_joules"])
        if base is None:
            base = (seconds.keys(), statistics.mean(seconds.values()), statistics.mean(joules.values()))
        if seconds.keys() != base[0]:
            raise ValueError(f"{method} has other examples than the baseline")
        for name in compressor_names(method) or [None]:
            extra = compressors.get(name, [])
            extra_seconds = mean_by_id(extra, lambda row: row["seconds"])
            extra_joules = mean_by_id(extra, lambda row: row["gpu_energy_net_joules"] or 0)
            total_seconds = statistics.mean(seconds[key] + (extra_seconds[key] if name else 0) for key in seconds)
            total_joules = statistics.mean(joules[key] + (extra_joules[key] if name else 0) for key in joules)
            result.append(
                {
                    "method": method,
                    "compressor": name or "-",
                    "input": statistics.mean(row["input_tokens"] for row in runs),
                    "output": statistics.mean(row["output_tokens"] for row in runs),
                    "seconds": total_seconds,
                    "compression_seconds": statistics.mean(extra_seconds.values()) if name else 0,
                    "seconds_ratio": total_seconds / base[1],
                    "joules": total_joules,
                    "joules_ratio": total_joules / base[2],
                }
            )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resources", type=Path, default=Path("results/resources"))
    args = parser.parse_args()

    compressors = defaultdict(lambda: defaultdict(list))
    for row in read_jsonl(args.resources / "compressors.jsonl"):
        compressors[row["group"]][row["method"]].append(row)
    for path in sorted(args.resources.glob("*/*.jsonl")):
        if path.parent.name == "sample":
            continue
        print(f"\n{path.parent.name} {path.stem}")
        for line in summarize(read_jsonl(path), compressors[path.stem]):
            print(
                f"{line['method']:24} {line['compressor']:18} in {line['input']:6.0f} out {line['output']:4.0f}"
                f"  {line['seconds']:7.3f} s ({line['seconds_ratio']:5.2f})  {line['joules']:7.1f} J ({line['joules_ratio']:4.2f})"
            )


if __name__ == "__main__":
    main()
