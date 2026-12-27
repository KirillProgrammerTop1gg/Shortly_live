"""Run the experiment pipeline: prompts, model answers and the check by the local judge.

Prompts are built once and shared by all models, so every model answers identical text.
Finished prompt files and rows are kept, so an interrupted run continues where it stopped.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "scripts"
DATA = ROOT / "data/processed"
RULES, LLMLINGUA, TRANSLATE = "rules", "llmlingua", "translate"
LEMMAS = "lemmas"


@dataclass(frozen=True)
class Dataset:
    kind: str
    parts: tuple[str, ...]
    max_new_tokens: int


DATASETS = {
    "long-qa": Dataset("squad", (RULES, LEMMAS, LLMLINGUA, TRANSLATE), 64),
    "real-long-qa": Dataset("squad", (RULES, LEMMAS, LLMLINGUA, TRANSLATE), 64),
    "native-qa": Dataset("squad", (RULES, LEMMAS, LLMLINGUA, TRANSLATE, "control"), 64),
    "long-extraction": Dataset("extraction", (RULES, LLMLINGUA, TRANSLATE), 512),
    "constraint-extraction": Dataset("extraction", (RULES, LEMMAS, LLMLINGUA, TRANSLATE), 512),
    "decision-rules": Dataset("extraction", (RULES, LLMLINGUA, TRANSLATE), 128),
    **{
        f"{domain}-tasks": Dataset("extraction", (RULES, LEMMAS, LLMLINGUA, TRANSLATE), 768)
        for domain in ("logic", "math", "abstract", "code")
    },
}


def run(script: str, *arguments: object) -> None:
    command = [sys.executable, str(SCRIPTS / script), *map(str, arguments)]
    print("\n$", " ".join(command[1:]), flush=True)
    subprocess.run(command, check=True)


def build_part(name: str, part: str, output: Path, args: argparse.Namespace) -> None:
    """Build one prompt file for a dataset."""
    limit = ("--limit", args.limit) if args.limit else ()
    if part == "control":
        run("prepare_native_qa.py", "--control-from", output.with_name(f"{RULES}.jsonl"),
            "--control-output", output)
        return
    common = ("--dataset", DATA / f"{name}.jsonl", "--type", DATASETS[name].kind,
              "--output", output, "--tokenizer-model", args.tokenizer_model)
    if part == RULES:
        run("prepare_prompts.py", *common, "--budgets", 75, 50, 25)
    elif part == LEMMAS:
        run("prepare_prompts.py", *common, "--budgets", 50, "--lemmas")
    elif part == LLMLINGUA:
        run("llmlingua_compress.py", *common, *limit)
    else:
        run("translate_prompts.py", *common, "--mt-model", args.mt_model,
            "--dictionary", DATA / "uk-en-dictionary.json",
            "--device", args.mt_device, *limit)


def answer(model: str, name: str, prompts: list[Path], output: Path,
           args: argparse.Namespace) -> None:
    """Answer every prompt of one dataset with one model."""
    common = ["--model", model, "--prompts", *prompts, "--output", output,
              "--max-new-tokens", DATASETS[name].max_new_tokens, "--resume"]
    for flag, value in (("--split", args.split), ("--limit", args.limit)):
        if value:
            common += [flag, value]
    if args.methods:
        common += ["--methods", *args.methods]
    if args.resources:
        common += ["--resources", "--repeats", 3]
    if args.language:
        common += ["--language", args.language]
    if args.no_thinking:
        common.append("--no-thinking")
    run("run_llamacpp.py", *common, "--server", args.llama_server,
        "--gpu-layers", args.gpu_layers)


def model_label(model: str) -> str:
    # Split GGUF files end in "-00001-of-00003".
    return re.sub(r"-\d{5}-of-\d{5}$", "", Path(model).name.removesuffix(".gguf"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", required=True,
                        help="GGUF files (first shard).")
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    parser.add_argument("--stages", nargs="+", choices=("prompts", "runs", "judge"),
                        default=["prompts", "runs"], help="judge scores with the local model.")
    parser.add_argument("--parts", nargs="+", help="Only build these prompt parts, such as "
                        "translate, so CPU and GPU parts can be built at the same time.")
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--split", choices=("dev", "test"))
    parser.add_argument("--limit", type=int, help="Examples per dataset.")
    parser.add_argument("--methods", nargs="+")
    parser.add_argument("--language", choices=("uk", "en"))
    parser.add_argument("--no-thinking", action="store_true", help="For Qwen3 and later.")
    parser.add_argument("--resources", action="store_true",
                        help="Measure time and energy: idle GPU required, three repeats.")
    parser.add_argument("--gpu-layers", type=int, default=99)
    parser.add_argument("--judge-gpu-layers", type=int, default=40)
    parser.add_argument("--llama-server", type=Path,
                        default=ROOT / "models/llama.cpp/llama-b13665/llama-server")
    parser.add_argument("--tokenizer-model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--mt-model", default="models/opus-mt-tc-big-zle-en")
    parser.add_argument("--mt-device", default="cpu")
    parser.add_argument("--judge-model", type=Path,
                        default=ROOT / "models/gguf-14b/"
                        "qwen2.5-14b-instruct-q4_k_m-00001-of-00003.gguf")
    args = parser.parse_args()

    runs_name = "resources" if args.resources else "runs"
    for name in args.datasets:
        if not (DATA / f"{name}.jsonl").exists():
            print(f"Skipping {name}: the dataset does not exist yet")
            continue
        paths = {part: args.results / "prompts" / name / f"{part}.jsonl"
                 for part in DATASETS[name].parts}
        if "prompts" in args.stages:
            for part, path in paths.items():
                if not path.exists() and (not args.parts or part in args.parts):
                    build_part(name, part, path, args)
        judgements = args.results / "judgements" / f"{name}.jsonl"
        outputs = [
            args.results / runs_name / model_label(model) / f"{name}.jsonl"
            for model in args.models
        ]
        if "runs" in args.stages:
            missing = [path for path in paths.values() if not path.exists()]
            if missing:
                raise SystemExit(f"Missing prompts, run the prompts stage first: {missing}")
            for model, output in zip(args.models, outputs, strict=True):
                answer(model, name, list(paths.values()), output, args)
        if "judge" in args.stages and DATASETS[name].kind == "squad":
            run("judge_answers.py", "--dataset", DATA / f"{name}.jsonl", "--runs", *outputs,
                "--output", judgements, "--server", args.llama_server,
                "--model", args.judge_model, "--gpu-layers", args.judge_gpu_layers)


if __name__ == "__main__":
    main()
