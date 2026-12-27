"""Download the models used in the project from the Hugging Face Hub into models/."""

from __future__ import annotations

import argparse
from pathlib import Path

from huggingface_hub import snapshot_download

# name: (repository, local folder, files); the folders are the ones demo.py expects.
MODELS = {
    "translator": ("Helsinki-NLP/opus-mt-tc-big-zle-en", "opus-mt-tc-big-zle-en", None),
    "llmlingua-2": ("microsoft/llmlingua-2-xlm-roberta-large-meetingbank", "llmlingua-2", None),
    "Qwen2.5 14B": ("Qwen/Qwen2.5-14B-Instruct-GGUF", "gguf-14b", "*q4_k_m*"),
    "Qwen2.5 7B": ("Qwen/Qwen2.5-7B-Instruct-GGUF", "gguf-7b", "*q4_k_m*"),
    "Qwen3.5 9B": ("unsloth/Qwen3.5-9B-GGUF", "gguf-qwen3.5", "*-Q4_K_M.gguf"),
    "Qwen3.5 4B": ("unsloth/Qwen3.5-4B-GGUF", "gguf-qwen3.5", "*-Q4_K_M.gguf"),
    "Qwen3.5 2B": ("unsloth/Qwen3.5-2B-GGUF", "gguf-qwen3.5", "*-Q4_K_M.gguf"),
    "Gemma 3 4B": ("ggml-org/gemma-3-4b-it-GGUF", "gguf-gemma3-4b", "*-Q4_K_M.gguf"),
    "Gemma 4 E4B": ("unsloth/gemma-4-E4B-it-GGUF", "gguf-gemma4-e4b", "*-Q4_K_M.gguf"),
    "Llama 3.2 3B": ("unsloth/Llama-3.2-3B-Instruct-GGUF", "gguf-llama3.2-3b", "*-Q4_K_M.gguf"),
    "Phi-3.5 Mini": ("bartowski/Phi-3.5-mini-instruct-GGUF", "gguf-phi3.5-mini",
                     "*-Q4_K_M.gguf"),
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="*", metavar="NAME",
                        help=f"Default: translator and Qwen3.5 9B. Known: {', '.join(MODELS)}.")
    parser.add_argument("--output", type=Path, default=Path("models"))
    args = parser.parse_args()
    for name in args.names or ["translator", "Qwen3.5 9B"]:
        if name not in MODELS:
            parser.error(f"unknown model: {name}")
        repository, folder, files = MODELS[name]
        print(f"{name}: {repository}")
        snapshot_download(repository, local_dir=args.output / folder, allow_patterns=files)


if __name__ == "__main__":
    main()
