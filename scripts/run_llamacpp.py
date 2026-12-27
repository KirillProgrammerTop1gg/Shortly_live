"""Run GGUF models through a local llama.cpp server, with layers in RAM if needed."""

from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from gpu_monitor import require_idle_gpu
from run_common import read_jsonl, run_prompts, select_prompts


def request_json(url: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
    data = None if payload is None else json.dumps(payload).encode()
    request = urllib.request.Request(url, data, {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=900) as response:
        return json.load(response)


def chat_payload(prompt: str, max_new_tokens: int, thinking: bool = True) -> dict[str, Any]:
    """Build a greedy request without prompt caching.

    Variants of one example share a prefix, so a cache would make later methods look
    faster than they are. thinking=False turns off the hidden reasoning of Qwen3 and later,
    which would use up the answer limit.
    """
    return {
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "top_k": 1,
        "seed": 42,
        "max_tokens": max_new_tokens,
        "cache_prompt": False,
        **({} if thinking else {"chat_template_kwargs": {"enable_thinking": False}}),
    }


def server_environment(server: Path) -> dict[str, str]:
    """Let the server find the CUDA libraries unpacked next to its own directory."""
    folders = {str(path.parent.resolve()) for path in server.resolve().parents[1].glob("*/libcudart*")}
    current = os.environ.get("LD_LIBRARY_PATH")
    return {**os.environ, "LD_LIBRARY_PATH": ":".join([*sorted(folders), *filter(None, [current])])}


def require_gpu_device(server: Path, environment: dict[str, str]) -> None:
    """Fail when llama.cpp sees no GPU, because it would silently run on the CPU."""
    result = subprocess.run(
        [str(server), "--list-devices"], env=environment, capture_output=True, text=True,
        timeout=60, check=True,
    )
    if "CUDA" not in result.stdout + result.stderr:
        raise RuntimeError(f"llama.cpp found no CUDA device: {result.stdout.strip()}")


def start_server(
    command: list[str], environment: dict[str, str], url: str, log: Any, timeout: float = 300
) -> subprocess.Popen:
    """Start llama-server and wait until the model is loaded."""
    process = subprocess.Popen(command, env=environment, stdout=log, stderr=subprocess.STDOUT)
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"llama-server exited with code {process.returncode}; see {log.name}")
        try:
            request_json(f"{url}/health")
            return process
        except (urllib.error.URLError, ConnectionError, TimeoutError):
            time.sleep(0.5)
    process.terminate()
    raise RuntimeError(f"llama-server did not become ready; see {log.name}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", type=Path, required=True, help="Path to llama-server.")
    parser.add_argument("--model", type=Path, required=True, help="GGUF file (first shard).")
    parser.add_argument("--prompts", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gpu-layers", type=int, default=99, help="Layers on the GPU.")
    parser.add_argument("--context-size", type=int, default=10240)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--split", choices=("dev", "test"))
    parser.add_argument("--methods", nargs="+")
    parser.add_argument("--language", choices=("uk", "en"))
    parser.add_argument("--no-thinking", action="store_true", help="For Qwen3 and later.")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--resources", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    prompts = select_prompts(
        [row for path in args.prompts for row in read_jsonl(path)],
        args.split, args.methods, args.limit, args.language,
    )
    idle_watts = require_idle_gpu() if args.resources else None
    environment = server_environment(args.server)
    if args.gpu_layers > 0:
        require_gpu_device(args.server, environment)
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    command = [
        str(args.server), "--model", str(args.model), "--host", "127.0.0.1",
        "--port", str(port), "--ctx-size", str(args.context_size), "--parallel", "1",
        "--n-gpu-layers", str(args.gpu_layers),
    ]
    with tempfile.NamedTemporaryFile("w", suffix="-llama.log", delete=False) as log:
        process = start_server(command, environment, url, log)
        try:
            def answer(prompt: str, _: dict[str, Any]) -> tuple[str, int, int]:
                reply = request_json(
                    f"{url}/v1/chat/completions", chat_payload(prompt, args.max_new_tokens, not args.no_thinking),
                )
                usage = reply["usage"]
                return (
                    reply["choices"][0]["message"]["content"].strip(),
                    usage["prompt_tokens"],
                    usage["completion_tokens"],
                )

            count = run_prompts(
                prompts, answer, args.output,
                {
                    "model": args.model.name,
                    "engine": "llama.cpp",
                    "quantization": "gguf-q4_k_m",
                    "gpu_layers": args.gpu_layers,
                    **({"thinking": False} if args.no_thinking else {}),
                },
                args.max_new_tokens,
                resume=args.resume, repeats=args.repeats, precise_energy=args.resources,
                idle_watts=idle_watts, process_id=process.pid,
            )
        finally:
            process.terminate()
            process.wait(timeout=30)
    print(f"Wrote {count} rows to {args.output}")


if __name__ == "__main__":
    main()
