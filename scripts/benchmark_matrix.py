#!/usr/bin/env python3
"""Run deterministic JXAI benchmark cases across OpenMP thread counts."""
import argparse
import hashlib
import json
import os
import platform
import subprocess
import tempfile
from datetime import datetime, timezone
from pathlib import Path


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_thread_counts(value):
    try:
        counts = [int(part.strip()) for part in value.split(",")]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("thread counts must be comma-separated integers") from exc
    if not counts or any(count < 1 or count > 256 for count in counts):
        raise argparse.ArgumentTypeError("thread counts must be integers in [1, 256]")
    if len(set(counts)) != len(counts):
        raise argparse.ArgumentTypeError("thread counts must not contain duplicates")
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", type=Path, default=Path("build/moe_engine"))
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("benchmark-results/latest.json"))
    parser.add_argument("--threads", type=parse_thread_counts, default=[1, 2, 4],
                        help="comma-separated OpenMP thread counts")
    parser.add_argument("--tokens", type=int, default=64)
    parser.add_argument("--prompt", default="What is 2 + 2? Give a concise answer.")
    args = parser.parse_args()
    engine = args.engine.resolve()
    model = args.model.resolve()
    if not engine.is_file() or not model.is_file():
        parser.error("engine binary and model file must exist")
    if args.tokens < 1 or args.tokens > 16384:
        parser.error("tokens must be in [1, 16384]")

    runs = []
    with tempfile.TemporaryDirectory(prefix="jxai-bench-") as directory:
        for threads in args.threads:
            report = Path(directory) / f"threads-{threads}.json"
            env = os.environ.copy()
            env["OMP_NUM_THREADS"] = str(threads)
            subprocess.run([
                str(engine), "bench", "--model", str(model), "--prompt", args.prompt,
                "--tokens", str(args.tokens), "--json", str(report)
            ], check=True, env=env)
            with report.open(encoding="utf-8") as source:
                run = json.load(source)
            if run["generated_tokens"] < 1 or run["decode_ms"] <= 0:
                raise RuntimeError(f"incomplete generation at OMP_NUM_THREADS={threads}")
            token_ids = run.get("output_token_ids")
            if not isinstance(token_ids, list) or len(token_ids) != run["generated_tokens"]:
                raise RuntimeError(f"incomplete generated token IDs at OMP_NUM_THREADS={threads}")
            runs.append(run)

    token_sequences = {tuple(run["output_token_ids"]) for run in runs}
    if len(token_sequences) != 1:
        raise RuntimeError("deterministic token sequences differed across thread counts")
    artifact = {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "host": {"platform": platform.platform(), "python": platform.python_version()},
        "model": {"path": str(model), "sha256": sha256_file(model), "bytes": model.stat().st_size},
        "engine": str(engine),
        "runs": runs,
        "output_consistent": True,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(artifact, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(runs)} benchmark runs to {args.output}")
    for run in runs:
        print(f"OMP_NUM_THREADS={run['threads']}: prefill {run['prefill_tok_s']:.2f} tok/s, "
              f"decode {run['decode_tok_s']:.2f} tok/s, peak RSS {run['peak_rss_bytes']} bytes")


if __name__ == "__main__":
    main()
