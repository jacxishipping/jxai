import argparse
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.benchmark_matrix import main, parse_thread_counts


class BenchmarkMatrixArgumentTests(unittest.TestCase):
    def test_parses_thread_counts(self):
        self.assertEqual(parse_thread_counts("1, 2,4"), [1, 2, 4])

    def test_rejects_invalid_thread_counts(self):
        for value in ("", "1,x", "0", "257", "1,1"):
            with self.subTest(value=value):
                with self.assertRaises(argparse.ArgumentTypeError):
                    parse_thread_counts(value)

    def test_main_runs_requested_matrix_and_writes_artifact(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            engine = root / "moe_engine"
            model = root / "model.gguf"
            output = root / "results.json"
            engine.touch()
            model.write_bytes(b"model fixture")
            observed_threads = []

            def fake_run(command, check, env):
                self.assertTrue(check)
                threads = int(env["OMP_NUM_THREADS"])
                observed_threads.append(threads)
                report = Path(command[command.index("--json") + 1])
                report.write_text(json.dumps({
                    "threads": threads,
                    "generated_tokens": 2,
                    "decode_ms": 5.0,
                    "prefill_tok_s": 10.0,
                    "decode_tok_s": 20.0,
                    "peak_rss_bytes": 100,
                    "output_token_ids": [42, 43],
                    "output": "same output",
                }), encoding="utf-8")

            argv = [
                "benchmark_matrix.py", "--engine", str(engine), "--model", str(model),
                "--output", str(output), "--threads", "1,3",
            ]
            with patch.object(sys, "argv", argv), \
                    patch("scripts.benchmark_matrix.platform.platform", return_value="test-host"), \
                    patch("scripts.benchmark_matrix.subprocess.run", side_effect=fake_run):
                main()

            self.assertEqual(observed_threads, [1, 3])
            artifact = json.loads(output.read_text(encoding="utf-8"))
            self.assertTrue(artifact["output_consistent"])
            self.assertEqual([run["threads"] for run in artifact["runs"]], [1, 3])
            self.assertEqual(artifact["model"]["bytes"], len(b"model fixture"))

    def test_main_rejects_different_tokens_when_decoded_text_is_empty(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            engine = root / "moe_engine"
            model = root / "model.gguf"
            engine.touch()
            model.write_bytes(b"model fixture")

            def fake_run(command, check, env):
                del check
                threads = int(env["OMP_NUM_THREADS"])
                report = Path(command[command.index("--json") + 1])
                report.write_text(json.dumps({
                    "threads": threads,
                    "generated_tokens": 1,
                    "decode_ms": 1.0,
                    "output_token_ids": [threads],
                    "output": "",
                }), encoding="utf-8")

            argv = ["benchmark_matrix.py", "--engine", str(engine), "--model", str(model),
                    "--output", str(root / "results.json"), "--threads", "1,2"]
            with patch.object(sys, "argv", argv), \
                    patch("scripts.benchmark_matrix.platform.platform", return_value="test-host"), \
                    patch("scripts.benchmark_matrix.subprocess.run", side_effect=fake_run):
                with self.assertRaisesRegex(RuntimeError, "token sequences differed"):
                    main()


if __name__ == "__main__":
    unittest.main()
