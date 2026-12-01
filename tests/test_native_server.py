import concurrent.futures
import hashlib
import http.client
import json
import os
from pathlib import Path
import socket
import struct
import subprocess
import tempfile
import threading
import time
import unittest


ROOT = Path(__file__).resolve().parents[1]
ENGINE = next((path for path in (
    Path(os.environ.get("MOE_ENGINE_BIN", "__not_configured__")),
    ROOT / "build" / "Release" / "moe_engine.exe",
    ROOT / "build" / "moe_engine.exe",
    ROOT / "build" / "moe_engine",
) if path.is_file()), None)
if ENGINE is None and os.environ.get("MOE_REQUIRE_NATIVE_TESTS") == "1":
    raise RuntimeError("Build moe_engine or set MOE_ENGINE_BIN before running native tests.")


class IsolatedServer:
    def __init__(self, key="", allowed_origins="", config=None, public_name="public"):
        artifacts = ROOT / "build" / "native-server-tests"
        artifacts.mkdir(parents=True, exist_ok=True)
        self.work = Path(tempfile.mkdtemp(prefix="run-", dir=artifacts))
        self.public = self.work / public_name
        self.public.mkdir()
        (self.public / "index.html").write_text("native-server-test", encoding="utf-8")
        self.env = dict(os.environ, MOE_API_KEY=key, MOE_CORS_ORIGINS=allowed_origins,
                        OMP_NUM_THREADS="2", MODEL_MIRROR="")
        (self.work / "moe_config.json").write_text(json.dumps({
            "api_key": key, "cors_origins": allowed_origins, **(config or {}),
        }), encoding="utf-8")
        with (self.work / "forge.log").open("wb") as log:
            subprocess.run([str(ENGINE.resolve()), "forge", "--out", "model.gguf"],
                           cwd=self.work, env=self.env, stdout=log,
                           stderr=subprocess.STDOUT, check=True, timeout=30)
        (self.work / "replacement.gguf").write_bytes((self.work / "model.gguf").read_bytes())
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            self.port = listener.getsockname()[1]
        self.log = (self.work / "server.log").open("wb")
        self.process = subprocess.Popen([
            str(ENGINE.resolve()), "serve", "--backend", "cpu", "--model", "model.gguf",
            "--host", "127.0.0.1", "--port", str(self.port), "--web-dir", str(self.public),
        ], cwd=self.work, env=self.env, stdout=self.log, stderr=subprocess.STDOUT,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
        try:
            deadline = time.monotonic() + 30
            while time.monotonic() < deadline:
                try:
                    if self.request("GET", "/health")[0] == 200:
                        return
                except OSError:
                    pass
                if self.process.poll() is not None:
                    break
                time.sleep(0.05)
            raise RuntimeError(f"Engine startup failed. See {self.work / 'server.log'}")
        except BaseException:
            self.close()
            raise

    def request(self, method, path, body=None, headers=None):
        supplied = dict(headers or {})
        if isinstance(body, dict):
            body = json.dumps(body).encode("utf-8")
            supplied.setdefault("Content-Type", "application/json")
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=60)
        try:
            connection.request(method, path, body=body, headers=supplied)
            response = connection.getresponse()
            payload = response.read().decode("utf-8")
            try:
                payload = json.loads(payload)
            except json.JSONDecodeError:
                pass
            return response.status, payload, dict(response.getheaders())
        finally:
            connection.close()

    def raw_status(self, headers):
        with socket.create_connection(("127.0.0.1", self.port), timeout=10) as connection:
            connection.sendall(headers.encode("ascii"))
            data = connection.recv(4096)
            return int(data.split(b" ", 2)[1])

    def close(self):
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=10)
        self.log.close()


def create_safetensors_model(model_dir, shard_count=1):
    model_dir.mkdir(parents=True, exist_ok=True)
    config = {
        "model_type": "llama", "architectures": ["LlamaForCausalLM"],
        "hidden_size": 8, "intermediate_size": 16, "num_hidden_layers": 1,
        "num_attention_heads": 2, "num_key_value_heads": 2,
        "vocab_size": 4, "max_position_embeddings": 256,
        "rms_norm_eps": 1e-5, "bos_token_id": 0, "eos_token_id": 1,
        "tie_word_embeddings": False,
    }
    (model_dir / "config.json").write_text(json.dumps(config), encoding="utf-8")
    tokenizer = {
        "model": {"type": "BPE", "vocab": {"<s>": 0, "</s>": 1, "a": 2, "b": 3}, "merges": []},
        "added_tokens": [
            {"id": 0, "content": "<s>", "special": True},
            {"id": 1, "content": "</s>", "special": True},
        ],
    }
    (model_dir / "tokenizer.json").write_text(json.dumps(tokenizer), encoding="utf-8")
    tensors = {
        "model.embed_tokens.weight": (4, 8),
        "model.layers.0.input_layernorm.weight": (8,),
        "model.layers.0.self_attn.q_proj.weight": (8, 8),
        "model.layers.0.self_attn.k_proj.weight": (8, 8),
        "model.layers.0.self_attn.v_proj.weight": (8, 8),
        "model.layers.0.self_attn.o_proj.weight": (8, 8),
        "model.layers.0.post_attention_layernorm.weight": (8,),
        "model.layers.0.mlp.gate_proj.weight": (16, 8),
        "model.layers.0.mlp.up_proj.weight": (16, 8),
        "model.layers.0.mlp.down_proj.weight": (8, 16),
        "model.norm.weight": (8,),
        "lm_head.weight": (4, 8),
    }
    tensor_items = list(tensors.items())
    for shard_index in range(shard_count):
        shard_tensors = tensor_items[shard_index::shard_count]
        header = {}
        data = bytearray()
        for name, shape in shard_tensors:
            element_count = 1
            for dimension in shape:
                element_count *= dimension
            start = len(data)
            value = 1.0 if "norm" in name else 0.0
            data.extend(struct.pack("<" + "f" * element_count, *([value] * element_count)))
            header[name] = {"dtype": "F32", "shape": list(shape), "data_offsets": [start, len(data)]}
        header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
        header_bytes += b" " * (-len(header_bytes) % 8)
        if shard_count == 1:
            filename = "model.safetensors"
        else:
            filename = f"model-{shard_index + 1:05d}-of-{shard_count:05d}.safetensors"
        (model_dir / filename).write_bytes(struct.pack("<Q", len(header_bytes)) + header_bytes + data)


@unittest.skipUnless(ENGINE is not None, "Build the native engine to run API regression tests.")
class NativeServerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = IsolatedServer(allowed_origins="https://trusted.example")

    @classmethod
    def tearDownClass(cls):
        cls.server.close()

    def setUp(self):
        status, payload, _ = self.server.request("POST", "/v1/config", {
            "active_slots": 64, "max_context": 32768,
            "paged_attention_blocks": 2048, "kv_cache_memory_mb": 64, "cache_route_epsilon": 0,
        })
        self.assertEqual(status, 200, payload)
        self.assertEqual(self.server.request("POST", "/v1/models/load", {"model_path": "model.gguf"})[0], 200)

    def embedding(self, text):
        status, payload, _ = self.server.request("POST", "/v1/embeddings", {"input": text})
        self.assertEqual(status, 200, payload)
        return payload["data"][0]["embedding"]

    def chat(self, **options):
        return self.server.request("POST", "/v1/chat/completions", {
            "messages": [{"role": "user", "content": "MoE Architecture"}],
            "max_tokens": 1, "stream": False, "temperature": 0,
            "repetition_penalty": 1, "speculative": False, **options,
        })

    def test_model_tags_report_loaded_file_metadata(self):
        status, payload, _ = self.server.request("GET", "/api/tags")
        self.assertEqual(status, 200, payload)
        model_path = self.server.work / "model.gguf"
        model = payload["models"][0]
        self.assertEqual(model["size"], model_path.stat().st_size)
        self.assertEqual(model["digest"], "sha256:" + hashlib.sha256(model_path.read_bytes()).hexdigest())
        self.assertEqual(model["details"]["format"], "gguf")
        self.assertEqual(model["details"]["family"], "qwen2moe")
        self.assertRegex(model["details"]["parameter_size"], r"^\d+(?:\.\d+)?[KMBT]?$")
        self.assertEqual(model["details"]["quantization_level"], "unknown")
        self.assertNotEqual(model["digest"], "sha256:moe-engine-local")
        self.assertRegex(model["modified_at"], r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")

    def test_unicode_public_root_fallback_and_model_reload(self):
        isolated = IsolatedServer(public_name="public-\u6a21\u578b-\U0001f680")
        try:
            self.assertEqual(isolated.request("GET", "/")[1], "native-server-test")
            self.assertEqual(isolated.request("GET", "/client-side-route")[1], "native-server-test")
            model_name = "reload-\u6a21\u578b-\U0001f680.gguf"
            model_dir = isolated.work / "models"
            model_dir.mkdir()
            (model_dir / model_name).write_bytes((isolated.work / "model.gguf").read_bytes())
            status, catalog, _ = isolated.request("GET", "/v1/models")
            self.assertEqual(status, 200, catalog)
            self.assertTrue(any(item["path"].endswith(model_name) for item in catalog["data"]))
            relative_model_path = "models/" + model_name
            status, payload, _ = isolated.request(
                "POST", "/v1/models/load", {"model_path": relative_model_path})
            self.assertEqual(status, 200, payload)
            self.assertTrue(payload["model_path"].endswith(model_name))
            self.assertEqual(isolated.request("GET", "/health")[0], 200)
        finally:
            isolated.close()

    def test_safetensors_model_directories_and_shards_load(self):
        for shard_count in (1, 2):
            with self.subTest(shard_count=shard_count):
                model_dir = self.server.work / f"safetensors-{shard_count}"
                create_safetensors_model(model_dir, shard_count)
                status, payload, _ = self.server.request(
                    "POST", "/v1/models/load", {"model_path": model_dir.name})
                self.assertEqual(status, 200, payload)
                self.assertEqual(payload["architecture"], "llama")
                status, embedding, _ = self.server.request(
                    "POST", "/v1/embeddings", {"input": "a"})
                self.assertEqual(status, 200, embedding)
                self.assertEqual(len(embedding["data"][0]["embedding"]), 8)
                status, tags, _ = self.server.request("GET", "/api/tags")
                self.assertEqual(status, 200, tags)
                model = tags["models"][0]
                shard_paths = sorted(model_dir.glob("*.safetensors"))
                content = b"".join(path.read_bytes() for path in shard_paths)
                self.assertEqual(model["size"], len(content))
                self.assertEqual(model["digest"], "sha256:" + hashlib.sha256(content).hexdigest())
                self.assertEqual(model["details"]["format"], "safetensors")
                self.assertEqual(model["details"]["family"], "llama")
                self.assertRegex(model["details"]["parameter_size"], r"^\d+(?:\.\d+)?[KMBT]?$")

    @unittest.skipUnless(os.name == "nt", "Windows UTF-8 process-path regression.")
    def test_unicode_llama_server_path_reaches_process_launch(self):
        fake_binary = self.server.work / "bridge-\u6a21\u578b" / "llama-server.exe"
        fake_binary.parent.mkdir()
        fake_binary.write_bytes(b"deliberately not a PE executable")
        env = dict(self.server.env, LLAMA_SERVER="")
        result = subprocess.run([
            str(ENGINE.resolve()), "serve", "--backend", "llama", "--model", "model.gguf",
            "--llama-server", str(fake_binary), "--host", "127.0.0.1", "--port", "18673",
        ], cwd=self.server.work, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            timeout=15, creationflags=subprocess.CREATE_NO_WINDOW)
        output = result.stdout.decode("utf-8", errors="replace")
        self.assertIn("Starting llama.cpp", output)
        self.assertIn("CreateProcess failed for llama-server", output)
        self.assertNotIn("llama-server not found", output)

    def test_physical_kv_pages_are_lazy_trimmed_and_released(self):
        self.assertEqual(self.chat(max_tokens=64)[0], 200)
        result = self.server.request("GET", "/v1/slots")[1]
        manager = result["paged_block_manager"]
        slot = next(slot for slot in result["slots"] if slot["slot_id"] == 0)
        self.assertEqual(slot["pages_allocated"], (slot["seq_pos"] + 15) // 16)
        self.assertEqual(slot["memory_bytes"], slot["pages_allocated"] * manager["block_bytes"])
        self.assertEqual(manager["used_blocks"], slot["pages_allocated"])
        self.assertEqual(manager["memory_bytes"], slot["memory_bytes"])
        self.assertEqual(manager["global_memory_bytes"], slot["memory_bytes"])
        self.assertEqual(manager["active_leases"], 0)
        self.assertEqual(self.server.request("POST", "/v1/slots/clear", {"slot_id": 0})[0], 200)
        manager = self.server.request("GET", "/v1/slots")[1]["paged_block_manager"]
        self.assertEqual(manager["global_used_blocks"], 0)
        self.assertEqual(manager["global_memory_bytes"], 0)

    def test_kv_exhaustion_is_admitted_before_stream_headers(self):
        status, payload, _ = self.server.request("POST", "/v1/config", {"paged_attention_blocks": 1})
        self.assertEqual(status, 200, payload)
        for streaming in (False, True):
            status, payload, headers = self.chat(stream=streaming, max_tokens=256)
            self.assertEqual(status, 503, payload)
            self.assertEqual(payload["error"], "kv_cache_exhausted")
            self.assertIn("application/json", headers["Content-Type"])
            stats = self.server.request("GET", "/v1/slots")[1]["paged_block_manager"]
            self.assertEqual(stats["used_blocks"], 0)
            self.assertEqual(stats["active_leases"], 0)
        self.assertEqual(self.server.request("GET", "/health")[0], 200)
        self.assertEqual(self.server.request("POST", "/v1/config", {"paged_attention_blocks": 32})[0], 200)
        self.assertEqual(self.chat()[0], 200)

    def test_moe_routing_is_exact_by_default(self):
        status, health, _ = self.server.request("GET", "/health")
        self.assertEqual(status, 200)
        self.assertEqual(health["moe_routing"], {
            "mode": "exact_top_k", "approximate": False, "cache_route_epsilon": 0,
        })
        self.assertEqual(health["runtime_limits"]["cache_route_epsilon"], 0)
        for _ in range(3):
            self.assertEqual(self.chat(max_tokens=8)[0], 200)
        self.assertEqual(self.server.request("GET", "/health")[1]["tiers"]["cache_routed"], 0)

    def test_native_scheduler_reports_steps_and_survives_reload(self):
        status, before, _ = self.server.request("GET", "/v1/scheduler")
        self.assertEqual(status, 200, before)
        self.assertEqual(before["policy"], "fifo_forward_steps")
        self.assertEqual(before["scope"], "native_engine_generations")
        self.assertEqual(before["max_active"], 1)
        self.assertEqual(before["queue_capacity"], 64)
        self.assertFalse(before["active"])
        self.assertEqual(before["queued"], 0)
        self.assertEqual(self.chat(max_tokens=4)[0], 200)
        after = self.server.request("GET", "/api/scheduler")[1]
        self.assertGreater(after["admitted"], before["admitted"])
        self.assertFalse(after["active"])
        self.assertEqual(after["queued"], 0)
        self.assertEqual(self.server.request("GET", "/health")[1]["scheduler"], after)
        self.assertEqual(self.server.request("POST", "/v1/models/load", {"model_path": "replacement.gguf"})[0], 200)
        self.assertEqual(self.server.request("GET", "/v1/scheduler")[1], after)

    def test_queue_only_configuration_preserves_kv_and_persists(self):
        self.assertEqual(self.chat(max_tokens=4)[0], 200)
        slots = self.server.request("GET", "/v1/slots")[1]["slots"]
        status, result, _ = self.server.request("POST", "/v1/config", {"inference_queue_capacity": 2})
        self.assertEqual(status, 200, result)
        self.assertEqual(result["effective_runtime"]["inference_queue_capacity"], 2)
        self.assertEqual(self.server.request("GET", "/v1/slots")[1]["slots"], slots)
        self.assertEqual(self.server.request("GET", "/v1/scheduler")[1]["queue_capacity"], 2)
        persisted = json.loads((self.server.work / "moe_config.json").read_text())
        self.assertEqual(persisted["inference_queue_capacity"], 2)
        self.assertEqual(self.server.request("POST", "/v1/models/load", {"model_path": "replacement.gguf"})[0], 200)
        self.assertEqual(self.server.request("GET", "/v1/scheduler")[1]["queue_capacity"], 2)
        self.assertEqual(self.server.request("GET", "/health")[1]["runtime_limits"]["inference_queue_capacity"], 2)

    def test_moe_routing_opt_in_is_live_persisted_and_inherited(self):
        self.assertEqual(self.chat(max_tokens=8)[0], 200)
        epsilon = 0.123456789012345
        status, result, _ = self.server.request("POST", "/v1/config", {"cache_route_epsilon": epsilon})
        self.assertEqual(status, 200, result)
        self.assertEqual(result["effective_runtime"]["cache_route_epsilon"], epsilon)
        health = self.server.request("GET", "/health")[1]
        self.assertEqual(health["moe_routing"], {
            "mode": "approximate_cache_aware", "approximate": True, "cache_route_epsilon": epsilon,
        })
        self.assertEqual(health["active_slots"], 0)
        self.assertEqual(json.loads((self.server.work / "moe_config.json").read_text())["cache_route_epsilon"], epsilon)
        status, result, _ = self.server.request("POST", "/v1/models/load", {"model_path": "replacement.gguf"})
        self.assertEqual(status, 200, result)
        self.assertEqual(self.server.request("GET", "/health")[1]["moe_routing"]["cache_route_epsilon"], epsilon)
        self.assertEqual(self.chat(max_tokens=8)[0], 200)
        self.assertEqual(self.server.request("POST", "/v1/config", {"cache_route_epsilon": 0})[0], 200)
        health = self.server.request("GET", "/health")[1]
        self.assertEqual(health["moe_routing"]["mode"], "exact_top_k")
        self.assertFalse(health["moe_routing"]["approximate"])
        self.assertEqual(health["active_slots"], 0)

    def test_invalid_routing_policy_updates_preserve_disk_and_runtime(self):
        before = (self.server.work / "moe_config.json").read_bytes()
        expected = self.server.request("GET", "/health")[1]
        for invalid in (-0.01, True, None, "0.08", {}, [], float("inf"), float("nan")):
            with self.subTest(epsilon=invalid):
                status, result, _ = self.server.request("POST", "/v1/config", {"cache_route_epsilon": invalid})
                self.assertEqual(status, 400, result)
                self.assertEqual((self.server.work / "moe_config.json").read_bytes(), before)
                health = self.server.request("GET", "/health")[1]
                self.assertEqual(health["runtime_limits"], expected["runtime_limits"])
                self.assertEqual(health["moe_routing"], expected["moe_routing"])

    def test_moe_routing_configuration_is_loaded_at_startup(self):
        for epsilon in (None, 0.08):
            with self.subTest(epsilon=epsilon):
                isolated = IsolatedServer(config={} if epsilon is None else {"cache_route_epsilon": epsilon})
                try:
                    health = isolated.request("GET", "/health")[1]
                    self.assertEqual(health["moe_routing"]["approximate"], epsilon is not None)
                    self.assertEqual(health["moe_routing"]["cache_route_epsilon"], epsilon or 0)
                finally:
                    isolated.close()

    def test_runtime_limits_are_live_and_survive_reload(self):
        status, payload, _ = self.server.request("POST", "/v1/config", {
            "active_slots": 2, "max_context": 256, "paged_attention_blocks": 32,
            "kv_cache_memory_mb": 1,
        })
        self.assertEqual(status, 200, payload)
        self.assertEqual(payload["effective_runtime"]["active_slots"], 2)
        self.assertEqual(payload["effective_runtime"]["max_context"], 256)
        self.assertEqual(self.chat(cache_slot=2)[0], 400)
        self.assertEqual(self.chat(cache_slot=1)[0], 200)
        status, payload, _ = self.chat(max_tokens=512, context_compaction=False)
        self.assertEqual(status, 400, payload)
        status, payload, _ = self.server.request("POST", "/v1/embeddings", {"input": "hello world " * 400})
        self.assertEqual(status, 400, payload)
        self.assertEqual(self.server.request("POST", "/v1/models/load", {"model_path": "replacement.gguf"})[0], 200)
        limits = self.server.request("GET", "/health")[1]["runtime_limits"]
        self.assertEqual(limits["active_slots"], 2)
        self.assertEqual(limits["max_context"], 256)
        self.assertEqual(limits["kv_cache_memory_bytes"], 1 << 20)
        self.assertEqual(self.chat(cache_slot=2)[0], 400)

    def test_invalid_runtime_updates_do_not_change_disk_or_runtime(self):
        before = (self.server.work / "moe_config.json").read_bytes()
        limits = self.server.request("GET", "/health")[1]["runtime_limits"]
        for update in ({"active_slots": 0}, {"active_slots": 1.5}, {"active_slots": True},
                       {"paged_attention_blocks": "16"}, {"paged_attention_blocks": 1e100},
                       {"max_context": 255}, {"kv_cache_memory_mb": 0},
                       {"kv_cache_memory_mb": 1048576}, {"temperature": "warm"},
                       {"inference_queue_capacity": 0}, {"inference_queue_capacity": 4097},
                       {"inference_queue_capacity": True}, {"inference_queue_capacity": 1.5},
                       {"inference_queue_capacity": "4"}):
            with self.subTest(update=update):
                status, payload, _ = self.server.request("POST", "/v1/config", update)
                self.assertEqual(status, 400, payload)
                self.assertEqual((self.server.work / "moe_config.json").read_bytes(), before)
                self.assertEqual(self.server.request("GET", "/health")[1]["runtime_limits"], limits)

    def test_runtime_configuration_is_loaded_at_startup(self):
        isolated = IsolatedServer(config={"active_slots": 1, "max_context": 256,
                                         "paged_attention_blocks": 16, "kv_cache_memory_mb": 1,
                                         "inference_queue_capacity": 3, "custom_metadata": {"keep": True}})
        try:
            limits = isolated.request("GET", "/health")[1]["runtime_limits"]
            self.assertEqual(limits["active_slots"], 1)
            self.assertEqual(limits["max_context"], 256)
            self.assertEqual(limits["inference_queue_capacity"], 3)
            self.assertEqual(isolated.request("GET", "/v1/scheduler")[1]["queue_capacity"], 3)
            status, result, _ = isolated.request("POST", "/v1/config", {"temperature": 0.4})
            self.assertEqual(status, 200, result)
            persisted = json.loads((isolated.work / "moe_config.json").read_text())
            self.assertEqual(persisted["custom_metadata"], {"keep": True})
            self.assertEqual(persisted["active_slots"], 1)
            self.assertEqual(result["effective_runtime"], limits)
        finally:
            isolated.close()

    def test_initial_model_snapshot_does_not_pin_retired_pages(self):
        isolated = IsolatedServer()
        try:
            status, payload, _ = isolated.request("POST", "/v1/chat/completions", {
                "messages": [{"role": "user", "content": "MoE Architecture"}],
                "max_tokens": 1, "stream": False, "temperature": 0,
            })
            self.assertEqual(status, 200, payload)
            before = isolated.request("GET", "/v1/slots")[1]["paged_block_manager"]
            self.assertGreater(before["global_used_blocks"], 0)
            self.assertEqual(isolated.request("POST", "/v1/models/load", {"model_path": "replacement.gguf"})[0], 200)
            deadline = time.monotonic() + 5
            while time.monotonic() < deadline:
                stats = isolated.request("GET", "/v1/slots")[1]["paged_block_manager"]
                if stats["global_used_blocks"] == 0:
                    break
                time.sleep(0.01)
            self.assertEqual(stats["global_memory_bytes"], 0)
            self.assertEqual(stats["global_used_blocks"], 0)
            self.assertEqual(stats["active_leases"], 0)
        finally:
            isolated.close()

    def test_embedding_scratch_pages_do_not_pin_memory(self):
        for text in ("A short embedding", "A longer embedding. " * 80):
            self.embedding(text)
            stats = self.server.request("GET", "/v1/slots")[1]["paged_block_manager"]
            self.assertEqual(stats["global_used_blocks"], 0)
            self.assertEqual(stats["global_memory_bytes"], 0)
            self.assertEqual(stats["active_leases"], 0)

    def test_failed_reload_preserves_active_model(self):
        baseline = self.embedding("Keep the active model ready.")
        (self.server.work / "invalid.gguf").write_bytes(b"not a model")
        for name in ("missing.gguf", "invalid.gguf"):
            with self.subTest(model=name):
                self.assertEqual(self.server.request("POST", "/v1/models/load", {"model_path": name})[0], 400)
                self.assertEqual(self.server.request("GET", "/health")[0], 200)
                self.assertEqual(self.embedding("Keep the active model ready."), baseline)

    def test_successful_reload_replaces_slot_state(self):
        self.embedding("Create the scratch cache.")
        before = self.server.request("GET", "/v1/slots")[1]
        self.assertTrue(any(slot["slot_id"] == 9998 for slot in before["slots"]))
        status, result, _ = self.server.request("POST", "/v1/models/load", {"model_path": "replacement.gguf"})
        self.assertEqual(status, 200, result)
        after = self.server.request("GET", "/v1/slots")[1]
        self.assertEqual([slot["slot_id"] for slot in after["slots"]], [0])

    def test_parallel_embeddings_match_sequential_results(self):
        inputs = ["Alpha beta gamma. " * 24, "One two three four. " * 24]
        expected = [self.embedding(value) for value in inputs]
        for attempt in range(4):
            barrier = threading.Barrier(2)
            def compute(index):
                barrier.wait(timeout=10)
                return self.embedding(inputs[index])
            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
                futures = [executor.submit(compute, index) for index in range(2)]
                for index, future in enumerate(futures):
                    self.assertEqual(future.result(timeout=60), expected[index], (attempt, index))

    def test_reload_during_embeddings_keeps_requests_consistent(self):
        prompt = "An isolated model snapshot. " * 32
        expected = self.embedding(prompt)
        with concurrent.futures.ThreadPoolExecutor(max_workers=5) as executor:
            futures = [executor.submit(self.embedding, prompt) for _ in range(4)]
            reload_result = self.server.request("POST", "/v1/models/load", {"model_path": "replacement.gguf"})
            self.assertEqual(reload_result[0], 200, reload_result[1])
            for future in futures:
                self.assertEqual(future.result(timeout=60), expected)

    def test_embedding_batches_return_all_inputs_and_usage(self):
        inputs = ["Alpha beta", "Gamma delta"]
        status, payload, _ = self.server.request("POST", "/v1/embeddings", {"input": inputs})
        self.assertEqual(status, 200, payload)
        self.assertEqual([item["index"] for item in payload["data"]], [0, 1])
        for index, text in enumerate(inputs):
            self.assertEqual(payload["data"][index]["embedding"], self.embedding(text))
        usage = [self.server.request("POST", "/v1/embeddings", {"input": text})[1]["usage"]["prompt_tokens"] for text in inputs]
        self.assertEqual(payload["usage"]["prompt_tokens"], sum(usage))
        self.assertEqual(payload["usage"]["total_tokens"], sum(usage))

    def test_chat_reports_measured_usage_and_length(self):
        status, result, _ = self.server.request("POST", "/v1/chat/completions", {
            "messages": [{"role": "user", "content": "MoE Architecture"}],
            "max_tokens": 1, "stream": False, "temperature": 0,
            "repetition_penalty": 1, "speculative": False,
        })
        self.assertEqual(status, 200, result)
        usage = result["usage"]
        self.assertGreater(usage["prompt_tokens"], 0)
        self.assertEqual(usage["completion_tokens"], 1)
        self.assertEqual(usage["total_tokens"], usage["prompt_tokens"] + usage["completion_tokens"])
        self.assertEqual(result["choices"][0]["finish_reason"], "length")

    def test_embedding_input_validation(self):
        invalid = [[], ["valid", 12], "", [""], ["a"] * 65, 42]
        for value in invalid:
            with self.subTest(input=value):
                self.assertEqual(self.server.request("POST", "/v1/embeddings", {"input": value})[0], 400)
        for extra in ({"encoding_format": "base64"}, {"dimensions": 1}):
            self.assertEqual(self.server.request("POST", "/v1/embeddings", {"input": "valid", **extra})[0], 400)

    def test_untrusted_origins_cannot_preflight_or_mutate(self):
        headers = {"Origin": "https://untrusted.invalid", "Content-Type": "text/plain"}
        for method in ("OPTIONS", "POST"):
            self.assertEqual(self.server.request(method, "/v1/slots/clear", {"slot_id": 0}, headers)[0], 403)

    def test_same_origin_and_explicit_allowlist_work(self):
        local = f"http://127.0.0.1:{self.server.port}"
        for origin in (local, "https://trusted.example"):
            for method in ("POST", "OPTIONS"):
                result = self.server.request(method, "/v1/slots/clear", {"slot_id": 0}, {"Origin": origin})
                self.assertEqual(result[0], 200, result[1])
                if origin == "https://trusted.example":
                    self.assertEqual(result[2].get("Access-Control-Allow-Origin"), origin)

    def test_loopback_host_rejects_dns_rebinding(self):
        self.assertEqual(self.server.request("GET", "/health", headers={"Host": "attacker.invalid"})[0], 403)
        self.assertEqual(self.server.request("GET", "/health", headers={"Host": f"LOCALHOST:{self.server.port}"})[0], 200)

    def test_json_media_type_is_required(self):
        for media_type in ("text/plain", "application/x-www-form-urlencoded"):
            self.assertEqual(self.server.request("POST", "/v1/slots/clear", {"slot_id": 0}, {"Content-Type": media_type})[0], 415)
        self.assertEqual(self.server.request("POST", "/v1/slots/clear", {"slot_id": 0}, {"Content-Type": "Application/JSON; charset=utf-8"})[0], 200)
        self.assertEqual(self.server.request("POST", "/v1/slots/clear", b"{", {"Content-Type": "application/json"})[0], 400)

    def test_header_values_cannot_change_request_framing(self):
        for value in ("content-length: abc", "transfer-encoding: chunked"):
            self.assertEqual(self.server.request("GET", "/health", headers={"X-Note": value})[0], 200)

    def test_ambiguous_and_invalid_headers_are_rejected(self):
        host = f"Host: 127.0.0.1:{self.server.port}\r\n"
        for fields in (
            "Content-Length: 0\r\nContent-Length: 0\r\n",
            "Content-Length: 0junk\r\n", "Transfer-Encoding: chunked\r\n",
            "Host: attacker.invalid\r\n", "Origin: null\r\nOrigin: null\r\n",
        ):
            with self.subTest(headers=fields):
                self.assertEqual(self.server.raw_status("GET /health HTTP/1.1\r\n" + host + fields + "\r\n"), 400)

    def test_static_link_cannot_escape_public_root(self):
        private = self.server.work / "private"
        private.mkdir(exist_ok=True)
        (private / "marker.txt").write_text("not-public", encoding="utf-8")
        linked = self.server.public / "linked"
        if os.name == "nt":
            result = subprocess.run(["cmd.exe", "/d", "/c", "mklink", "/J", str(linked), str(private)], capture_output=True)
            self.assertEqual(result.returncode, 0, result.stderr)
        else:
            linked.symlink_to(private, target_is_directory=True)
        result = self.server.request("GET", "/linked/marker.txt")
        self.assertEqual(result[0], 403, result[1])
        self.assertNotIn("not-public", str(result[1]))

    def test_health_reports_native_io_capabilities_honestly(self):
        payload = self.server.request("GET", "/health")[1]
        self.assertFalse(payload["hardware"]["gpu_compute"])
        self.assertFalse(payload["hardware"]["bypass_io"])
        self.assertFalse(payload["hardware"]["direct_dma"])
        slots = self.server.request("GET", "/v1/slots")[1]["slots"]
        self.assertEqual(slots[0]["memory_bytes"], 0)
        self.assertEqual(payload["active_slots"], 0)
        self.assertEqual(payload["runtime_limits"]["allocation"], "paged_fp16")
        self.assertEqual(payload["cancellation"], {
            "native_request_tokens": True, "disconnect_monitor": True,
            "io_cancel_and_drain": True, "disconnect_poll_interval_ms": 20,
        })
        self.assertEqual(payload["io"]["prefetch_workers"], 2)
        self.assertEqual(payload["io"]["prefetch_queue_capacity"], 32)
        for counter in ("active_reads", "pending_reads", "queued_prefetch", "active_prefetch",
                        "successful_reads", "failed_reads", "timed_out_reads", "cancelled_reads"):
            self.assertEqual(payload["io"][counter], 0, counter)

    def request_terminal_state(self, request_id):
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            status, state, _ = self.server.request("GET", "/v1/requests/" + request_id)
            if status == 200 and state["status"] != "running":
                return state
            time.sleep(0.01)
        self.fail("Request did not reach a terminal state")

    def test_validation_failures_are_tracked_as_failed(self):
        request_id = "invalid-" + str(time.time_ns())
        status, payload, _ = self.server.request("POST", "/v1/embeddings", {"input": []},
                                                {"X-Request-ID": request_id})
        self.assertEqual(status, 400, payload)
        state = self.request_terminal_state(request_id)
        self.assertEqual(state["status"], "failed")
        self.assertEqual(state["phase"], "failed")
        self.assertEqual(state["http_status"], 400)
        self.assertEqual(state["error"], "invalid_input")
        self.assertFalse(state["cancellable"])

    def test_completed_native_work_cannot_be_cancelled(self):
        request_id = "completed-" + str(time.time_ns())
        status, payload, _ = self.server.request("POST", "/v1/embeddings", {"input": "hello"},
                                                {"X-Request-ID": request_id})
        self.assertEqual(status, 200, payload)
        state = self.request_terminal_state(request_id)
        self.assertEqual(state["status"], "completed")
        self.assertEqual(state["http_status"], 200)
        self.assertEqual(state["error"], "")
        self.assertFalse(state["cancellable"])
        status, payload, _ = self.server.request("DELETE", "/v1/requests/" + request_id)
        self.assertEqual(status, 200, payload)
        self.assertFalse(payload["cancel_requested"])
        self.assertEqual(self.request_terminal_state(request_id)["status"], "completed")

    def test_help_does_not_load_or_create_a_model(self):
        before = set(self.server.work.iterdir())
        for argument in ("--help", "-h", "help"):
            result = subprocess.run([str(ENGINE.resolve()), argument], cwd=self.server.work,
                                    env=self.server.env, capture_output=True, timeout=10)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn(b"Usage:", result.stdout)
            self.assertNotIn(b"[ENGINE READY]", result.stdout)
        self.assertEqual(set(self.server.work.iterdir()), before)

    def test_configured_api_key_is_enforced(self):
        protected = IsolatedServer(key="native-regression-secret")
        try:
            self.assertEqual(protected.request("GET", "/health")[0], 200)
            for headers in ({}, {"Authorization": "Bearer wrong"}):
                self.assertEqual(protected.request("POST", "/v1/slots/clear", {"slot_id": 0}, headers)[0], 401)
            for headers in ({"Authorization": "Bearer native-regression-secret"}, {"x-api-key": "native-regression-secret"}):
                self.assertEqual(protected.request("POST", "/v1/slots/clear", {"slot_id": 0}, headers)[0], 200)
        finally:
            protected.close()


if __name__ == "__main__":
    unittest.main()
