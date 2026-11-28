# Verified Model Catalog

This catalog lists real model families exercised by the native engine. A
verification entry means the cited local file generated a coherent test
answer; it does not guarantee identical behavior across revisions or every
quantization. Check the [support matrix](SUPPORT_MATRIX.md) before choosing a
different architecture, tokenizer, or tensor format.

| Family | Example repository / file | Tested quantization | Approximate memory class | Verification |
|---|---|---|---|---|
| Qwen2.5 0.5B Instruct | `Qwen/Qwen2.5-0.5B-Instruct-GGUF` | Q4_0, Q4_K_M | Small; suitable for constrained RAM | Verified coherent arithmetic answer |
| Llama 3.2 1B Instruct | `bartowski/Llama-3.2-1B-Instruct-GGUF` | Q4_K_M | Small | Verified coherent factual answer |
| Qwen3 0.6B | `Qwen/Qwen3-0.6B-GGUF` | Q4_K_M, Q2_K | Small; reserve additional RAM for context | Verified; use a larger token budget for thinking |
| Gemma 3 1B IT | `ggml-org/gemma-3-1b-it-GGUF` | Q4_K_M | Small | Verified coherent arithmetic answer |
| Phi-3 mini 4K Instruct | `bartowski/Phi-3-mini-4k-instruct-GGUF` | Q2_K | Medium | Verified GGUF and sharded SafeTensors paths |
| Mistral 7B Instruct v0.3 | Search by exact model name with `moe_engine pull --list` | Q2_K | Large; confirm free RAM before loading | Verified coherent factual answer |

Repository examples are discovery starting points, not immutable file
identifiers. Use `moe_engine pull --list <repo>` to inspect actual filenames
and sizes, then select a concrete file. Approximate memory class is a planning
hint only: tensor format, context capacity, operating system, and other
processes affect peak memory. The downloader checks known file sizes, reports
available disk space before transfer, resumes partial downloads, verifies a
Hub SHA-256 when supplied, and validates the resulting model header.

For a local compatibility inventory run `moe_engine info <model>`; for a
reproducible CPU baseline use [`benchmark_matrix.py`](../scripts/benchmark_matrix.py).
