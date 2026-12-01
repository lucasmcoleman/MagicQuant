# Changelog

## [Unreleased]

## [0.4.0] - 2026-12-01

Six months of work since 0.3.0. Highlights below; the full notes are in
[docs/changelog/0.4.0.md](docs/changelog/0.4.0.md).

### Added
- Streamed-bytes allocation: the v2 bandwidth model prices each tensor by the bytes actually streamed per token (`stream_weights()`), so MoE expert tensors are budgeted by use, not size.
- `Q5_0` and `Q5_1` schemes with shape-aware reachability; `PredictiveScorer(effective_bpw=...)` for real per-scheme cost.
- `LlamaCppTools.verify_model_loads`, a bounded load check, and `proposed_band_histogram` in `search_results.json`.
- Upstream-sync preparer (`tools/check_upstream_drift.py` now drafts the `arch_map` patch) and a tag-triggered release workflow.
- Built-wheel install smoke checks.

### Fixed
- K-quant hybrid renders lost metadata array signedness; `GGUFReader` now keeps each key's on-disk type.
- v2 probes aborted llama.cpp on `nemotron_h_moe` (`ssm_a`/`ssm_d`); the never-quantize mirror now covers all of upstream's rules.
- A measurement subprocess could hang for hours after its child exited; imatrix capture broke after the deadlock fix.
- Active learning fed an invalid residual that collapsed the search; `open_model_source` silently picked one GGUF from a directory of several; the distortion cache keyed on the absolute model path.
- GGUF reads honour `general.alignment` and bound header reads; F16 sampling and expert-imatrix distortion scales are consistent.
- `search` argparse defaults overrode environment settings; Pareto report and rank-correlation diagnostics fixed.

### Changed
- Requires Python >= 3.10 and `gguf>=0.19.0`. The distortion cache key changed, so existing distortion tables are rebuilt.
- Dropped unused `trl` and `datasets` from the `[qat]` extra; dead code removed from the reader, writer and orchestrator.

## [0.3.0] - 2026-06-09

*Backfills everything shipped since the 0.2.0 entry below. `pyproject.toml`'s version jumped straight from 0.1.0 to 0.3.0 in the commit dated here; no further version bump has landed since, so this single entry also covers work that kept shipping under 0.3.0 through 2026-08-07, the day before the cleanup branch started.*

### Added
- **Sub-4-bit IQ-quant family** (PR3): `IQ4_XS`/`IQ3_S`/`IQ3_XXS`/`IQ2_S`/`IQ2_XS`/`IQ2_XXS`/`IQ1_M`/`IQ1_S` added to the scheme registry, opt-in via `enable_iq` so the default search and its seed-42 regression fixture are unaffected; per-scheme `requires_imatrix` is read from the real libggml rather than guessed.
- **imatrix support** (PR4): `magicquant imatrix` captures an importance matrix via `llama-imatrix`; `create_hybrid_gguf(..., imatrix=...)` threads per-tensor importance vectors (true row width) into the encoder; Pass 1 hard-errors when a target type requires an imatrix but none was given; calibration and evaluation corpora are asserted disjoint.
- **v2 budget search** (`--algo v2`, `docs/redesign.md`): per-tensor × per-scheme distortion table (imatrix-weighted encode+decode through libggml), optional group-probe κ fitting, and an exact multiple-choice-knapsack allocator (`v2/allocate.py`) emitting the full predicted quality-size frontier in one solve; `--target-profile q4nx` restricts choices to NPU-packable schemes.
- **QAT-LoRA** (`magicquant qat`, `docs/qat.md`): fake-quant + straight-through-estimator training (`qat/fake_quant.py`) covering BF16/Q8_0/MXFP4/Q4_K/Q5_K/Q6_K/Q3_K/Q2_K/IQ4_NL, `QATLinear` expert-aware wrapping with `live`/`frozen` expert-quant modes, and a merge pipeline (`merge_qat_adapters`) back to a byte-identical GGUF pack.
- Validated end-to-end: QAT recovers 38.1% of quantization loss in the real shipped GGUF pack (B 12.56 / Q 14.21 / QT 11.94 / BT 10.92 PPL); `frozen` mode recovers roughly 55% of `live`'s recovery at about half the compute.
- **ROCmFPX fork schemes**: AMD-native `ROCMFP3/4/6/8` (ggml ids 100-104) registered opt-in via `enable_rocmfpx`; `ggml_binding` probes fork support by type name so a stock libggml raises a clear error instead of silently misencoding.

### Changed
- **libggml binding rewrite**: deleted ~850 lines of pure-Python K-quant encoders; every quantized type now routes through a ctypes binding calling `ggml_quantize_chunk` — the same function `llama-quantize` uses — proven byte-identical by a new encoder-parity test suite (`tests/integration/test_encoder_parity.py`).
- **Measured-search hardening**: added checkpoint/resume for long measured-search runs; `SensitivityProber(strict=True)` now raises `ProbeMeasurementError` on a failed probe instead of silently poisoning the run with heuristic sensitivities; probes measure against Q8_0 rather than BF16 and are scored by KL divergence against saved reference logits rather than raw perplexity.
- **KL probe/objective split**: `probe_kl` (default on) now gates KL-scored sensitivity probing independently of `enable_kl`, which alone controls the measured-search objective blend; falls back to PPL probing when logit capture isn't possible.

## [0.2.0] - 2026-04-03 — Production Hardening

### Bug Fixes
- **CRITICAL**: Added dtype validation guard in `encode_to_ggml_bytes()` — rejects non-floating-point tensors with descriptive error instead of silently producing corrupt output
- **CRITICAL**: Added dtype guard in GGUF writer worker thread before encoding dispatch
- Fixed `general.file_type` metadata mapping — was hardcoded to `1` for all branches, now uses a proper lookup table mapping quantization schemes to llama_ftype enum values

### Added
- `magicquant/config.py` — Pydantic-settings `BaseSettings` (`MagicQuantSettings`) for configuration via environment variables (`MAGICQUANT_` prefix) and `.env` files. Includes `validate_paths()` for startup checks and typed properties for `output_path` / `source_path`.
- `magicquant/logging.py` — Structured logging via structlog with `configure_logging()` (console or JSON output) and `get_logger()` factory. Consistent schema: `event`, `stage`, `tensor_name`, `progress`, etc.
- Tenacity retry wrappers on `calculate_perplexity()` subprocess call — `@retry(stop=stop_after_attempt(3), wait=wait_exponential(min=1, max=10))` handles transient GPU OOM and file-lock failures.
- `tests/test_quantization_guards.py` — 18 tests covering dtype validation, encoder output sizes, and BF16 round-trip correctness.
- `--dry-run` flag on `magicquant search` command — validates configuration, opens source model, verifies tensor count and architecture, checks llama.cpp availability, and reports a summary without running the search.

### Changed
- **Structured logging in orchestrator**: All `print()` statements in `orchestrator.py` replaced with `structlog` logger calls (`log.info`, `log.warning`, `log.error`). Every event includes a `stage` field for filtering (init, baseline, probing, measurement, build, generate, results).
- **Subprocess hardening** (`llamacpp.py`):
  - All `subprocess.run()` calls have explicit `timeout` parameters (30s for `which`/`where`, 600s for perplexity, 1800s for quantization).
  - No `shell=True` usage (verified by audit).
  - Proper error handling for both `CalledProcessError` and `TimeoutExpired` on every call.
  - Extracted `_parse_perplexity_output()` as a standalone function for testability.
- **Pathlib conversion**: Replaced `os.path.join()`, `os.path.exists()`, `os.path.isfile()`, `os.path.getsize()`, `os.makedirs()`, and `os.remove()` with `pathlib.Path` operations in `orchestrator.py`, `writer.py`, `llamacpp.py`, and `__main__.py`. Public APIs still accept `str` paths.
- **Dependencies**: Added `pydantic-settings>=2.0.0`, `structlog>=24.0.0`, `tenacity>=8.2.0`, `python-dotenv>=1.0.0` to core deps. Added `pytest-asyncio>=0.21.0` to dev deps.

## Future work

Surfaced by the 2026-08 cleanup audit but out of scope for a behavior-preserving pass — each needs its own design decision or investigation before anything touches it:

- Atomic-publish (temp-file + `os.replace`) crash-safety is implemented separately 7 times across 4 subsystems, 3-way diverged — needs one shared implementation.
- Two diverged dequant-symbol tables exist in the codebase and need reconciling into one.
- Safetensors shard discovery is implemented twice and needs folding into one.
- "Load `search_results.json` tier" logic is duplicated across 3 call sites and needs unifying.
- Config-signature computation is duplicated across 6 sites and needs unifying.
- The `tests/` tree itself (19.3k LOC) was never audited for dead code or duplication in this pass.
- `run_full_search` constructs its `SensitivityProber` WITHOUT `parameter_counts` — a real behavioral divergence between the measured-search and prediction-only paths (possible bug, needs investigation).
- A latent interaction between v2's `--target-profile q4nx` and `probe_scheme` was found during verification (possible bug, needs investigation).
- v2's scheme filter is missing v1's `IMATRIX_DEPENDENT_SCHEME_NAMES` gate, which compounds with an imatrix probe-cache issue fixed elsewhere in this cleanup pass.
- `SensitivityProber`'s `baseline_ppl_err` field is structurally unreachable.
- Writer metadata copy loses source KVs' on-disk GGUF value types (only the three split.* keys are filtered; a non-default-typed source key outside that set would still re-type). Proper fix: GGUFReader retains per-key types and the writer honors them.
- A llama.cpp load canary on the first probe artifact would convert writer-emits-unloadable failures into a direct named error instead of a KL-parse failure.
- A handful of additional lower-priority items were discussed during the audit but not individually written up (see `docs/cleanup-2026-08-plan.md` for the full notes).
