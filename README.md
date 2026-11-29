# ELT-Bench Tinker RLVR Environment

An end-to-end **Tinker** Reinforcement Learning with Verifiable Rewards (RLVR) environment and training recipe for [**ELT-Bench**](https://arxiv.org/abs/2504.04808), built on [`tinker-cookbook`](https://github.com/thinking-machines-lab/tinker-cookbook).

In each rollout, the LLM inspects the task bundle, runs Stage 1 (Extract & Load) into an isolated per-rollout schema, implements reproducible Stage 2 (Transformation) dbt models, iterates on execution feedback, and calls `submit`. A host-side grader evaluates the resulting warehouse state by execution and returns a reward.

## Repository Layout
- `src/elt_bench_rl/env.py` — Tinker RL environment (`ELTRolloutEnv`, `ELTTaskGroupBuilder`, `ELTRLDataset`, `ELTRLDatasetBuilder`).
- `src/elt_bench_rl/destinations/` — Pluggable warehouse backends (`snowflake.py`, `databricks.py`, `redshift.py`, `local.py`, `base.py`).
- `src/elt_bench_rl/sandbox/` — Isolated rollout sandboxes (`docker.py`, `local.py`, `PathGuard`).
- `src/elt_bench_rl/grader/` — Two-stage execution grader (`provenance.py`, `replay.py`, `comparator.py`, `reward.py`).
- `src/elt_bench_rl/rollout.py`, `train.py` — `elt-rl-rollout` and `elt-rl-train` CLIs.
- `configs/`, `tests/` — YAML recipes (Snowflake, Databricks, Redshift, local DuckDB) and offline/live test suites.

---

## Environment Setup

See [SETUP.md](SETUP.md) for full setup instructions.

---

## Running the 3 Grading Tests

Run all commands from `ELT-Bench-starter/` with conda env activated.

### 1. Local Credential-Free Integration Test

**Prerequisites:** Make sure you have run `pip install -e ".[dev]"`. No Snowflake, Airbyte, Docker, or Tinker credentials are needed.

```bash
pytest -v                                  # Full offline suite (49 tests)
pytest -v tests/test_integration_local.py  # Integration tests only (5 tests)
ruff check . && mypy src/ tests/           # Lint and type checks
```

Default `pytest` automatically deselects `@pytest.mark.credentialed` and `@pytest.mark.tinker` tests.

**What it verifies:** Runs a self-contained fixture (`mini_books`: CSV/JSON sources, mock Airbyte loader, 2 `dbt-duckdb` models) through `ELTRolloutEnv`, `LocalDuckDBDestination`, and `LocalSubprocessSandbox`:
- Full multi-turn tool loop, blocked writes/symlinks outside `elt/`, `dbt run` failure → `edit_file` recovery, Stage-1 content match, clean `dbt run` replay (dropping and rebuilding models), Stage-2 typed comparison, and teardown.
- Forced terminations (`max_turns`, `stop_reason="length"`, structural parse errors, `InitialObservationOverflow`) still grade and clean up.
- Custom warehouse pluggability via `register_destination_backend()` without modifying `env.py`, `prompts.py`, `sandbox/`, or `grader/`.

---

### 2. Credentialed Rollout on Official ELT-Bench Task (`books`)

**Prerequisites:**
- Warehouse driver installed: `pip install -e ".[snowflake,dev]"` (or `".[all-warehouses,dev]"` for Snowflake + Databricks + Redshift).
- `ELT-Bench` submodule set up per [SETUP.md](SETUP.md).
- `elt-swe:offline` Docker image built from `ELT-Bench/`:
  ```bash
  cd ELT-Bench
  docker build -t elt-swe agents/SWE-agent/docker/elt-swe
  docker build --build-arg BASE_IMAGE=elt-swe \
    -f agents/common/offline-deps.Dockerfile \
    -t elt-swe:offline agents/common
  cd ..
  ```
- Airbyte attached to the sources network (`docker network connect elt-docker_elt_network airbyte-abctl-control-plane` if `getent hosts elt-postgres` fails inside `airbyte-abctl-control-plane`).
- If `AIRBYTE_USER`'s password in Snowflake differs from [setup.sql](ELT-Bench/setup/destination/setup.sql), export overrides before running:
  ```bash
  export ELT_SNOWFLAKE_AGENT_PASSWORD="<your AIRBYTE_USER password>"
  ```

To run with a live model (requires a Tinker API key):
1. **Authenticate with Tinker:**
   ```bash
   export TINKER_API_KEY="<your-tinker-api-key>"   # or run: tinker auth login
   ```
   Optional — list models enabled on your Tinker account:
   ```bash
   python -c "import tinker; print([m.model_name for m in tinker.ServiceClient().get_server_capabilities().supported_models])"
   ```

2. **Run the test via `pytest`** (uses `configs/snowflake_books.yaml`, default `Qwen/Qwen3-8B`):
   ```bash
   # Default model from configs/snowflake_books.yaml
   pytest -v -s -m "credentialed and tinker" tests/test_credentialed_rollout.py

   # Override model / turns (e.g., Tinker's free-tier Inkling 2 Mini; renderer auto-resolves to tml_v0)
   ELT_TEST_MODEL="thinkingmachines/Inkling-2-Mini:peft:65536:free" \
   ELT_TEST_MAX_TURNS=100 \
   pytest -v -s -m "credentialed and tinker" tests/test_credentialed_rollout.py
   ```
   *(Optional: set `ELT_TEST_RENDERER` to override the auto-detected `tinker-cookbook` renderer.)*
   - **Expected output:** Prints `--- Tinker Rollout Report ---` showing `num_transitions`, `tool_calls` (`total_tool_calls >= 1`), `grade.metrics` (`airbyte_provenance_ok: 1.0`, `grading_error: 0.0`, `reward ∈ [0, 1]`), `workspace_removed: true`, and `1 passed` after verifying full Snowflake / `"airbyte_internal"` / Airbyte / Docker teardown.

3. **Run a standalone live rollout on any official ELT-Bench task (`elt-rl-rollout` CLI):**
   ```bash
   elt-rl-rollout \
     --config configs/snowflake_books.yaml \
     --task books \
     --model thinkingmachines/Inkling-2-Mini:peft:65536:free \
     --max-turns 100 \
     --output-json rollout_books.json
   ```
   `--task` accepts any official task in `ELT-Bench/inputs/`; `--model` overrides `configs/snowflake_books.yaml` and auto-detects the matching renderer unless `--renderer` is passed. To change the default model permanently, edit `model_name` and `renderer_name` in [configs/snowflake_books.yaml](configs/snowflake_books.yaml). Note that `max_trajectory_tokens` defaults to `32000` (for `Qwen/Qwen3-8B`); raise it (e.g., to `60000`) when running 64k+ context models such as `Inkling-2-Mini` so long rollouts do not stop early on `context_overflow`.

---

### 3. Tinker RL Optimization Step

**Prerequisites:**
Requires the Section 2 setup (Snowflake + Airbyte 1.5.1 + Docker) and Tinker API key.

#### Live Snowflake + Airbyte + Docker RL Step on Official `books` (`credentialed and tinker`)
Runs 1 GRPO step (`group_size=2` concurrent Docker + Airbyte 1.5.1 + Snowflake rollouts) on the official ELT-Bench `books` task:
```bash
ELT_TEST_MODEL="thinkingmachines/Inkling-2-Mini:peft:65536:free" \
pytest -v -s -m "credentialed and tinker" tests/test_tinker_rl_step.py
```

- **Expected output:** `Training completed successfully`, `--- Tinker RL step 0 metrics (snowflake / books) ---` (`progress/batch: 0`, `optim/lr: 1e-05`, `tokens/trained > 0`, `env/all/reward`, `env/all/el_table_frac`, `env/all/grading_seconds`, `env/all/turns`), `Saved checkpoints: {'state_path': 'tinker://...'}`, and `PASSED`.

#### Standalone `elt-rl-train` CLI
```bash
# Local DuckDB fixture RL (auto-materializes mini_books when --fixture-root is omitted)
elt-rl-train \
  --config configs/tinker_rl_smoke.yaml \
  --model thinkingmachines/Inkling-2-Mini:peft:65536:free \
  --num-steps 1

# Live Snowflake + Airbyte + Docker RL on official `books`
elt-rl-train \
  --config configs/snowflake_books.yaml \
  --model thinkingmachines/Inkling-2-Mini:peft:65536:free \
  --max-turns 100 \
  --num-steps 1

# Swap YAML config for Databricks or Redshift (no env changes;
# requires `pip install -e ".[databricks]"` / `".[redshift]"`, `write_config.py`, and `gt_<dest>`)
elt-rl-train --config configs/databricks_books.yaml --num-steps 1
elt-rl-train --config configs/redshift_books.yaml --num-steps 1
```
CLI supports `--model`, `--renderer`, `--max-turns`, `--group-size`, `--num-steps`, `--num-epochs`, `--async-steps-ahead`, `--load-checkpoint-path`, `--wandb-project`, `--wandb-name`, `--log-path`, `--fixture-root`, and `--remove-constant-reward-groups`. RL knobs (`loss_fn`, `temperature`, `kl_penalty_coef`, `max_rollout_retries`, `per_rollout_timeout_sec`, `async_sampling_steps_ahead`, `eval_every`, `save_every`, `learning_rate`, `lora_rank`) are configurable directly in YAML.

---

## Viewing Run Results

- **RL training (`elt-rl-train`):** Writes persistent outputs to `log_path` in the YAML config (default `runs/<run_name>/`, overridable with `--log-path <dir>`):
  - `iteration_XXXXXX/train.html` — interactive browser viewer of every trajectory, tool call, observation, and reward (e.g., `open runs/snowflake_books/iteration_000000/train.html` on macOS or `xdg-open ...` on Linux).
  - `iteration_XXXXXX/train_rollout_summaries.jsonl` & `train_logtree.json` — per-turn tool calls, outputs, and grading metrics.
  - `metrics.jsonl` — per-step RL metrics (`env/all/reward`, `el_table_frac`, `replay_ok`, `t_score`, `tokens/trained`, `optim/lr`, timing spans).
  - `checkpoints.jsonl` — saved Tinker checkpoint URIs (`state_path`, `sampler_path`).
  - `config.json`, `logs.log`, `timing_spans.jsonl` — resolved config, full logs, and latency breakdown.
  - Pass `--wandb-project` / `--wandb-name` for Weights & Biases tracking.
- **Single rollout (`elt-rl-rollout`):** Prints the full JSON grade report (per-table Stage-1 status, Airbyte provenance, dbt replay details, per-model Stage-2 column diffs) to stdout; pass `--output-json <path>` to persist it to disk.
- **Pytest runs:** Pass `-s` to print grading diagnostics, rollout reports, and step-0 metrics to stdout. `tests/test_tinker_rl_step.py` writes Tinker artifacts (`train.html`, `metrics.jsonl`, etc.) into pytest's temporary directory (logged on the `Logging to: ...` line and retained for the 3 most recent pytest runs); use `elt-rl-train --log-path runs/<name>` to keep logs permanently.

---

## Additional Documentation
- [REWARD.md](REWARD.md) — Reward function design, anti-reward-hacking analysis, and grading diagnostics.
- [SETUP.md](SETUP.md) — Environment, Airbyte 1.5.1, Docker sources, Snowflake, and ground-truth setup.
