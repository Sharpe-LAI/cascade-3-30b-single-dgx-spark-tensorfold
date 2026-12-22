# Nemotron-Labs Cascade-3 30B-A3B on one DGX Spark / GX10 with TensorFold

Serve **Nemotron-Labs Cascade-3 30B-A3B** — NVIDIA's open-weight `nemotron_h` hybrid
Mamba-attention MoE — on a single NVIDIA DGX Spark / GX10 (GB10, SM12.1, 128 GB unified
memory) with the TensorFold native CUDA server, using a ModelOpt **NVFP4** conversion of the
official checkpoint (`sharpe-nl/Nemotron-Labs-Cascade-3-30B-A3B-NVFP4`, quantized from
`nvidia/Nemotron-Labs-Cascade-3-30B-A3B`).

This repository is an all-in-one recipe: Docker build, Hugging Face download, model
configuration, start/stop/status scripts, an OpenAI-compatible API, offline bundling, and
validation. Model weights are downloaded at runtime and are never stored in Git.

> **Compatibility note — why NVFP4.** Cascade-3's official checkpoint is plain BF16
> (`nemotron_h` hybrid Mamba-attention MoE). TensorFold's native Nemotron CUDA family does
> **not** serve a plain-BF16 `nemotron_h` checkpoint: it reads MLX affine 4/6/8-bit or NVIDIA
> ModelOpt (FP8/NVFP4/bf16) checkpoints and refuses a `config.json` with no quantization
> block. TensorFold's own release notes name this exact model and state it must be converted
> to `mlx-q4g64` or ModelOpt to serve. This recipe therefore points `MODEL_ID` /
> `MODEL_REVISION` at a **ModelOpt NVFP4 conversion**
> (`sharpe-nl/Nemotron-Labs-Cascade-3-30B-A3B-NVFP4`), which the native engine serves
> directly. The conversion is a community quantization of the official NVIDIA weights
> (OpenMDW-1.1); 4-bit is lossy, so outputs differ from BF16. This recipe is a community
> integration, not an official NVIDIA support statement. Cascade-3 has no built-in MTP head
> and no official drafter, so it defaults to plain decode (`DRAFTS=0`). NVIDIA's model card
> documents a reference vLLM setup (temperature 1.0, top_p 0.95, top_k disabled, 1M context).

## Contents

- [Requirements](#requirements)
- [Quick start](#quick-start)
- [Uninstall](#uninstall)
- [Configuration](#configuration)
- [Memory fit check](#memory-fit-check)
- [Start arguments](#start-arguments)
- [API access](#api-access)
- [Offline workflow](#offline-workflow)
- [Benchmarking](#benchmarking)
- [Measured results](#measured-results)
- [Validation](#validation)
- [Troubleshooting](#troubleshooting)
- [Versioning](#versioning)
- [Licenses](#licenses)

## Requirements

- One DGX Spark / GX10 with GB10 / SM12.1 and 128 GB unified memory.
- Linux on aarch64, Docker, and the NVIDIA Container Toolkit / runtime.
- An NVIDIA driver supported by the pinned TensorFold release (R580 or newer).
- ~30 GB free disk for the checkpoint (NVFP4), plus space for the Docker image.
- Network access to Hugging Face and the pinned build dependencies on the first run.

## Quick start

```bash
# Optional: print the exact command without building, downloading, or starting.
DRY_RUN=1 ./start.sh

# First run: build the image, download the checkpoint, start, and smoke-test.
./start.sh

# Later operations.
./status.sh
./start.sh restart
./stop.sh
```

- The API listens on `0.0.0.0:18300` and is reachable at `http://<spark-address>:18300/v1`
  **when an API key is supplied**. The local health check uses `http://127.0.0.1:18300`.
- The first build is slow because it compiles the SM12.1 CUDA kernels.
- The checkpoint is approximately **18.9 GiB** on disk (NVFP4).

## Uninstall

`./uninstall.sh` removes the resources this recipe owns: the container, the Docker image, the
downloaded model weights, and the state/log directories. It only touches resources created by
this recipe — **other Hugging Face models in the same cache are never removed**.

```bash
./uninstall.sh --dry-run   # preview what would be removed (removes nothing)
./uninstall.sh              # asks for confirmation before deleting
./uninstall.sh --yes        # skip the confirmation prompt
```

Options: `--keep-weights` keeps the ~18.9 GiB download for a later reinstall; `--keep-image`
keeps the Docker image. The CUDA kernel cache and any offline bundle files/directories are left
in place; the script prints their locations for optional manual cleanup.

## Configuration

Edit **`model-config.env`** to change the model and serving settings. It is gitignored
because it can hold an API key. A tracked template lives at `model-config.env.example`.

```bash
cp model-config.env.example model-config.env
# edit model-config.env, then:
./start.sh restart
```

**Precedence** (highest to lowest):

1. Environment variables, e.g. `PORT=19000 ./start.sh`.
2. `model-config.env` in the repository (or `.env` as a legacy fallback).
3. Built-in defaults in `scripts/config.sh`.

Select another file explicitly with `MODEL_CONFIG=/path/to/file ./start.sh`.

### Defaults

| Setting | Default | Notes |
|---|---|---|
| `MODEL_ID` | `sharpe-nl/Nemotron-Labs-Cascade-3-30B-A3B-NVFP4` | ModelOpt NVFP4 conversion of the official Cascade-3 checkpoint (see the compatibility note). |
| `MODEL_REVISION` | `d720a9d3bb238370426bed98c55678220b27a8ce` | Pinned snapshot; empty follows cached `main`. |
| `DRAFTS` | `0` | `0` plain decode (default — no MTP head, no drafter) · `dflash2` opt-in external drafter. |
| `DRAFTER_ID` | empty | No official Cascade-3 drafter; set only with `DRAFTS=dflash2`. |
| `DRAFTER_REVISION` | empty | Drafter snapshot revision. |
| `HOST` | `0.0.0.0` | Non-loopback bind requires an API key; use `127.0.0.1` for local-only. |
| `PORT` | `18300` | HTTP API port. |
| `SERVED_NAME` | `nemotron-cascade-3` | Model id advertised by the API. |
| `CONTEXT` | `1048576` | Prompt+reply window, 1–1048576; lower to save memory. |
| `PARALLEL` | `1` | Concurrent streams, 1–8; more streams use more memory. |
| `PROMPT_CACHE_GIB` | `16` | Prompt-cache budget in GiB. |
| `MAX_TOKENS` | `32768` | Default completion limit; requests may override. |
| `TEMPERATURE` | `1.0` | Default sampling temperature; `0` is greedy. |
| `TOP_P` | `0.95` | Default nucleus sampling (NVIDIA model card). |
| `TOP_K` | `0` | Default top-k; `0` disables it. |
| `TENSORFOLD_API_KEY` | empty | Empty generates a key on first real start. |
| `API_KEY_FILE` | `$HOME/.local/state/cascade-3-tf/api_key` | Generated key file, mode `600`. |
| `AUTO_GENERATE_API_KEY` | `1` | `1` generates a key for non-loopback binds. |
| `TENSORFOLD_MEMORY_RESERVE_GIB` | `8` | Memory reserve passed to TensorFold. |
| `HF_HUB_OFFLINE` | `0` | `1` forces offline and blocks repair. |
| `HF_TOKEN` | unset | Optional; a warning is shown if absent. |
| `WAIT_TIMEOUT` | `1800` | Health-check timeout (seconds). |
| `STOP_TIMEOUT` | `30` | Graceful stop timeout (seconds). |
| `FOREGROUND` | `0` | `1` follows logs and exits with the server. |
| `DRY_RUN` | `0` | `1` prints the Docker command only. |
| `PREPARE` | `auto` | `0` skips preparation; otherwise runs it. |
| `MEM_CHECK` | `1` | `1` runs the host memory preflight. |
| `MEM_NEED_GIB` | `90` | Estimated host memory needed by the preflight. |
| `HF_CACHE` | `$HOME/.cache/huggingface` | HF cache mounted read-only into the container. |
| `KERNEL_CACHE` | `$HOME/.cache/tensorfold-cascade-3` | CUDA kernel cache mounted at `/cache`. |
| `STATE_DIR` | `$HOME/.local/state/cascade-3-tf` | Locks, generated key, runtime state. |
| `LOG_DIR` | `$HOME/.cache/tensorfold-cascade-3/logs` | Archived container logs. |
| `CONTAINER_NAME` | `cascade-3-tf` | Docker container name. |
| `IMAGE` | `tensorfold-cascade-3:main-dcb3079-sm121` | Docker image name; leave unchanged. |
| `TF_REF` / `TF_SM` | `dcb30798…` / `121` | Pinned TensorFold commit and CUDA arch. |
| `BASE_IMAGE` | `nvcr.io/nvidia/pytorch:26.07-py3` | NVIDIA base image for the build. |

The full window plus one stream is the requested default. If the Spark runs out of memory,
lower `CONTEXT`, `PROMPT_CACHE_GIB`, or both. `MEM_CHECK=0` does not make an unfitting
configuration safe — see [Memory fit check](#memory-fit-check).

## Memory fit check

`scripts/check_memory.py` sweeps context window against concurrency (x1–x4 by default) and marks
each configuration with a green check (fits) or a red cross (does not fit), then recommends the
largest context that fits at the lowest concurrency. Because the KV cache scales with
context × parallel, the report shows how the largest usable context shrinks as concurrency rises.
It also sweeps the prompt-cache budget (8 GiB and 32 GiB around the 16 GiB default) at a fixed
context/concurrency, since the KV cache and prompt cache compete for the same memory. The
recommendation normally stays on the default cache budget; because Cascade-3's KV cache is
small (only 6 of its 52 layers are attention), at a tight target a reduced-cache sweep entry
can become the largest fitting context.
The estimate separates weights (the NVFP4 packed size, ~18.9 GiB), KV cache, prompt cache,
drafter, runtime overhead, and system reserve.

```bash
python3 scripts/check_memory.py                 # interactive; offers to write model-config.env
python3 scripts/check_memory.py --no-prompt     # report only
python3 scripts/check_memory.py --target-gb 100 # check a different capacity
python3 scripts/check_memory.py --json          # machine-readable output
```

When a configuration is recommended, the script offers to write it to `model-config.env`
(`CONTEXT`, `PARALLEL`, `PROMPT_CACHE_GIB`, `DRAFTS`). If that file already exists, the script
reads it and asks per setting — "Replace `CONTEXT=<existing>` with `CONTEXT=<recommended>`?" —
updating only the settings you accept and preserving comments and every other line. Use
`--write` to apply the four settings to an existing file without asking, or `--config-path` to
choose a different file.

`./start.sh` runs this check automatically the first time you start without a `model-config.env`
(interactive terminals only; skipped for `DRY_RUN=1` and non-interactive starts).

## Start arguments

Extra arguments are forwarded to `tensorfold-native serve` after the defaults, so later
values win:

```bash
./start.sh restart --context 262144
./start.sh restart --parallel 2 --prompt-cache-gib 8
DRAFTS=0 ./start.sh restart                 # plain decode (the default; no MTP head, no drafter)
DRAFTS=dflash2 ./start.sh restart           # opt-in external drafter (set DRAFTER_ID; not qualified on GB10)
FOREGROUND=1 ./start.sh                     # follow logs in the foreground
DRY_RUN=1 ./start.sh --context 65536        # print the Docker command only
```

## API access

For the default `HOST=0.0.0.0` a key is mandatory. If `TENSORFOLD_API_KEY` is empty, the
first real `./start.sh` generates a random key (Python `secrets`) and stores it in
`API_KEY_FILE` with mode `600`; the script never prints it. You can instead set a strong key
directly in `model-config.env` or the environment.

Clients send the key as a bearer token:

```bash
curl -s http://127.0.0.1:18300/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -H 'Authorization: Bearer <your-api-key>' \
  -d '{
    "model": "nemotron-cascade-3",
    "messages": [{"role": "user", "content": "Write a Python fibonacci function."}],
    "max_tokens": 512,
    "temperature": 1.0,
    "top_p": 1.0
  }'
```

For an OpenAI client use `base_url=http://<spark-address>:18300/v1`, model id
`nemotron-cascade-3`, and the same bearer key. For local-only access set `HOST=127.0.0.1`
in `model-config.env` and restart.

### Docker preparation separately

```bash
scripts/prepare.sh                 # build image and download weights
scripts/prepare.sh --image-only    # build only
scripts/prepare.sh --download-only # download only
scripts/prepare.sh --rebuild       # force an image rebuild
scripts/prepare.sh --cache-dir /path/to/cache   # use a non-default HF cache
```

The Dockerfile uses `nvcr.io/nvidia/pytorch:26.07-py3` and builds `tensorfold-native`
from TensorFold commit `dcb30798b53d3b49da5f5bf829f9460ad80c9dcc` with Zig 0.17.0 and
`nvcc` for SM12.1. The grammar library and notices come from the SHA-256-verified official
TensorFold v1.4.7 linux-aarch64 release. The image contains no model weights.

If no Hugging Face token is configured, `prepare.sh` warns before downloading. For faster
or less rate-limited downloads:

```bash
export HF_TOKEN=hf_your_token
# or: hf auth login
```

## Offline workflow

Use this when the target Spark has no internet access. Two steps: build one compressed
bundle on an online machine, then apply it on the offline device. The bundle contains only
the required HF `blobs`, `snapshots`, and `refs`, plus `image.tar` and `bundle.json`, using
gzip level 9 and excluding unnecessary cache metadata.

### Step 1 — Build the bundle (online machine)

```bash
scripts/prepare-offline.sh --output /path/cascade-3-offline.tar.gz
```

- The HF cache defaults to `./.offline-cache` in the invocation directory (not your home
  directory). Override with `--cache-dir /path/to/cache` (alias `--model-cache`).
- By default it downloads/repairs weights and builds a missing compatible image when Docker
  is available (on Linux; on macOS via Docker Desktop).
- To reuse an existing image archive instead:

  ```bash
  scripts/prepare-offline.sh \
    --image-archive /path/existing-image.tar \
    --output /path/cascade-3-offline.tar.gz
  ```

- `--skip-prepare` skips downloads/builds when the cache is already complete.

### Step 2 — Apply the bundle (offline device)

```bash
scripts/use-offline.sh --bundle /path/cascade-3-offline.tar.gz

# Or only unpack, validate, and load the image:
scripts/use-offline.sh --bundle /path/cascade-3-offline.tar.gz --prepare-only
```

The script safely extracts the bundle, validates every indexed shard, loads `image.tar` only
when needed, verifies image labels, and starts with `HF_HUB_OFFLINE=1 PREPARE=0`. It never
downloads weights, builds the engine, or contacts a registry. Extraction defaults to
`./.offline-bundle` in the invocation directory; reuse it for the same bundle or pass a new
`--work-dir`. The offline device needs Docker with the NVIDIA runtime and enough disk for
the extracted weights and image.

### Platform notes

- **The CUDA image is built automatically** when Docker is available. On Linux this is
  expected to work; on macOS it uses Docker Desktop. Docker Desktop caps its build VM at a
  few GiB, and the CUDA compile can run out of memory there, so `prepare.sh` serializes the
  build on macOS (`-j1`). If it still fails, raise the Docker Desktop memory limit
  (Settings → Resources), or build the image on Linux (e.g. on the Spark) and pass it with
  `--image-archive`, or supply a compatible local image.
- The shell wrappers run in Bash on macOS/Linux and in Git Bash or WSL on Windows. For
  native Windows, use Python 3 and call `scripts/offline_bundle.py create` directly; Docker
  Desktop is needed for `docker save`, or provide `--image-archive`.
- If neither the `hf` CLI nor Python `huggingface_hub` is installed, `prepare.sh` falls back
  to `scripts/hf_download.py`, which uses only the Python standard library for public
  repositories, supports resumable `.part` downloads, and writes the HF cache layout. For
  gated/private repositories install `hf` or `huggingface_hub` and set a token.
- **Progress:** downloads and bundling show an in-place bar (percentage, speed, ETA) on a
  terminal, or periodic lines when redirected to a log. Pass `--quiet` to
  `scripts/hf_download.py` or `scripts/offline_bundle.py create` to suppress it. Ctrl+C is
  safe; rerun to resume from `.part` files.

## Benchmarking

Run on the target Spark after starting the server; no arguments are required:

```bash
python3 tools/benchmark.py
```

Defaults: **prose and Python** decode workloads at concurrency **1, 2, 3, 4**, then prefill
at **4K, 8K, 16K, 32K, 64K, 128K**. Decode uses **3 repetitions** (median); prefill uses
**1 repetition**. Sampling is temperature **1**, thinking **on**, **top_k 20**. Headings
identify backend, drafting state, and workload:

```text
Decode (Nemotron-Labs Cascade-3 30B-A3B · tensorfold drafting off, Prose · temp 1 · thinking on · top_k 20)
Decode (Nemotron-Labs Cascade-3 30B-A3B · tensorfold drafting off, Python · temp 1 · thinking on · top_k 20)
```

- `--drafts on|off|both` selects TensorFold drafting modes; the default is `off` because
  Cascade-3 has no official drafter (`on`/`both` require a user-supplied `DRAFTER_ID`).
- `--workloads prose python` selects decode workloads (default both). The Python workload is
  a substantial TTL-cache implementation task with tests, typing, persistence, concurrency,
  and enough detail to generate a long completion.
- Prefill runs once per engine/drafting configuration, never once per decode workload.
- Default prefill contexts never exceed 128K; larger values require explicit `--contexts`,
  e.g. `--contexts 262144`.

### Parallel preflight check

Before benchmarking, the script reads the effective `--parallel` from the `cascade-3-tf`
container (falling back to `PARALLEL` in `model-config.env`/`MODEL_CONFIG`). By default it
requires that value to equal the **largest requested concurrency**. For the ×1–×4 report, set
`PARALLEL=4` and restart first; lower levels are valid subsets.

```bash
python3 tools/benchmark.py --concurrency 1 2 3 4   # fail clearly if unsuitable
python3 tools/benchmark.py --allow-larger-parallel  # permit a larger pool
python3 tools/benchmark.py --skip-parallel-check    # skip for a remote server
```

### Optional vLLM comparison

Provide working vLLM endpoints to add a baseline to the same Markdown report. Use separate
endpoints because vLLM drafting is configured server-side, not via the TensorFold request field:

```bash
python3 tools/benchmark.py \
  --url http://127.0.0.1:18300 \
  --model nemotron-cascade-3 \
  --api-key '<tensorfold-api-key>' \
  --vllm-url 'http://<vllm-drafts-on-address>:8000' \
  --vllm-no-drafts-url 'http://<vllm-drafts-off-address>:8000' \
  --vllm-model nemotron-cascade-3 \
  --runs 3
```

`--vllm-url` must be a working vLLM server **with drafting enabled**; `--vllm-no-drafts-url`
**with drafting disabled**. Use `--vllm-api-key` if required. The script does not start or verify vLLM;
both endpoints must already run the same model with comparable settings. No vLLM installation
is verified in this development environment.

Output is Markdown with columns **Concurrency, Aggregate tok/s, Per-stream tok/s, TTFT** for
decode and **Context, Prefill tok/s, TTFT, Prompt tokens** for prefill. Decode results appear
in separate Prose and Python tables per engine/drafting configuration. Paste new tables under
[Measured results](#measured-results).

Useful options:

```bash
python3 tools/benchmark.py                                        # defaults
python3 tools/benchmark.py --skip-prefill --concurrency 1 2 4     # quick decode-only
python3 tools/benchmark.py --workloads python --skip-prefill      # Python-only decode
python3 tools/benchmark.py --skip-decode --contexts 4096 8192 16384 --prefill-runs 1
python3 tools/benchmark.py --skip-decode --contexts 262144        # explicit large context
python3 tools/benchmark.py --label 'My model' --top-k 20 --no-thinking
```

`--container` changes the container inspected for the preflight check. `--runs N` sets decode
repetitions (default 3, median). `--prefill-runs N` sets prefill repetitions (default 1,
median). `--timeout` sets the per-request timeout. The full default prefill sweep is slow on a
1M-context model; start with a smaller `--contexts` list. If the API key was auto-generated,
pass it with `--api-key` or export `TENSORFOLD_API_KEY` first.

## Measured results

On a DGX Spark / GX10 serving the NVFP4 Cascade-3 checkpoint at revision `d720a9d3`
(ModelOpt NVFP4, 18.88 GiB) with the default serving settings (temperature 1.0, top_p 0.95,
thinking on, top_k 20, drafting off). Tables measured with `tools/benchmark.py`. Aggregate
is total completion tokens divided by wall time; per-stream is aggregate divided by
concurrency; TTFT is the mean time to the first streamed content/reasoning token. Prefill
tok/s is prompt tokens divided by TTFT. Decode results use the median of `--runs`; prefill
results use the median of `--prefill-runs`. If usage is omitted by a compatible server,
whitespace token count is a fallback. TensorFold drafting state is selected per request;
vLLM drafting state must be configured on its endpoint.

### Decode — Prose

| Concurrency | Aggregate tok/s | Per-stream tok/s | TTFT |
|---:|---:|---:|---:|
| ×1 | 55.4 | 55.4 | 29 ms |
| ×2 | 87.3 | 43.7 | 43 ms |
| ×3 | 114.4 | 38.1 | 58 ms |
| ×4 | 138.5 | 34.6 | 70 ms |

### Decode — Python

| Concurrency | Aggregate tok/s | Per-stream tok/s | TTFT |
|---:|---:|---:|---:|
| ×1 | 55.4 | 55.4 | 29 ms |
| ×2 | 88.1 | 44.0 | 42 ms |
| ×3 | 114.0 | 38.0 | 57 ms |
| ×4 | 137.7 | 34.4 | 69 ms |

### Prefill

| Context | Prefill tok/s | TTFT | Prompt tokens |
|---:|---:|---:|---:|
| 4K | 7,321.7 | 2.65 s | 19,390 |
| 8K | 10,092.3 | 3.95 s | 39,870 |
| 16K | 7,626.0 | 11.44 s | 87,214 |
| 32K | 5,196.1 | 35.70 s | 185,518 |
| 64K | 3,074.9 | 124.27 s | 382,126 |
| 128K | 1,304.4 | 618.25 s | 806,414 |

## Validation

Offline checks need no Docker, GPU, or model downloads:

```bash
python3 -m unittest discover -s tests -v
```

Against a running server (add `--api-key <your-api-key>` when required):

```bash
python3 tools/smoke.py --url http://127.0.0.1:18300
python3 tools/check.py --url http://127.0.0.1:18300 \
  --model nemotron-cascade-3 --drafted
```

`tools/check.py --drafted` compares greedy output with drafting enabled against
`draft: false`. It is a functional check, not a benchmark or a guarantee of bit-exact output
for every sampling configuration.

**Validation status:** the offline test suite and dry-run checks pass in the development
environment. The benchmark results above were supplied from a target run. This development
environment has no Docker or NVIDIA GPU, so no additional build, download, or serving run is
claimed here.

## Troubleshooting

```bash
docker logs -f cascade-3-tf
./status.sh
./stop.sh
```

- **Build or download fails:** check network access, the pinned revisions, and free disk.
- **Interrupted download:** run `scripts/prepare.sh` again. It validates every indexed shard,
  resumes missing files, and forces a fresh download only if normal repair is insufficient.
  If `HF_HUB_OFFLINE=1`, set it to `0` first so repair can reach the network.
- **Server exits during loading:** inspect the last 40 log lines and available memory.
- **Port already in use:** choose another `PORT` or stop the other service.
- **API authentication fails:** check `TENSORFOLD_API_KEY` and the generated `API_KEY_FILE`.
- **Server refuses the checkpoint at startup:** the native Nemotron family does not serve a
  plain-BF16 `nemotron_h` checkpoint. This recipe's default NVFP4 conversion is servable; if
  you pointed `MODEL_ID` at a plain-BF16 checkpoint, switch to an mlx-q4g64 or ModelOpt NVFP4
  conversion (see the compatibility note).
- **Drafting (`DRAFTS=dflash2`) is slow or fails:** Cascade-3 has no official drafter and
  DFlash-2 is not qualified on GB10; use `DRAFTS=0` (plain decode) while diagnosing the
  engine build.

## Versioning

This recipe follows [Semantic Versioning](https://semver.org/spec/v2.0.0.html). Notable changes
are recorded in [`CHANGELOG.md`](CHANGELOG.md) using the
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) format, and each release is tagged
`vX.Y.Z` in git.

## Licenses

The recipe code is provided under the MIT license in `LICENSE`. TensorFold is Apache-2.0; its
license, notices, and third-party notices are copied into the image. The NVIDIA base image and
its software remain under NVIDIA's terms.

The official model uses the **OpenMDW License Agreement, version 1.1 (openmdw-1.1)**, not
Apache-2.0. Review the model license before use, including its commercial restrictions. See
`NOTICE` and `CREDITS.md` for source links.
