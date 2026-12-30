# hypermesh-bench

Model and harness soak for Hypermesh host certification.

[Benchmark matrix](catalog/matrix.csv) covers the target systems and backends. Every row is private until a matching signed runtime and sustained physical result qualify it. The existing AGX harness remains the reference implementation.

Harness scripts are Apache-2.0. Model weights stay under their upstream licenses. Do not commit `.gguf` files.

## What this is

Hypermesh host certification covers a **host class + image + artifact + sustained envelope**, not TOPS.

- Peak bench alone fails. The pass is a sustained band after the box is hot.
- Loaders: `oci` | `gguf`. Default backend: `cuda-jetson` (alias `cuda-sm87`).
- First Full Model soak path: **OCI wrapper that contains the GGUF**, started with `docker run --runtime=nvidia` (never `--gpus`).
- Product default power: **30W (`nvpmodel` id 2)**. Do not default MAXN. A MAXN run is a separate labeled profile.
- First model: **Llama 3.1 8B Instruct Q4_K_M** (`llama-3.1-8b-q4`).
- 70B is conditional (`skip_on_oom: true`).

## Batch vs catalog

| Path | Role |
|---|---|
| [`models/agx64-batch12.yaml`](models/agx64-batch12.yaml) | **Bench matrix.** All 12 GGUFs to pull and soak. Hashes are pinned (HF LFS oids). |
| [`catalog/agx64.yaml`](catalog/agx64.yaml) | **Product-2 (Full Model) subset.** Rows the site may offer **after soak**, not before. |

The site must not sell a `catalog_id` until `status=certified` with a measured envelope and hashes. `llama-3.1-8b-q4` is `soak_pending`. Every other batch-12 id is `candidate`. See [catalog/README.md](catalog/README.md).

Host soak steps for AGX64-1: **[docs/PHASE1_SOAK.md](docs/PHASE1_SOAK.md)**. Automated entrypoint: `./scripts/phase1_soak.sh`. Host lab soak job mapping (job kind `path_b` today): **[docs/HOST_JOB.md](docs/HOST_JOB.md)**.

## Numbers policy

**tok/s is reported only when measured. TOPS is not tok/s.**

Unmeasured fields stay `null`. Third-party Jetson blog rates are other people's boxes — cite them only as citations, never copy them into `inference_sustained.*`. File sha256 pins are identity, not a speed claim.

The JetPack/L4T version recorded on the Fyber AGX is the only soak source of truth.

## Status

| Phase | Goal |
|---|---|
| **0** | Layout, schema, thin-v1 pack, batch-12 manifest, recipe stubs |
| **1** (this) | Pins + catalog + **Host-job-shaped soak entrypoint** for Llama 3.1 8B Q4_K_M — [docs/PHASE1_SOAK.md](docs/PHASE1_SOAK.md) |
| **2** | Run the 12-model batch at 30W; promote catalog rows only after soak |
| **3** | Optional serving / quality sidecars (not certification pass/fail) |
| **4** | Per-host store + portal dashboards (see [docs/DASHBOARDS.md](docs/DASHBOARDS.md)) |

Harness scripts still emit valid scorecards with null metrics until AGX64-1 measures them. No GPU CI. No measured envelope.

## How to run (AGX / JetPack host — not Alpine)

Follow [docs/PHASE1_SOAK.md](docs/PHASE1_SOAK.md) on AGX64-1. Preferred:

```bash
./scripts/phase1_soak.sh \
  --model-id llama-3.1-8b-q4 \
  --pack packs/thin-v1 \
  --out "out/$(hostname)-$(date +%Y%m%d)" \
  --loader gguf
```

`--stub` dry-run (no GPU) writes a schema-valid scorecard + `job_result.json` with nulls. Manual pieces:

```bash
git clone https://github.com/FyberLabs/hypermesh-bench
cd hypermesh-bench
python3 -m pip install -r requirements.txt

# Native llama.cpp (Phase 1) — or skip and use the OCI recipe
./recipes/gguf/build-llama-cpp-sm87.sh

# Product default power. Record whether jetson_clocks was enabled.
sudo nvpmodel -m 2
# sudo jetson_clocks   # optional; label the scorecard if used

# Pin from the batch-12 manifest (refuses TBD)
./recipes/gguf/pull-gguf.sh --model-id llama-3.1-8b-q4 --out /var/lib/hypermesh/models/

# --stub is the CI default. --execute runs llama-bench when the binary exists.
python3 harness/run_one.py --stub \
  --manifest models/agx64-batch12.yaml \
  --pack packs/thin-v1 \
  --model-id llama-3.1-8b-q4 \
  --out "out/$(hostname)-$(date +%Y%m%d)"

python3 harness/check_scorecard.py "out/$(hostname)-$(date +%Y%m%d)/llama-3.1-8b-q4/scorecard.json"
python3 harness/check_scorecard.py --path-b "out/$(hostname)-$(date +%Y%m%d)/llama-3.1-8b-q4/scorecard.json"
```

Batch (all 12, or `--first-only`):

```bash
python3 harness/batch_runner.py \
  --manifest models/agx64-batch12.yaml \
  --pack packs/thin-v1 \
  --out "out/$(hostname)-$(date +%Y%m%d)"
```

GGUF pull also accepts an explicit pin:

```bash
./recipes/gguf/pull-gguf.sh \
  --url "https://huggingface.co/bartowski/Meta-Llama-3.1-8B-Instruct-GGUF/resolve/main/Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf" \
  --sha256 7b064f5842bf9532c91456deda288a1b672397a54fa729aa665952863033557c \
  --out /var/lib/hypermesh/models/
```

Dry-run (no download):

```bash
./recipes/gguf/pull-gguf.sh --model-id llama-3.1-8b-q4 --dry-run
```

## Crawl new GGUFs

`harness/crawl_bench.py` lists **newly updated** repos from the Hugging Face publishers the host agent already allowlists, records a candidate ledger, fit-filters by class RAM, and calls `run_one` for one new `Q4_K_M` file when a lab node is configured. Metadata only: no weight download, no plane POST, no invented tok/s. See [docs/CRAWL_BENCH.md](docs/CRAWL_BENCH.md).

```bash
python3 harness/crawl_bench.py --repo-limit 1 --publishers bartowski --bench-limit 1
```

OCI thin runtime (preferred under ~9.9 GiB free — do not bake the GGUF):

```bash
docker run --rm --runtime=nvidia --network host \
  -e REQUIRE_BENCH=1 \
  -v /var/lib/hypermesh/models:/models:ro \
  -v /var/lib/hypermesh/out:/out \
  ghcr.io/hyperme-sh/llama-runtime:latest \
  llama-bench -m /models/Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf \
    -p 512,2048 -n 128 -r 5 -ngl 99 -fa 1
```

`image_hash` for `oci` is `repo@digest`, never a bare sha256. Same artifact on two images is two products.

## Layout

```
catalog/                # Product-2 sellable subset (after soak) — see catalog/README.md
packs/thin-v1/          # prompt pack + suite (512/2048 prefill, 128 gen, 30W)
schemas/                # Certification scorecard JSON Schema
models/                 # AGX batch-12 bench matrix (pinned sha256)
recipes/gguf/           # pull (accepts --model-id / --sha256) + sm_87 llama.cpp build
recipes/oci/            # Dockerfile + entrypoint + ghcr push
recipes/power/          # tegrastats sampler + wall-watt procedure
harness/                # phase1_soak, run_one, crawl_bench, llama-bench / TTFT
scripts/phase1_soak.sh  # Host-job-shaped CLI wrapper
out/                    # gitignored results — soaks and crawl ledger (CRAWL_BENCH.md)
docs/SCORECARD.md       # field SoT
docs/PHASE1_SOAK.md     # automated entrypoint + manual appendix
docs/HOST_JOB.md        # lab soak job → entrypoint; validation override consume-only
docs/CRAWL_BENCH.md     # new GGUF crawl → fit → run_one
docs/DASHBOARDS.md      # per-host / class UI notes (not this repo's job)
```

## Scorecard

See [docs/SCORECARD.md](docs/SCORECARD.md). Schema: [schemas/scorecard.schema.json](schemas/scorecard.schema.json).

Null-allowed metrics include `usable_ram_gib`, `ttft_ms_p50_after_throttle`, `decode_tok_s_p50_after_throttle`, `wall_watts_idle`, `wall_watts_load`, `image_hash`, `artifact_hash`, `power_mode`, `nvpmodel_id`, `device_id`, `class_id`, `catalog_id`, `harness.name` / `harness.version`, and `passed`.

`check_scorecard.py` validates shape. `--path-b` applies the certification rules (non-empty `image_hash`, no peak-only pass, unexpected reboot fails); the flag will be renamed `--certification`. Stubs are schema-valid and **not** certification green. `check_catalog.py` refuses TBD pins and a listed/certified catalog row without a measured envelope.

## SoT (do not contradict)

- [host-scorecard.md](https://github.com/FyberLabs/hypermesh-docs/blob/main/host-scorecard.md)
- [host-runtimes.md](https://github.com/FyberLabs/hypermesh-docs/blob/main/host-runtimes.md)
- [jobs-and-loaders.md](https://github.com/FyberLabs/hypermesh-docs/blob/main/jobs-and-loaders.md)
- [models.md](https://github.com/FyberLabs/hypermesh-docs/blob/main/models.md)
- [hardware-classes.md](https://github.com/FyberLabs/hypermesh-docs/blob/main/hardware-classes.md)
- [analytics.md](https://github.com/FyberLabs/hypermesh-docs/blob/main/analytics.md)

## Static analysis settings

`sonar-project.properties` excludes `results/`, which holds frozen records of measured runs (the driver scripts exactly as they ran), and ignores the path, argument and URL taint rules for `harness/*.py`, whose inputs come from the operator's own command line. The schema lint installs its dependencies wheels-only.

Use the PyYAML 6.0.5 wheels for the Python 3.12 Linux schema checks.

### Native decode scorecards

`python3 -m harness.native_decode < report.json` reads the JSON report from
Host `measure-certification --sustained` (Host #400). It writes a partial
`native-decode-scorecard-v1` to stdout. The p50 and p95 use only measured
decode repetitions after 600 seconds of warmup. Each Host sample includes
the same raw batch, so counting every raw row would repeat measurements and
include priming. The card preserves model and executable hashes and context
size. It copies `os`, `arch`, `started_at` and `completed_at` from Host, leaving
missing or malformed fields null. Platform names use Go target identifiers.
UTC timestamps retain up to nine fractional digits and cover the entire run including warmup.
If completion precedes the start, only `completed_at` becomes null. The
summary still uses the measured decode samples.
TTFT stays null. This summary neither verifies signatures nor assigns
a hardware class, a pass decision or a catalog entry.

For Linux reports, `power_thermals` counts the available Host sysfs thermal
zone readings once per batch. `max_observed_c` includes warmup, while
`measured_batch_end_c` uses only the final reading. Neither describes a
specific junction or continuous peak. Missing readings and wall power stay
null, including on Macs where this collector has no sysfs sensors.

Linux thermal zones may only cover CPU or ACPI sensors. The separate
`power_thermals.amdgpu` summary uses Host's optional `amdgpu_hwmon_max_c`
values across all AMD GPUs. It does not attribute readings to the selected
device or a junction. Missing or malformed readings leave gaps without
discarding decode measurements. Older reports have zero AMD GPU readings.

For native summaries, `inference_sustained.aggregate_decode_tok_s` divides
`measured_tokens` by `measured_decode_ns` converted to seconds. It excludes
loading, warmup and priming. For two 32-token samples lasting 800 and 400 ms,
the aggregate is 53.33 tokens/s while the median sample rate is 60 tokens/s.

### Find candidate matrix rows for a native report

`python3 -m harness.native_candidates < report.json` writes the scorecard
and matching chat GGUF rows from `catalog/matrix.csv`. Matching uses Host's
detected `system_id`, backend, model SHA-256 and context size. Reports without
a detected system still yield a scorecard with an empty candidate list.
Candidates keep their original status. This comparison does not verify runtime
signatures, power settings, hardware eligibility or physical qualification.

`available_context_tokens` lists the matrix contexts for the same system,
backend and GGUF hash. A 16,384-token report can therefore show 4,096 as
an available context while returning no candidates. Only exact contexts
match. ROCK 5 ITX+ rows require the specific `radxa-rock-5-itx-plus` ID.

Host maps the shared device-tree name `Radxa ROCK 5 ITX` to the ITX+
benchmark group. A candidate match cannot distinguish board revisions.
Older family-only reports stay in the ROCK 5 group. The native matrix
unit test checks lookup for each pinned GGUF chat row using synthetic
inputs. It does not run the models or qualify the hardware.

### Prepare native measurement inputs

`python3 -m harness.native_plan` prints JSON for pinned native chat GGUF
loads. Use `--system amd-ryzen-ai-max-395` to select one benchmark system.
Each entry preserves the source row and its status. The `wrapper_args` array
contains the first three arguments for Host's sustained native wrapper.
The model hash belongs to the GGUF. The runtime executable needs its own
independently verified hash. The plan does not download files, run workloads,
establish runtime availability or change catalog status.
