# OpenTelemetry export design (draft v0.4)

**Status:** for review (v0.2, 2026-12-25: spool-directory handoff instead of HTTP POST; v0.3: comparison
with how Fleet Intelligence hands off data, §2; v0.4: `--no-duckdb` and the other agent flags, §2). Nothing here
is implemented yet; the POC still POSTs one JSON profile per 5 s window (see [system design](system-design.md) §4
and [`poc/agent/NvgxFleetSink.h`](../poc/agent/NvgxFleetSink.h)).

This document proposes changing what ProfileSink sends from **one JSON blob per window** to
**OpenTelemetry (OTLP) metrics plus one small log record per window**, and shipping them the way NVIDIA
Fleet Intelligence ships its node telemetry: node agent → local OpenTelemetry Collector → gateway →
backend. One difference at the first hop: the agent hands data to the local collector through a **spool
directory** instead of sending OTLP over HTTP (§2). It covers the transport, the attributes, the metric
list, the per-kernel histograms, the log record, and what changes in the [system](system-design.md) and
[data](data-design.md) designs.

Only the field list comes from the current code. Volumes are estimates to check against a POC run.

## 1. Why

- **Reuse a proven shape.** NVIDIA Fleet Intelligence (docs: <https://docs.nvidia.com/fleet-intel/overview>)
  uses the same pattern for fleet GPU telemetry:
  - its host agent ([`fleet-intelligence-agent`](https://github.com/dsx-ai-factory/fleet-intelligence-agent),
    built on `leptonai/gpud`) sends telemetry "to OpenTelemetry-compatible endpoints via OTLP over HTTP";
  - its out-of-band collector ([`fleet-intelligence-oob-collector`](https://github.com/dsx-ai-factory/fleet-intelligence-oob-collector))
    exports metrics and logs through an authenticated OTLP gateway that owns the backend credentials;
  - job identity travels as a separate identity metric (§4).
- **Standard metric types instead of a private JSON schema.** Gauges, delta sums and exponential
  histograms are understood by any OTLP backend (ClickHouse, Prometheus-compatible stores, vendors).
- **No custom code on the fleet side.** A stock OpenTelemetry Collector does batching, retry, disk queue,
  mTLS and routing.
- **One pipeline for more signals.** The same local collector can scrape `dcgm-exporter` and push DCGM
  metrics too, which removes the only fleet-to-node pull in the system design (Prometheus scraping).

**What is out of scope:** the OTel *Profiles* signal. It is built for sampled CPU stack traces
(pprof-style), not GPU kernel aggregates, and it is not stable yet.

## 2. Transport

ProfileSink (C++, inside the agent) and the OpenTelemetry Collector (Go, the stock `otelcol-contrib`
binary, configuration only) are separate processes. **They exchange data through a spool directory, not
over the network:** ProfileSink writes one OTLP JSON file per window, and the collector tails the
directory with the contrib `otlpjsonfile` receiver.

```text
GPU NODE  (one agent per node; it covers all GPUs on the node)
│
│  ring buffers in host RAM  ──PULL: snapshot every 5 s──►  nvgx-agent (fork of nvtrace_continuous_export)
│                                                             TableExporter → ~30 tables → ProfileSink
│                                                                                            │
│  ProfileSink (C++), every 5 s:                                                             │
│    1. write   /var/lib/nvgx/spool/.tmp/w-<window_start>.json   (OTLP JSON, all GPUs) ◄─────┘
│    2. rename  → /var/lib/nvgx/spool/w-<window_start>.json      (atomic: readers never see half a file)
│    3. if the spool exceeds its cap (~1 GiB), delete the oldest files
│                                        │
│                                        │ local disk (no socket, no port)
│                                        ▼
│  OTel Collector (Go), AGENT mode
│    otlpjsonfile receiver: include spool/*.json, poll every 200 ms, delete after read,
│                           read position kept in file_storage
│    → batch (1 s or 1 MB) → on-disk sending queue (file_storage, ~1 GiB) → retry forever
│                                        │
└────────────────────────────────────────┼──────────────────────────────────────────────────────────
                                         │ PUSH: OTLP/HTTPS, protobuf, compressed, mTLS
                                         ▼
FLEET SIDE
│  OTel Collector, GATEWAY mode: auth, schema check, stamps node identity
│    → Kafka (nvgx.otlp-metrics, nvgx.otlp-logs; key gpu_uuid)
│    → OTel Collector ingester → ClickHouse → Grafana, dashboard, alerts
```

| Hop | Mode | Details |
|---|---|---|
| Ring buffers → agent | pull | Snapshot every 5 s, in-process (unchanged) |
| ProfileSink → spool directory | write | One file per window holding every GPU's metrics and log records (OTLP JSON: a `resourceMetrics` / `resourceLogs` entry per GPU). Written to `.tmp/`, then renamed into the spool. No opentelemetry-cpp, protobuf, curl or socket code in the C++ fork |
| Spool directory → local collector | read | `otlpjsonfile` receiver (metrics and logs), polls every 200 ms, deletes each file after reading it, stores its read position in `file_storage` |
| Local collector → ingest gateway | push | OTLP/HTTPS (protobuf, compressed) with mTLS; batching, on-disk queue and retries come from the collector |
| Ingest gateway → Kafka | push | Stock collector `kafka` exporter, OTLP protobuf messages, key `gpu_uuid` |
| Kafka → ClickHouse | pull | Stock collector (`kafka` receiver → `clickhouse` exporter); see §8 |

**Why a spool directory instead of an HTTP POST from ProfileSink:**

- **No network code in the C++ fork.** The POC's HTTP sender thread, its retries and its in-memory queue go
  away; ProfileSink only writes and renames files.
- **The spool is a durable buffer.** If the collector is down or restarting, files accumulate and are read
  when it comes back. Data survives agent and collector restarts (the POC's in-memory queue does not).
- **Full decoupling.** Either process can restart independently, and the agent's snapshot loop never waits
  on the collector.
- **Access by file permissions** instead of a loopback port any local process can reach.

**Alternatives considered:**

| Option | Why not |
|---|---|
| HTTP POST to `127.0.0.1:4318` (the first draft) | Network code, retries and a non-durable queue in the C++ agent |
| Shared-memory ring buffer | No stock collector receiver: needs a custom Go receiver (custom `ocb` build) and a ring format shared by C++ and Go. Buys no speed at one few-KB handoff per 5 s |
| Named pipe (FIFO) | The contrib `namedpipe` receiver handles logs only, not metrics. The writer blocks or fails while the collector is down, so the agent needs its own queue again |
| Unix-domain socket | The collector's gRPC servers can listen on `transport: unix`, but OTLP/gRPC needs a heavy C++ library; still a client-server exchange |
| Read the local DuckDB and send it via OTel | No stock receiver, raw tables instead of aggregates, one writer per file; see "DuckDB off in the fleet" below |

**Two buffers, stacked:**

| Outage | Absorbed by | Capacity | Survives restart? |
|---|---|---|---|
| Collector down | Spool directory (ProfileSink deletes the oldest files beyond the cap) | ~1 GiB ≈ 9 h for 8 GPUs (estimate: ~20 KB of OTLP JSON per GPU per window ≈ 32 KB/s) | ✅ |
| Gateway, network or Kafka down | Collector's on-disk sending queue | ~1 GiB, set by `queue_size` with `sizer: bytes` (protobuf is smaller than JSON, so likely a day or more; to measure) | ✅ |

When both are full, the oldest windows are dropped first; the newest data is kept.

**Collector configuration (local, agent mode), sketch:**

```yaml
extensions:
  file_storage/nvgx:
    directory: /var/lib/nvgx/otelcol
    timeout: 10s

receivers:
  otlpjsonfile:
    include: [/var/lib/nvgx/spool/*.json]     # .tmp/ is not matched
    start_at: beginning
    poll_interval: 200ms
    delete_after_read: true                   # needs feature gate filelog.allowFileDeletion
    storage: file_storage/nvgx                # read position survives restarts

processors:
  batch: { timeout: 1s, send_batch_max_size: 8192 }

exporters:
  otlphttp:
    endpoint: https://ingest.example:4318
    compression: zstd
    tls: { cert_file: ..., key_file: ..., ca_file: ... }    # mTLS
    sending_queue:
      storage: file_storage/nvgx              # on-disk queue (the default queue is in memory only)
      sizer: bytes
      queue_size: 1073741824                  # 1 GiB
    retry_on_failure:
      max_elapsed_time: 0                     # default 300s drops data after 5 minutes of failures

service:
  extensions: [file_storage/nvgx]
  pipelines:
    metrics: { receivers: [otlpjsonfile], processors: [batch], exporters: [otlphttp] }
    logs:    { receivers: [otlpjsonfile], processors: [batch], exporters: [otlphttp] }
```

Run with `--feature-gates=filelog.allowFileDeletion`. Sources: the collector's `exporterhelper` README
(sending queue and retry defaults; component stability beta) and the contrib `otlpjsonfile` receiver
README (stability **alpha** for metrics and logs).

### Prior art: how Fleet Intelligence hands off data

Fleet Intelligence does **not** use a spool. Its agent POSTs directly, and nothing in its path keeps data
through an outage longer than a few minutes. Read from the public source of
[`fleet-intelligence-agent`](https://github.com/dsx-ai-factory/fleet-intelligence-agent) (commit `dc1f931`)
and [`fleet-intelligence-oob-collector`](https://github.com/dsx-ai-factory/fleet-intelligence-oob-collector),
December 2026:

| Stage | Fleet Intelligence | nvgx (this design) |
|---|---|---|
| Agent → next hop | Agent (Go) POSTs OTLP protobuf over HTTP every **1 min**, to the backend or an in-cluster gateway | ProfileSink (C++) writes one OTLP JSON file per **5 s** window into a spool directory |
| Local store | SQLite, 30 s samples, kept 24 h. A store for local queries, **not a send queue**: each export reads only the last 1 min | The spool directory *is* the send queue: a file is deleted only after the collector has read it |
| Agent retries | 3 attempts, 5 s apart (`Retry-After` honored up to 60 s), only on network errors and HTTP 429/5xx; one token refresh on 401 | None needed in the agent; the collector reads the files whenever it is up |
| Failed window | The agent keeps no record of what it sent. A minute that fails all retries is **never re-sent**, although it stays in SQLite for 24 h | Stays in the spool until read (up to the ~1 GiB cap ≈ 9 h) |
| Collector / gateway queue | Gateway Deployment (2 replicas) using FI's own collector build. `sending_queue` 192 MiB per signal, **in memory**: the build has no `file_storage` extension, so the queue can't go on disk. `retry_on_failure.max_elapsed_time: 300s` | Local collector with an on-disk `sending_queue` (`file_storage`, ~1 GiB) and retries that never give up (`max_elapsed_time: 0`) |
| Survives a restart or an outage over 5 min? | ❌ (lost in the in-memory queue and the one-minute read window) | ✅ (spool, then the disk queue) |
| Offline mode | A separate manual mode that writes CSV/JSON files instead of POSTing. It is not a fallback when sending fails | n/a |

The out-of-band collector (Rust, reads BMCs) uses the same gateway settings: 192 MiB in memory, 300 s.

**Why the two designs differ.** Fleet Intelligence ships *state* that gets measured again: if one minute of
GPU health is lost, the next minute replaces it, so a small gap is cheap and the agent stays simple. An
nvgx window is an *event* that can't be measured again: a one-off set of kernel histograms and GPU-time
counters. A lost window is a permanent hole in percentiles and GPU-time totals, so nvgx needs durable
buffers at both hops.

**What we copy from Fleet Intelligence:** a thin node agent; OTLP to a collector or gateway that owns
authentication, batching and retries; the resource attributes and identity metric (§3, §4).
**What we do differently:** the spool directory and the on-disk collector queue. The price is depending
on the alpha `otlpjsonfile` receiver and on `file_storage`, both of which Fleet Intelligence avoids
(open question 6).

### DuckDB off in the fleet: `--no-duckdb`

**DuckDB is not needed in the fleet.** NVIDIA's `DuckDbTableSink` stores the full raw tables locally for
debugging; it plays no part in delivery, grows ~6 GB/hour with NVTX rows, and slowed snapshot export from
0.1–0.6 s to 2.8–3.8 s after an hour in the POC. Raw detail in the fleet comes from trace captures cut
from the ring buffer instead. Today the patch ([`poc/agent/apply_fleet_patch.py`](../poc/agent/apply_fleet_patch.py))
always writes DuckDB through a TeeSink, so the patch gets a new flag:

| Flag (added by the patch) | Default | Behaviour |
|---|---|---|
| `--spool-dir DIR` | empty = off | ProfileSink writes one OTLP JSON file per window into `DIR` (§2). Replaces the POC's `--fleet-url` |
| `--spool-max-bytes N` | 1 GiB | Spool cap; beyond it ProfileSink deletes the oldest files and counts them in `nvgx_agent_spool_dropped_windows` (§7) |
| `--no-duckdb` | off = DuckDB written as today | Snapshots go only to ProfileSink: the DuckDB database is never opened or created, and `--output-dir` holds only trace captures |

Rules:

- **Fleet nodes run `--spool-dir /var/lib/nvgx/spool --no-duckdb`.** Development boxes leave `--no-duckdb`
  off and keep the local DuckDB for debugging; the spool output is the same either way.
- **`--no-duckdb` without `--spool-dir` is a startup error**, since snapshots would go nowhere.
- **Without either flag the binary behaves like stock** `nvtrace_continuous_export` (same rule as the
  POC's empty `--fleet-url`).
- **Implementation:** the TeeSink's type is fixed at compile time, so it gets a runtime switch that skips
  the DuckDB branch, and the patch skips the code that opens the database file. As with the existing edits,
  each new edit anchors on exact upstream text and fails loudly if the SDK source differs.

**Why not read the local DuckDB and send that via OTel** (the Fleet Intelligence pattern of a local store
plus an exporter, with a "last sent" marker added):

- **No stock reader.** The collector's `sqlquery` receiver has no DuckDB driver and makes only gauges and
  sums, not exponential histograms; it would need a custom receiver.
- **Wrong data.** DuckDB holds NVIDIA's ~30 raw tables, not per-window aggregates. A reader would repeat
  ProfileSink's logic (families, phases, histograms, top 20) in another language.
- **One writer per file.** A DuckDB file is written by one process at a time; an outside reader can't open
  it while the agent writes. The reader would have to live inside the C++ agent, which brings back the
  network code, or the file would have to be rotated, which makes it a spool with big files.
- **Slow and large** (numbers above).

A local DuckDB on a development box could still be a source for rebuilding lost windows after a very long
outage; that is not planned.

## 3. Attributes

Every unique combination of *metric name + resource attributes + data point attributes* is one time
series. Attributes that change over time (a new job, a restart) create new series ("churn"). That is
harmless in ClickHouse and expensive in Prometheus-style stores, which index every series.

**Resource attributes (on every metric and log):**

| Attribute | Example | Notes |
|---|---|---|
| `node` | `gpu-node-0042` | Host name; the ingest gateway can overwrite it with the mTLS identity |
| `gpu_uuid` | `GPU-5f3c…` | Primary identity of every series |
| `gpu` | `0` | Index on the node |
| `chip` | `gb10` | From the SDK's metric config |
| `role` | `TP rank 0 of 2` | Optional free text (today's `NVGX_FLEET_ROLE`) |
| `service.name`, `service.version` | `nvgx-agent`, `0.1.0` | OTel conventions |

**Never on metrics:** `job_id`, `pod`, `container` (they change every job, so §4 carries them) and process
IDs (they change on every restart and mean nothing across nodes).

**Data point attributes** are only small, fixed sets of values:

| Attribute | Values |
|---|---|
| `family` | `gemm`, `flash_attention`, `pytorch_native`, `flashinfer_sampling`, `vllm_custom`, `other`, `unresolved`, `nccl` |
| `phase` | `prefill`, `decode`, `mixed`, `unattributed` |
| `direction` | `h2d`, `d2h`, `d2d` |
| `kernel_hash`, `kernel` | Only on the per-kernel histogram, at most 21 values per GPU (§6) |

## 4. Identity metric: GPU → workload

The same pattern as Fleet Intelligence's `fleetint_gpu_workload_info`, which follows the dcgm-exporter
HPC job-mapping convention:

```text
nvgx_gpu_workload_info{gpu_uuid="GPU-5f3c…", workload_source="hpc", workload_id="123456",
                       pod="", container=""} = 1
```

- A gauge with value 1, one data point per window for each active GPU-to-workload mapping (a GPU shared
  by several workloads gets several points; an idle GPU gets none).
- `workload_source`:
  - `hpc`: Slurm prolog and epilog hooks write GPU-to-job mapping files, as dcgm-exporter expects;
  - `k8s`: the kubelet pod-resources API gives the pod and container of each GPU.
- Queries join any metric to its workload on `gpu_uuid` and time. Job metadata that the node doesn't know
  (model, version, team) still comes from the scheduler sync into `jobs` ([data design](data-design.md) §1).

## 5. Metrics

Names use the `nvgx_` prefix and snake_case, with the unit as a suffix, like Fleet Intelligence's
`fleetint_hw_*` names and today's JSON fields. The OTel `unit` field is set as well.

**Time and temporality.** Every data point covers one window: `start_time_unix_nano` = window start,
`time_unix_nano` = window end. Sums and histograms use **delta** temporality (counts within the window);
gauges hold the window's value. A Prometheus-style backend would need the collector's
`deltatocumulative` processor; ClickHouse stores deltas as they are.

**Not sent, computed in ClickHouse:** all percentiles (from the histograms) and all per-second rates
(from the delta sums). Today's `launch_to_start_ms_p50/p95`, `launches_per_s` and `api_calls_per_s`
go away.

### Gauges

| Metric | Unit | Today's JSON field |
|---|---|---|
| `nvgx_gpu_busy_pct` | `%` | `attribution.gpu_busy_pct` |
| `nvgx_tiny_kernel_share_pct` | `%` | `kernels.tiny_kernel_share_pct` |
| `nvgx_graph_share_pct` | `%` | `kernels.graph_share_pct` |
| `nvgx_cpu_sync_wait_pct` | `%` | `launch_path.cpu_sync_wait_pct` |
| `nvgx_copy_time_pct` | `%` | `memory.copy_time_pct` |
| `nvgx_sm_util_pct` | `%` | `counters.sm_util_pct` |
| `nvgx_tensor_active_pct` | `%` | `counters.tensor_active_pct` |
| `nvgx_api_threads` | `{thread}` | `launch_path.api_threads` |
| `nvgx_oldest_running_kernel_ms` | `ms` | planned (`profiles.oldest_running_kernel_ms`, hang detection) |

### Sums (delta, monotonic)

| Metric | Attributes | Unit | Today's JSON field |
|---|---|---|---|
| `nvgx_kernel_launches` | none | `{launch}` | `kernels.launches` |
| `nvgx_api_calls` | none | `{call}` | derived from `launch_path.api_calls_per_s` |
| `nvgx_kernel_time_ms` | `family` | `ms` | `attribution.by_kernel_family_ms` |
| `nvgx_phase_kernel_time_ms` | `phase` | `ms` | `attribution.by_phase_ms` |
| `nvgx_phase_nccl_time_ms` | `phase` | `ms` | `attribution.by_phase_nccl_ms` |
| `nvgx_tokens` | `phase` (`prefill`, `decode`) | `{token}` | `phase_tokens` |
| `nvgx_steps` | `phase` (`prefill`, `decode`, `mixed`) | `{step}` | `phase_steps` |
| `nvgx_copy_bytes` | `direction` | `By` | `memory.h2d_bytes`, `d2h_bytes`, `d2d_bytes` |
| `nvgx_copies` | none | `{copy}` | `memory.copies` |
| `nvgx_tiny_copies` | none | `{copy}` | `memory.tiny_copies` |

### Exponential histograms (delta, microseconds)

| Metric | Attributes | Today's JSON field |
|---|---|---|
| `nvgx_nccl_kernel_duration_us` | `phase` | `histograms.nccl_kernel_us` |
| `nvgx_step_duration_us` | `phase` (3) | `histograms.step_us` |
| `nvgx_step_interval_us` | `phase` (3) | `histograms.step_interval_us` |
| `nvgx_launch_to_start_us` | none | `histograms.launch_to_start_us` |
| `nvgx_sync_wait_us` | none | `histograms.sync_wait_us` |
| `nvgx_kernel_duration_us` | `kernel_hash`, `kernel` | `kernels.top` (§6) |
| `nvgx_nccl_collective_duration_us` | `coll`, `size_band`, `proto` | planned NCCL Inspector section ([data design](data-design.md) `nccl_stats`) |

**Mapping from today's buckets.** The sink already uses fixed log2 buckets in µs: bucket *i* holds
[2^*i*, 2^(*i*+1)) µs, bucket 0 also holds < 1 µs, the last bucket (*i* = 20) everything ≥ 2^20 µs
(~1 s). An OTel exponential histogram at **scale 0** has base 2, so the mapping is direct:
`positive.offset = 0`, `positive.bucket_counts` = today's array.

- Edge rule: OTel buckets are (lo, hi], ours are [lo, hi). Only values exactly on a power of two move one
  bucket over; with nanosecond inputs that is negligible.
- `count`, `sum`, `min` and `max` are set from exact values, not from the buckets, so totals (for example a
  kernel's GPU time) stay exact.
- Exponential histograms are sparse, so the 1 s cap could be lifted at no cost for metrics where long
  values matter (NCCL waits during a hang). Open question in §10.
- Histograms with the same scale add bucket by bucket across windows, GPUs and nodes, as today.

## 6. Per-kernel histograms (top 20)

`nvgx_kernel_duration_us{kernel_hash, kernel}` gives each selected kernel's duration distribution. Its
`count` is the number of launches and its `sum` the GPU time, so separate launch and time metrics per
kernel are not needed. It catches regressions that totals hide ("this GEMM got 15% slower on half the
fleet after a driver update").

Today the sink sends the top 5 names per window with launches and time; the data design assumes 20.

| # | Problem | Rule |
|---|---|---|
| 1 | **Gaps.** A kernel ranked #19 in one window and #21 in the next disappears, leaving holes and low totals | Rank by **cumulative GPU time over a rolling window** (proposed: 60 s), not per 5 s window. Once in the set, a kernel **stays for N windows** (proposed: 12 = 1 min) even if it drops out of the top 20. A steady workload keeps a stable set |
| 2 | **Totals stop adding up** | One extra series `kernel_hash="0"`, `kernel="__other__"` holds everything outside the set, so per-kernel sums equal `nvgx_kernel_time_ms` summed over families |
| 3 | **Names are huge.** Mangled CUTLASS and templated names run to hundreds of characters | Attribute `kernel` = the short name the sink already computes (`flash::flash_fwd_splitkv_kernel`); `kernel_hash` = 64-bit hash of the full name (16 hex digits), which is the series identity. Full names go out once through the log (§7) |
| 4 | **Ranking criterion** | GPU time (`sum`), not launches: time is what regresses and what costs money |

- **Scope:** the set is per GPU, across the processes on that GPU (process is not an attribute).
- **Size:** at most 21 series per GPU. The set changes only when the workload changes; fleet-wide maybe
  a few thousand distinct hashes.
- **Agent cost:** one 21-bucket counter array per distinct kernel seen in the rolling window.

## 7. Per-window log record

One OTLP log stream for what isn't a number. Same resource attributes as the metrics; `event_name`
tells the record types apart.

| `event_name` | When | Body |
|---|---|---|
| `nvgx.window` | Every window | `window_start`, `window_end`, `verdict`, `verdict_version`, `snapshot_number` |
| `nvgx.kernel_name` | When a kernel first enters the top-20 set since agent start, and again every hour | `kernel_hash`, `kernel`, `name` (full) |
| `nvgx.trace_file` | When a capture is uploaded | Trace-file pointer and metadata (today's `nvgx.trace-files` claim-check message) |

The verdict stays computed on the node, as today; the raw numbers behind it are in the metrics of the same
window, joined on `gpu_uuid` and `window_start`.

**Agent self-telemetry** (today's `agent.ingest_ms`, `queued`, `sent_utc_ns`) becomes ordinary metrics:
`nvgx_agent_ingest_ms` (gauge), `nvgx_agent_spool_bytes` (gauge), `nvgx_agent_spool_dropped_windows`
(sum: windows deleted because the spool hit its cap).

## 8. Changes to the system and data designs

To make once this draft is accepted:

| Document | Section | Change |
|---|---|---|
| [system-design.md](system-design.md) | §1, §4 push/pull table | ProfileSink → local collector: a spool directory of OTLP JSON files (metrics + logs) read by the `otlpjsonfile` receiver, instead of an HTTP POST of "OTLP logs or our JSON as-is"; Vector drops out of the local-collector choice |
| | §1 | DuckDbTableSink: off in the fleet with `--no-duckdb` (§2); development boxes keep it for debugging |
| | §1 | Agent command line in the fleet: `--spool-dir /var/lib/nvgx/spool --no-duckdb` instead of `--fleet-url` |
| | §4 | DCGM: the local collector scrapes `dcgm-exporter` and pushes; Prometheus no longer pulls from the VMs |
| [data-design.md](data-design.md) | §2 Kafka topics | `nvgx.profiles` → `nvgx.otlp-metrics` and `nvgx.otlp-logs` (OTLP protobuf, key `gpu_uuid`); `nvgx.trace-files` folds into `nvgx.otlp-logs` |
| | §3 ClickHouse | The `clickhouse` exporter writes its standard tables (`otel_metrics_gauge`, `otel_metrics_sum`, `otel_metrics_exponential_histogram`, `otel_logs`). `profiles`, `kernel_stats`, `nccl_stats` and `kernel_names` become materialized views over them, one row per `(gpu_uuid, window_start)` as before |
| | §3 | A SQL function turns scale-0 bucket arrays into percentiles (bucket *k* upper bound = 2^(offset+*k*+1) µs) |
| | §4 Volumes | Recompute with the numbers in §9 |

## 9. Volume estimate

Data points per GPU per 5 s window:

| Group | Points |
|---|---|
| Gauges | 9 |
| Sums (with attribute values expanded) | 1 + 1 + 8 + 4 + 4 + 2 + 3 + 3 + 1 + 1 = 28 |
| Latency histograms (4 + 3 + 3 + 1 + 1) | 12 |
| Per-kernel histograms (20 + `__other__`) | 21 |
| NCCL collective histograms (multi-GPU jobs) | ~6 |
| Identity metric | 1 |
| **Total** | **~77** |

- **Fleet rate:** 77 / 5 s × 10,000 GPUs ≈ **150,000 data points/s**, plus 2,000 log records/s. The data
  design's current estimate is ~64,000 inserted rows/s, so ClickHouse insert volume roughly doubles,
  still well within one cluster.
- **Spool (local disk):** OTLP JSON is verbose, estimated 15–25 KB per GPU per window: ~32 KB/s or
  ~2.8 GB/day written for an 8-GPU node, each file deleted within a second of being written unless the
  collector is down.
- **Wire size:** protobuf with compression on the network should land near today's ~3 KB per GPU per
  window. To measure.
- **Prometheus-style backend (if ever added):** ~77 series per GPU plus explicit buckets if histograms are
  converted, ~1–2 M active series for 10,000 GPUs. Manageable because job IDs are not on the series.

## 10. Open questions

1. **Stickiness defaults** for the top-20 set: 60 s rolling ranking window, 12 windows (1 min) of
   membership. Check against the seeded `mixed` workload (regime changes every few minutes).
2. **Top-20 scope:** per GPU (this draft) or per process. Per process would need a process attribute
   (by name, not PID) and allow up to 21 series per process.
3. **Histogram range:** keep the 2^20 µs (~1 s) cap everywhere, or extend it for NCCL and sync waits.
4. **Workload join source:** `nvgx_gpu_workload_info` from the node versus the scheduler sync into `jobs`.
   This draft keeps both: the info metric for the GPU-to-job mapping, `jobs` for metadata.
5. **Kafka in the middle:** keep it (replay, several consumers, buffering ClickHouse outages) or let the
   gateway write to ClickHouse directly at first.
6. **`otlpjsonfile` is alpha.** Pin the collector version and test upgrades. Fallback if it breaks or
   changes: a small custom Go receiver for the same spool format (custom `ocb` build); the C++ side stays
   unchanged.
7. **Spool granularity and cap:** one file per window per node (this draft, ~17,000 files a day, deleted
   after reading) or per GPU; spool cap size (1 GiB ≈ 9 h of collector downtime).
8. **DCGM profiling fields** (for example `DCGM_FI_PROF_SM_ACTIVE`) need the same GPU performance-monitor
   counters as the Nsight Perf SDK for AI. On traced nodes, scrape only DCGM device fields (power,
   temperature, clocks, memory, Xid).

## 11. Effort estimate (to POC parity)

| Work | Estimate |
|---|---|
| OTLP/JSON writer for metrics and logs in `NvgxFleetSink.h`, top-20 selection with stickiness, `__other__`, kernel hashes; spool writer (write, rename, cap) replacing the HTTP sender; patch flags `--spool-dir`, `--spool-max-bytes`, `--no-duckdb` (§2) | ~400 lines of C++ (net: the HTTP sender is removed), 1–2 days |
| Collector configs: local (`otlpjsonfile` → batch → `file_storage` queue → OTLP/HTTPS mTLS) and gateway (→ Kafka, or → ClickHouse) | 0.5–1 day, configuration only |
| ClickHouse: views that rebuild `profiles`, `kernel_stats`, `kernel_names`; percentile function | 1–2 days |
| Dashboard: read from ClickHouse (or move to Grafana) instead of `nvgx_fleet.py`'s SQLite | 1–2 days |
| **Total** | **~1–1.5 weeks** |
