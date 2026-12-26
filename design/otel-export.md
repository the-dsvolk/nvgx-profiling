# OpenTelemetry export design (draft v0.1)

**Status:** for review (2026-12-25). Nothing here is implemented yet; the POC still POSTs one JSON
profile per 5 s window (see [system design](system-design.md) §4 and
[`poc/agent/NvgxFleetSink.h`](../poc/agent/NvgxFleetSink.h)).

This document proposes changing what ProfileSink sends from **one JSON blob per window** to
**OpenTelemetry (OTLP) metrics plus one small log record per window**, and shipping them the same way
NVIDIA Fleet Intelligence ships its node telemetry: node agent → local OTLP endpoint → gateway → backend.
It covers the transport, the attributes, the metric list, the per-kernel histograms, the log record, and
what changes in the [system](system-design.md) and [data](data-design.md) designs.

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

```text
GPU VM                                                       Fleet side
┌──────────────────────────────────────────────┐            ┌──────────────────────────────────────┐
│ nvgx-agent (ProfileSink)                     │            │ ingest gateway (otelcol, gateway mode)│
│   every 5 s: OTLP/JSON POST over loopback ───┼─┐          │   auth, schema checks, node identity  │
│                                              │ │          │        │                              │
│ otelcol (agent mode) @ 127.0.0.1:4318 ◄──────┼─┘          │        ▼                              │
│   batch → on-disk queue → retry ─────────────┼── OTLP/ ──►│   Kafka → otelcol ingester → ClickHouse│
│   (optional) scrape dcgm-exporter :9400      │   HTTPS    │                                       │
└──────────────────────────────────────────────┘   mTLS     └──────────────────────────────────────┘
```

| Hop | Mode | Details |
|---|---|---|
| ProfileSink → local collector | push | OTLP/HTTP with **JSON** encoding (`/v1/metrics`, `/v1/logs`) over loopback. Written by hand in the existing sender thread, so the C++ fork gains no opentelemetry-cpp, protobuf or curl dependency |
| Local collector → ingest gateway | push | OTLP/HTTPS (protobuf, compressed) with mTLS; batching, on-disk queue and retries come from the collector |
| Ingest gateway → Kafka | push | Stock collector `kafka` exporter, OTLP protobuf messages, key `gpu_uuid` |
| Kafka → ClickHouse | pull | Stock collector (`kafka` receiver → `clickhouse` exporter); see §8 |

The sender keeps its current behaviour: bounded queue (720 windows ≈ 1 h), oldest dropped first,
exponential backoff from 1 s to 30 s.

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
`nvgx_agent_ingest_ms` (gauge), `nvgx_agent_queue_windows` (gauge), `nvgx_agent_dropped_windows` (sum).

## 8. Changes to the system and data designs

To make once this draft is accepted:

| Document | Section | Change |
|---|---|---|
| [system-design.md](system-design.md) | §4 push/pull table | ProfileSink → local collector: OTLP metrics + logs (JSON) instead of "OTLP logs or our JSON as-is"; Vector drops out of the local-collector choice |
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
- **Wire size:** OTLP/JSON on loopback is verbose (estimate 15–25 KB per window per GPU, local only).
  Protobuf with compression on the network should land near today's ~3 KB per window. To measure.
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
6. **DCGM profiling fields** (for example `DCGM_FI_PROF_SM_ACTIVE`) need the same GPU performance-monitor
   counters as the Nsight Perf SDK for AI. On traced nodes, scrape only DCGM device fields (power,
   temperature, clocks, memory, Xid).

## 11. Effort estimate (to POC parity)

| Work | Estimate |
|---|---|
| OTLP/JSON writer for metrics and logs in `NvgxFleetSink.h`, top-20 selection with stickiness, `__other__`, kernel hashes | ~400 lines of C++, 1–2 days |
| Collector configs: local (OTLP receiver → batch → `file_storage` queue → OTLP/HTTPS mTLS) and gateway (→ Kafka, or → ClickHouse) | 0.5–1 day, configuration only |
| ClickHouse: views that rebuild `profiles`, `kernel_stats`, `kernel_names`; percentile function | 1–2 days |
| Dashboard: read from ClickHouse (or move to Grafana) instead of `nvgx_fleet.py`'s SQLite | 1–2 days |
| **Total** | **~1–1.5 weeks** |
