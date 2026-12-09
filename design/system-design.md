# System design diagram (draft v1.5)

**Status:** working draft (2026-12-05; v1.4 2026-12-08 numbers the three data sources; v1.5 makes DCGM telemetry-only). It extends the POC architecture in
[fleet-profiling.md](fleet-profiling.md) §5 toward production, adding:

- a node-local collector that carries profiles into Kafka;
- request-triggered traces through a capture control service;
- DCGM metrics via Prometheus;
- NCCL collective stats from NCCL Inspector;
- joins with job metadata in ClickHouse.

Topics, partitions, table schemas and volume estimates are in the companion
[data design](data-design.md).

Only the items marked *measured* come from our runs; everything else is a proposal to discuss.

![nvgx-profiling system design](img/system-design.png)

Interactive version (pan, zoom, edit in the browser): <https://the-dsvolk.github.io/nvgx-profiling/design/img/system-design.html>
(all diagrams: <https://the-dsvolk.github.io/nvgx-profiling/design/>).
Editable source: [`img/system-design.excalidraw`](img/system-design.excalidraw). Open it on
excalidraw.com with drag and drop, or in the Excalidraw VS Code extension.

## Three data sources

The numbered badges on the diagram show which source passes through each box; the legend panel at
the bottom names them.

| # | Source | Collector and rate | Raw, per GPU | What leaves the node |
|---|---|---|---|---|
| 1 | Device telemetry (DCGM / NVML): power, clocks, throttle, ECC / XID | DCGM exporter on every VM (telemetry fields only), Prometheus pulls every 15 s | ~48 B/s | All of it (small) |
| 2 | Hardware counters (PM sampling): SM, tensor, DRAM, NVLink activity | Perf SDK in the perf daemon, the only PM reader; ~1 kHz (*measured*), into the ring buffer | ~800 KB/s (50 metrics assumed) | Avg / p95 / max per 5 s, inside the profile |
| 3 | Traces (CUPTI / Blackwell HW trace): kernels, copies, CUDA API, NVTX | Perf SDK, event-driven, ~20k kernels/s (*measured*) | ~4 MB/s (*measured*) | Kernel stats inside the profile; raw only as on-demand captures |

NCCL Inspector stats ride inside the profile, and scheduler job data is join context in ClickHouse;
neither is a GPU data source.

**One owner for the PM counters.** DCGM can read two different things: device telemetry through
NVML (`DCGM_FI_DEV_*`: driver state and board sensors, shareable, nearly free) and PM hardware
counters through its profiling module (`DCGM_FI_PROF_*`, IDs 1001+, the same counters the Perf SDK
and CUPTI read). Only one reader can own the PM counters on a GPU at a time. The perf daemon owns
them on every node, so `dcgm-exporter` runs with a field list that has no `DCGM_FI_PROF_*` fields.
Whole-GPU SM, tensor and DRAM activity comes from the profiles instead. DCGM's telemetry is not
affected, because NVML does not touch the PM counters. An ad hoc Nsight Compute or CUPTI session on a
node needs the daemon to release the counters first, the same way `dcgmi profile --pause` releases
them from DCGM.

## 1. On each GPU VM: from the GPU to the wire

1. **Workloads** (vLLM, PyTorch jobs) run CUDA on the GPUs and emit NVTX ranges that carry `job_id` and
   `request_id`. vLLM steps are already covered by [`poc/nvtx/`](../poc/nvtx/README.md); the request ID
   range is new.
2. **GPUs** produce kernel and copy timestamps plus PM counters (~1 kHz, *measured*).
3. The **`nvidia-nsight-perf` daemon** (root or `CAP_PERFMON`) collects CUDA and NVTX events and the GPU
   hardware trace.
4. It writes them into **ring buffers in host RAM**. These buffers are circular: they always hold the last
   N seconds and overwrite the oldest data.
   - At ~4 MB/s per GPU (*measured*), a 60 s window is ~240 MB of RAM per GPU.
   - The 60 s window is a proposal. It has to fit the agent's `--data-rate` bank (the POC needed 32 MiB/s
     with NVTX rows).
   - A 15–20 s window is enough for request captures and needs a quarter of the RAM.
5. **The nvgx-agent process** (our fork of `nvtrace_continuous_export`) pulls a snapshot of the buffers every
   5 s. The SDK's **TableExporter** turns it into ~30 normalized tables and hands them to a **TeeSink**, which
   fans each snapshot out to two sinks. Everything inside the agent is in-process: the exporter calls the
   sinks' methods (`AppendRow`, commit) directly, with no network involved.
   - **DuckDbTableSink** (NVIDIA's, unchanged) writes every table row to a local DuckDB file. That gives
     full-detail local history for debugging, but the file grows fast: 6 GB/hour with NVTX rows in the POC,
     and per-snapshot export time crept from 0.1–0.6 s to 2.8–3.8 s after an hour, close to the 5 s budget.
     In the fleet it should be optional, or rotated with a size cap. ProfileSink doesn't need it.
   - **ProfileSink** (our C++ class; named `FleetSink` in the POC code,
     [`poc/agent/NvgxFleetSink.h`](../poc/agent/NvgxFleetSink.h)) turns each
     snapshot into the workload profile and verdict, and tags processes with pod and `job_id`. Its
     background sender thread POSTs the profile to the local collector. This is the agent's only network
     call for profiles.
   - **Trace cutter**: on a capture command, it cuts the window `t0..t1` out of the ring buffer, writes a
     Perfetto file and uploads it to object storage. It then POSTs a pointer to the collector.
   - **NCCL Inspector** (NCCL's profiler plugin, loaded into the workload process by NCCL) records each
     collective: message size, algorithm and protocol, GPU-measured run time. It aggregates per 5 s window
     (count, bytes, latency percentiles and slow-call share per size band) and hands that to ProfileSink,
     which adds an `nccl` section to the profile. The raw per-collective JSON (~1.5 GB per 10 minutes,
     *measured*, [results](../results/2026-11-22-nccl-tp2/README.md)) never leaves the node. ProfileSink
     already counts NCCL kernel time from the SDK without any plugin; Inspector adds what kernels can't
     show, mainly how much of that time is waiting for other ranks.
6. **OpenTelemetry Collector or Vector** on `localhost:4318` batches and retries, keeps a
   disk-backed queue for outages, and authenticates to the fleet with mTLS. It forwards to the ingest
   gateway.

**DCGM on every VM:** `dcgm-exporter` (`:9400`) exposes telemetry fields only (`DCGM_FI_DEV_*`):
clocks, power, temperature, throttle reasons, ECC/XID and NVLink errors per GPU. Its profiling fields
are off (see "One owner for the PM counters" above). Each GPU is labelled with `gpu_uuid` and, on
Kubernetes, the pod. Prometheus scrapes it every 15 s and remote-writes to long-term storage (Mimir or
Thanos).

### Where the 4 MB/s comes from

It was measured: a 70 s capture of vLLM serving Qwen3-0.6B produced 291 MB of raw trace on one GPU
([results](../results/2026-11-21-option-a-dgx-spark.md)). The rate follows the number of GPU events, not
how busy the GPU is:

- ~20,000 kernels/s (1.40 M in 70 s): decode runs as ~11.5 ms steps of tiny kernels;
- per kernel, a link from the CPU call to the GPU work (1.41 M), plus 186 k CUDA driver calls;
- GPU counters at ~1 kHz.

That's roughly 200 bytes per kernel, uncompressed (the zipped export was 67 MB, ~1 MB/s). Workloads with
large kernels, such as training, should produce much less. The raw stream only fills the RAM ring buffer;
it never crosses the network.

## 2. Request-triggered tracing (tail-based)

Because the ring buffer is always on, we can decide whether to keep a trace **after** a request ends.
Normal requests cost nothing to upload.

1. The gateway gives each request a `request_id`; vLLM opens an NVTX range carrying it. When the request
   ends, the gateway logs it to `nvgx.requests` (TTFT, latency, node, GPU).
2. When a request misses its SLO, falls in the 1% sample or carries an `x-nvgx-trace` header, the gateway
   asks **capture control** for `{node, gpu, t0, t1, request_id}`. Alerts from analytics call the same API
   (anomaly-triggered capture, design §9).
3. Capture control pushes the command down that agent's **outbound gRPC stream**. Each agent opens the
   stream at start-up and keeps it open, so nodes need no inbound ports and work behind NAT. Delivery takes
   milliseconds.
4. The agent cuts `[t0 − margin, t1]` from the ring buffer and writes a Perfetto file. It uploads the file
   to a **pre-signed object storage URL** that capture control sends along with the command, so agents hold
   no storage credentials.
5. The agent then sends a pointer and metadata through the collector to `nvgx.trace-files` (claim-check
   pattern). Kafka messages should stay under ~1 MB (the broker default), and trace files are tens of MB
   (*measured*: 67 MB zip for 70 s).

Open: the command has to arrive before the window falls out of the buffer, so the maximum trigger delay
is the ring size minus the request duration. Long training steps need a bigger ring or a capture on a step
boundary.

## 3. Kafka topics

| Topic | Key | Content | Producer → consumer |
|---|---|---|---|
| `nvgx.requests` | `gpu_uuid` | Per-request TTFT, latency, node, GPU | inference gateway → ClickHouse |
| `nvgx.profiles` | `gpu_uuid` | Workload profile every 5 s | ingest gateway → ClickHouse |
| `nvgx.trace-files` | `gpu_uuid` | Object storage URL plus metadata | ingest gateway → ClickHouse, trace analyzer |

Only fleet-side services talk to Kafka: the inference gateway and the ingest gateway produce, ClickHouse
consumes. GPU VMs never connect to the brokers. Partition counts and retention: [data design §2](data-design.md#2-kafka-topics).

## 4. Push or pull, arrow by arrow

Push means the sender starts each transfer; pull means the receiver polls, scrapes or consumes. Arrows in
the diagram always point the way the data flows.

| From → to | Mode | How |
|---|---|---|
| Ring buffers → nvgx-agent | pull | The agent takes a snapshot every 5 s |
| NCCL Inspector → ProfileSink | push | Per-window stats handed to the agent on the same node (the exact hand-off is open) |
| ProfileSink → local collector | push | HTTP POST over loopback (OTLP logs for the OpenTelemetry Collector, or our JSON as-is for Vector's `http_server` source) |
| Local collector → ingest gateway | push | OTLP/HTTPS with mTLS; disk queue and retries on failure |
| Ingest gateway → Kafka | push | Kafka producer; the gateway can be a stock OpenTelemetry Collector (gateway mode, Kafka exporter) or Vector, so no custom code |
| Kafka → ClickHouse | pull | Kafka table engine consumers poll from their stored offsets and catch up after a restart; materialized views write the rows into MergeTree tables |
| Inference gateway → Kafka (`nvgx.requests`) | push | Kafka producer |
| Inference gateway, alerts → capture control | push | API call |
| Capture control → agent | push | Down a gRPC stream that the agent opened (outbound only) |
| Trace cutter → object storage | push | HTTP PUT to a pre-signed URL |
| DCGM exporter ← GPUs | pull | `dcgm-exporter` polls the GPUs through DCGM/NVML |
| DCGM exporter → Prometheus | pull | Prometheus scrapes `:9400/metrics` every 15 s |
| Prometheus → ClickHouse | pull | An export job runs PromQL every minute and inserts the samples into `dcgm` |
| Object storage → ClickHouse | pull | Batch `trace_processor` jobs read new trace files and insert per-trace tables |
| Scheduler → ClickHouse | push | A sync job reads Slurm accounting or the Kubernetes API and inserts allocation changes into `jobs` every 30 s |

Nothing on the fleet side pulls from the GPU VMs except Prometheus scraping DCGM. If VMs must be
outbound-only, the local collector can scrape `dcgm-exporter` on localhost and push to Prometheus with
remote write instead.

## 5. Design decisions

**Reduce before Kafka.** ProfileSink is the reduction step: ~4 MB/s of raw events per GPU become a profile
of a few KB every 5 s. For 10,000 GPUs that's ~40 GB/s raw versus ~6 MB/s of profiles. Kafka carries only
the reduced data, so it sits after ProfileSink by design. Its job is to decouple the fleet-side consumers
(storage, live dashboard, alerting, replay), not to carry raw data.

**ClickHouse instead of a stream processor plus lakehouse.** Profiles arrive already reduced, so there's
no heavy stream processing left to do. ClickHouse covers what Flink would have done:

- it reads Kafka itself (Kafka table engine), with no separate consumer service;
- materialized views parse each message and add `job_id` with a lookup in a range dictionary built from
  the scheduler's allocations;
- `ReplacingMergeTree` removes the duplicates that at-least-once delivery produces.

It's also the query engine, so one system replaces Flink plus Iceberg and Trino. Data lives on disk as
compressed columns, not in memory: recent parts on local NVMe, older parts moved to S3 by TTL rules.

**Local collector instead of agents writing to Kafka.** Agents producing to Kafka directly would mean:

- every VM needs network access to the brokers, plus credentials and access rules;
- a Kafka client inside the C++ fork;
- thousands of producer connections.

With a collector:

- the agent keeps the POC's plain HTTP POST to localhost and never knows about Kafka;
- the collector supplies batching, retry, a disk queue and mTLS without new C++ code;
- the ingest gateway checks the schema, stamps the node's identity and is the only path into Kafka;
- the Kafka topology can change without touching the nodes.

**Capture commands through a control service, not Kafka.** Kafka is poor at addressing one node out of
thousands. Each agent would either read a shared partition and drop the other nodes' messages, or need its
own consumer group: thousands of consumers mostly reading messages that aren't theirs. A long-lived outbound
stream per agent is direct, fast, and works behind NAT. The same service hands out pre-signed upload URLs.

## 6. Analytics: joining GPUs with jobs

- **Job ↔ GPU map** from the scheduler: Slurm accounting (`sacct`, with `gres` GPU indices mapped to UUIDs)
  or Kubernetes (kubelet pod-resources API: pod → GPU UUIDs). Each row is
  `job_id, node, gpu_uuid, t_start, t_end, model, version, team`.
- **ClickHouse ingest:** Kafka engine tables and materialized views parse each message and add `job_id`
  with `dictGet` on a `RANGE_HASHED` dictionary over the map (`gpu_uuid` + time). Profiles that the agent
  already tagged are cross-checked.
- **ClickHouse tables** (3 replicas): profiles, kernel_stats, requests, jobs, DCGM, trace_files and
  per-job rollups, plus per-trace tables produced by `trace_processor` SQL over the stored Perfetto files.
  Schemas: [data design §3](data-design.md#3-clickhouse-tables).
- **Join key everywhere: `gpu_uuid` + time inside the job's allocation window.** This gives a per-job GPU
  timeline: DCGM shows how busy and healthy each GPU was, and the profiles show which phase and kernels used
  it and why.

### Slowdown detection

- **Signal:** step time or tokens/s per job against a baseline for the same model, GPU SKU and software
  version.
- **Cause, from the joined data:**
  - The verdict changed (e.g. `compute_bound` → `launch_sync_bound`).
  - A kernel fingerprint drifted (design §8): on one node it points at hardware, everywhere after a deploy
    it points at software.
  - DCGM shows thermal or power throttling, XID errors or NVLink errors.
  - A noisy neighbour: another process shares the GPU in the same window.
- **Outputs:** Grafana dashboards, alerts that can request a capture, and Perfetto links to the stored
  traces.

## 7. Open questions

- What ring size and data rate does the SDK sustain on an 8-GPU node, and how much RAM does it take?
- How does Inspector hand its per-window stats to the agent: Inspector's OTLP mode through the local
  collector, or a small plugin writing to the agent over a local socket? Overhead target: < 3% on tokens/s.
- Should we run one agent per node or one per GPU? The POC handled one GPU per node.
- How should a capture cut a window from the live buffer? The exporter snapshots on a timer today, so this
  needs an on-demand snapshot hook in our fork.
- Is the gateway the right place for the SLO decision, or should capture control consume `nvgx.requests`
  and own the policy?
- Collector choice: OpenTelemetry Collector (OTLP, already common for metrics) or Vector. Should it also
  scrape `dcgm-exporter` locally, instead of Prometheus scraping every VM?
- Retention: object storage TTL (30 d proposed), Kafka retention (7 d proposed), ClickHouse TTLs per
  table (proposals in [data design §3](data-design.md#3-clickhouse-tables)).
- ClickHouse self-hosted (with Keeper) or ClickHouse Cloud?
