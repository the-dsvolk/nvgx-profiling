# System design diagram (draft v0)

**Status:** working draft (2026-12-04). It extends the POC architecture in
[fleet-profiling.md](fleet-profiling.md) §5 toward production: Kafka transport, request-triggered traces,
DCGM via Prometheus, and joins with job metadata. Only the items marked *measured* come from our runs;
everything else is a proposal to discuss.

![nvgx-profiling system design](img/system-design.png)

Editable source: [`img/system-design.excalidraw`](img/system-design.excalidraw) (open it on
excalidraw.com with drag and drop, or in the Excalidraw VS Code extension).

## 1. On each GPU VM: from the GPU to the wire

1. **Workloads** (vLLM, PyTorch jobs) run CUDA on the GPUs and emit NVTX ranges that carry `job_id` and
   `request_id`. vLLM steps are already covered by [`poc/nvtx/`](../poc/nvtx/README.md); the request ID
   range is new.
2. **GPUs** produce kernel and copy timestamps plus PM counters (~1 kHz, *measured*).
3. The **`nvidia-nsight-perf` daemon** (root or `CAP_PERFMON`) collects CUDA and NVTX events and the GPU
   hardware trace.
4. It writes them into **ring buffers in host RAM**. These buffers are circular: they always hold the last
   N seconds and overwrite the oldest data. At ~4 MB/s per GPU (*measured*, light load) a 60 s window is
   ~240 MB of RAM per GPU. The 60 s window is a proposal; it has to fit the agent's `--data-rate` bank
   (the POC needed 32 MiB/s with NVTX rows).
5. The **nvgx-agent** (our fork of `nvtrace_continuous_export`) turns a snapshot of the buffers into the
   SDK's ~30 tables every 5 s and tags each process with its pod and `job_id`.
6. Two outputs:
   - **FleetSink**: the workload profile and verdict (as in the POC).
   - **Trace cutter**: on a capture command, it cuts the window `t0..t1` out of the ring buffer and writes a
     Perfetto file.
7. A **sender** publishes profiles to Kafka (lz4, `acks=all`, local disk spool when Kafka is unreachable)
   and uploads trace files to object storage.

**DCGM on every VM:** `dcgm-exporter` (`:9400`) exposes clocks, power, temperature, ECC/XID and NVLink
per GPU, labelled with `gpu_uuid` and, on Kubernetes, the pod. Prometheus scrapes it every 15 s and
remote-writes to long-term storage (Mimir or Thanos).

## 2. Request-triggered tracing (tail-based)

Because the ring buffer is always on, we can decide whether to keep a trace **after** a request ends.
Normal requests cost nothing to upload.

1. The gateway gives each request a `request_id`; vLLM opens an NVTX range carrying it.
2. When the request ends, the gateway logs it to `nvgx.requests` (TTFT, latency, node, GPU).
3. When a request misses its SLO, is in the 1% sample, or carries an `x-nvgx-trace` header, the gateway
   publishes `{node, gpu, t0, t1, request_id}` to `nvgx.capture-cmds`, keyed by node. Alerts from analytics
   can publish there too (anomaly-triggered capture, design §9).
4. The agent on that node cuts `[t0 − margin, t1]` from the ring buffer, writes a Perfetto file and uploads it.
5. The agent then publishes a pointer and metadata to `nvgx.trace-files` (claim-check pattern). Kafka
   messages should stay under ~1 MB (the broker default), while trace files are tens of MB (*measured*:
   67 MB zip for 70 s).

Open: the capture has to arrive before the window falls out of the buffer, so the maximum trigger delay is
the ring size minus the request duration. Long training steps need a bigger ring or capture on a step
boundary.

## 3. Kafka topics

| Topic | Key | Content | Producer → consumer |
|---|---|---|---|
| `nvgx.requests` | `request_id` | Per-request TTFT, latency, node, GPU | gateway → ingest |
| `nvgx.capture-cmds` | node | Capture window and reason | gateway, alerts → agents |
| `nvgx.profiles` | `gpu_uuid` | Workload profile every 5 s | agents → ingest |
| `nvgx.trace-files` | `gpu_uuid` | Object storage URL plus metadata | agents → ingest, trace analyzer |

## 4. Analytics: joining GPUs with jobs

- **Job ↔ GPU map** from the scheduler: Slurm accounting (`sacct`, `gres` GPU indices mapped to UUIDs) or
  Kubernetes (kubelet pod-resources API: pod → GPU UUIDs). Each row is
  `job_id, node, gpu_uuid, t_start, t_end, model, version, team`.
- **Stream ingest** (Flink or similar) validates and dedupes, and adds `job_id` with a lookup join on the
  map. Profiles that the agent already tagged are cross-checked.
- **Lakehouse** (Iceberg + Trino, or ClickHouse) tables: profiles, requests, jobs, DCGM, and per-trace
  tables produced by `trace_processor` SQL over the stored Perfetto files.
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
- **Outputs:** Grafana dashboards, alerts that can trigger an automatic capture, and Perfetto links to the
  stored traces.

## 5. Open questions

- What ring size and data rate does the SDK sustain on an 8-GPU node, and how much RAM does it take?
- Should we run one agent per node or one per GPU? The POC handled one GPU per node.
- How should a capture cut a window from the live buffer? The exporter snapshots on a timer today, so this
  needs an on-demand snapshot hook in our fork.
- Is the gateway the right place for the SLO decision, or should a central trigger service consume
  `nvgx.requests` and own the policy?
- Retention: object storage TTL (30 d proposed), Kafka retention (7 d proposed), and lakehouse
  partitioning by day and cluster.
