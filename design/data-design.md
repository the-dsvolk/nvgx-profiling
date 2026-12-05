# Data design (draft v1)

**Status:** working draft (2026-12-05). This is the data-level companion to the
[system design](system-design.md): the exact flow, Kafka topics and partitions, ClickHouse tables with
their main columns and keys, and volume estimates.

**Assumptions** (all numbers below follow from these; change them and the volumes scale linearly):

- 10,000 GPUs = 1,250 nodes × 8 GPUs.
- One workload profile per GPU every 5 s, ~3 KB of JSON each (estimate; per-process profiles would add rows).
- Top 20 kernel fingerprints per profile.
- 10,000 inference requests/s fleet-wide (1 per GPU per second), ~300 B per request record.
- DCGM: ~20 fields per GPU, scraped every 15 s.
- Trace captures: a budget of at most 4 per node per hour (see §5), ~10 MB zipped each.

Only the per-GPU raw rate (~4 MB/s) and the trace zip size come from our measurements; everything else is
an estimate.

![nvgx-profiling data design](img/data-design.png)

Editable source: [`img/data-design.excalidraw`](img/data-design.excalidraw).

## 1. Exact flow

| # | From → to | Mode | Details |
|---|---|---|---|
| 1 | ProfileSink (agent) → local collector | push | HTTP POST over loopback every 5 s |
| 2 | Local collector (OTel Collector or Vector) → ingest gateway | push | OTLP/HTTPS with mTLS; batches of 1 s or 1 MB; disk queue and retries |
| 3 | Ingest gateway → Kafka | push | Producer with `acks=all`, idempotence, lz4; key `gpu_uuid`; schema failures go to `nvgx.dlq` |
| 4 | Inference gateway → Kafka | push | `nvgx.requests`, key `gpu_uuid` |
| 5 | Kafka → ClickHouse | pull | Kafka engine tables (one consumer group per topic) → materialized views → MergeTree tables |
| 6 | Scheduler → ClickHouse `jobs` | push | Sync job inserts allocation changes every 30 s; `jobs_dict` refreshes every 60 s |
| 7 | Prometheus → ClickHouse `dcgm` | pull | Export job runs PromQL every minute and inserts the samples |
| 8 | ClickHouse → Grafana, alerts | pull | SQL queries and alert rules |

## 2. Kafka topics

| Topic | Key | Partitions | Retention | Rate | Avg size | Consumer group |
|---|---|---|---|---|---|---|
| `nvgx.profiles` | `gpu_uuid` | 48 | 7 d | 2,000 msg/s (6 MB/s) | 3 KB | `ch-profiles` |
| `nvgx.requests` | `gpu_uuid` | 48 | 7 d | 10,000 msg/s (3 MB/s) | 300 B | `ch-requests` |
| `nvgx.trace-files` | `gpu_uuid` | 6 | 30 d | ~1.4 msg/s | 1 KB | `ch-traces` |
| `nvgx.dlq` | none | 3 | 14 d | rare | varies | people and tools, for inspection |

- **All topics:** replication factor 3, `min.insync.replicas=2`, producer-side lz4.
- **Why 48 partitions:** one partition handles ~10 MB/s, so throughput needs only a few. The count is set by
  consumer parallelism plus growth: 3 ClickHouse replicas × 4 consumers each = 12 readers today, with room
  for 4× growth without changing the partition count. Changing it later re-maps keys and breaks per-GPU
  ordering at the switch.
- **Same key and count for profiles and requests:** both are keyed by `gpu_uuid` with 48 partitions, so a
  GPU's profiles and requests land in the same partition number.
- **Ordering:** guaranteed per partition, so each GPU's profiles arrive in order.

## 3. ClickHouse tables

All tables are `Replicated*MergeTree` across 3 replicas. A storage policy keeps recent data on local NVMe
and moves older parts to an S3 disk with TTL rules.

**Ingestion objects:**

- `kafka_profiles`, `kafka_requests`, `kafka_trace_files`: `ENGINE = Kafka`, one per topic, created on every
  replica with the same consumer group, so Kafka splits the partitions across replicas
  (`kafka_num_consumers = 4`).
- Materialized views:
  - `mv_profiles` → `profiles`, adding `job_id` with `dictGet('jobs_dict', 'job_id', gpu_uuid, window_start)`;
  - `mv_kernel_stats` → `kernel_stats` (`ARRAY JOIN` over the profile's kernel list);
  - `mv_kernel_names` → `kernel_names`;
  - `mv_job_minute` → `job_minute` (chained on inserts into `profiles`);
  - `mv_requests` → `requests`;
  - `mv_trace_files` → `trace_files`.

**Tables (main columns only):**

| Table | Engine | Main columns | ORDER BY | Partition | Indexes | TTL |
|---|---|---|---|---|---|---|
| `profiles` | ReplacingMergeTree(`ingested_at`) | `window_start` DateTime64(3), `gpu_uuid`, `node`, `pod`, `job_id`, `verdict`, `gpu_busy_pct`, `sm_util_pct`, `tensor_active_pct`, `launch_to_start_p95_ms`, `cpu_sync_wait_pct`, `kernel_ms_by_family` Map, `phase_ms` Map, `raw` String (ZSTD) | `(gpu_uuid, window_start)` | day | `job_id` bloom filter, `verdict` set | 14 d → S3, delete at 90 d |
| `kernel_stats` | ReplacingMergeTree | `window_start`, `gpu_uuid`, `job_id`, `kernel_hash` UInt64, `count`, `total_ns`, `p50_ns`, `p95_ns` | `(kernel_hash, window_start, gpu_uuid)` | day | none | delete at 30 d |
| `kernel_names` | ReplacingMergeTree | `kernel_hash`, `name`, `first_seen` | `kernel_hash` | none | none | none |
| `requests` | ReplacingMergeTree | `ts_end` DateTime64(3), `request_id`, `gpu_uuid`, `node`, `job_id`, `model`, `ttft_ms`, `latency_ms`, `tokens_in`, `tokens_out`, `slo_miss`, `captured` | `(gpu_uuid, ts_end)` | day | `request_id` bloom filter | 14 d → S3, delete at 30 d |
| `jobs` | ReplacingMergeTree(`updated_at`) | `job_id`, `gpu_uuid`, `node`, `t_start`, `t_end`, `model`, `version`, `team`, `updated_at` | `(gpu_uuid, t_start)` | none | none | none |
| `dcgm` | MergeTree | `ts` DateTime (DoubleDelta), `gpu_uuid`, `metric`, `value` Float64 (Gorilla) | `(gpu_uuid, metric, ts)` | day | none | 14 d → S3, delete at 400 d |
| `trace_files` | ReplacingMergeTree | `captured_at`, `gpu_uuid`, `request_id`, `job_id`, `reason`, `t0`, `t1`, `url`, `size_bytes` | `(gpu_uuid, captured_at)` | day | `request_id` bloom filter | delete at 30 d (matches object storage) |
| `job_minute` | AggregatingMergeTree | `minute`, `job_id`, `gpu_uuid`, average states (busy, SM, Tensor), `quantileState(0.95)` of launch delay | `(job_id, minute, gpu_uuid)` | month | none | delete at 2 years |

**Notes on the choices:**

- **Text columns:** `gpu_uuid`, `node`, `verdict`, `metric` and `model` are `LowCardinality(String)`.
- **Sort keys follow the main queries.** Per-GPU timelines read `profiles` by `(gpu_uuid, window_start)`.
  Fleet-wide kernel regressions read `kernel_stats` by `kernel_hash` first. Per-job trends read
  `job_minute` by `job_id`.
- **Duplicates:** the Kafka engine is at-least-once. `ReplacingMergeTree` collapses duplicate rows with the
  same sort key, e.g. a profile re-sent after a retry.
- **`jobs_dict`:** a `RANGE_HASHED` dictionary over `jobs`, keyed by `gpu_uuid` with the range
  `t_start..t_end`. Open jobs use a far-future `t_end`. It refreshes every 60 s.
- **`raw`:** the full profile JSON, ZSTD-compressed. It lets us add columns later and backfill them from
  history; drop it if storage gets tight.

## 4. Volume estimates

**Kafka** (cluster-wide, 7 d retention, RF 3):

| Topic | Raw in | On disk after lz4 (~3×) | × RF 3 | 7 d total |
|---|---|---|---|---|
| `nvgx.profiles` | 6 MB/s | 2 MB/s | 6 MB/s | ~3.6 TB |
| `nvgx.requests` | 3 MB/s | 1 MB/s | 3 MB/s | ~1.8 TB |
| **Total** | 9 MB/s | | | **~5.4 TB** (plan ~11 TB with 2× headroom) |

**ClickHouse** (per replica; compressed sizes are estimates):

| Table | Rows/day | Compressed/day | Hot (NVMe) | Total retained |
|---|---|---|---|---|
| `profiles` | 173 M | ~50 GB (incl. `raw`) | 14 d = 0.7 TB | 90 d = 4.5 TB |
| `kernel_stats` | 3.5 B | ~40 GB | 14 d = 0.6 TB | 30 d = 1.2 TB |
| `requests` | 864 M | ~20 GB | 14 d = 0.3 TB | 30 d = 0.6 TB |
| `dcgm` | 1.15 B | ~2.5 GB | 14 d = 35 GB | 400 d = 1 TB |
| `job_minute` | 14 M | ~0.7 GB | n/a | 2 y = 0.5 TB |
| `jobs`, `kernel_names`, `trace_files` | small | < 1 GB | n/a | < 0.1 TB |
| **Total** | | **~115 GB/day** | **~1.7 TB** | **~8 TB** |

- **Hardware:** ~1.7 TB of hot data per replica fits 4 TB of NVMe with headroom. Each replica keeps its own
  copy of the cold parts on S3, so S3 holds ~3 × 6 TB ≈ 18 TB.
- **Insert load:** about 52,000 rows/s across all tables (2k profiles, 10k requests, 40k kernel rows),
  far below ClickHouse's limits. The Kafka engine inserts in blocks every few seconds, which keeps the
  number of parts low.
- **Object storage (trace files):** ~1.4 captures/s × 10 MB ≈ 14 MB/s ≈ 1.2 TB/day, so ~36 TB at 30 d.
- **Node egress:** a few KB per GPU every 5 s, ~5 KB/s per node. Negligible.

## 5. Capture budget

At 10,000 requests/s, a 1% sample would trigger ~100 captures/s. At ~10 MB each that's ~1 GB/s into object
storage, which isn't viable. So capture control enforces a budget:

- at most 4 captures per node per hour, plus a fleet-wide cap;
- SLO misses and explicit trace headers first, then the random sample;
- overlapping windows on the same GPU are merged into one capture.

With the budget: ~1.4 captures/s fleet-wide, ~1.2 TB/day.

## 6. Open questions

- **Real numbers:** profile size and kernel keys per profile should be measured on the POC before sizing
  hardware.
- **Per-process profiles:** if several processes share a GPU, `profiles` gets one row per process; budget
  for the expected sharing ratio.
- **Message format:** JSON is easy to debug. Protobuf with a schema registry is smaller and stricter on
  the wire.
- **`kernel_stats` size:** if 40 GB/day is too much, keep only kernels above a time-share threshold, or
  aggregate them to 1 minute before storing.
