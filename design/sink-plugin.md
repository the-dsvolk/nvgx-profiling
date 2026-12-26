# Sink plugin interface design (draft v0.1)

**Status:** for review (2026-12-25). Nothing here is implemented and nothing has been filed upstream. Companion
to [otel-export.md](otel-export.md), which still assumes the patch.

This document proposes replacing [`poc/agent/apply_fleet_patch.py`](../poc/agent/apply_fleet_patch.py) with a
**versioned C plugin interface for table sinks** in the NVIDIA Nsight Perf SDK for AI. ProfileSink would then
ship as its own shared library, `libnvgx_profile_sink.so`, loaded at startup by a stock
`nvtrace_continuous_export`, instead of being compiled into a patched copy of NVIDIA's tool. It covers what the
plugin does, the interface to propose, where to propose it, and how we build it on our side first.

Facts about the SDK source come from `beta-preview-update2` (2026-12-17); measured numbers come from the POC
([`poc/README.md`](../poc/README.md)). Line counts and effort are estimates.

## 1. Why

**Today the agent is a patched NVIDIA binary.** `apply_fleet_patch.py` copies `NvgxFleetSink.h` (1,110 lines)
next to `nvtrace-tools/ContinuousExport/nvtrace_continuous_export.cpp` and makes 9 text edits, each anchored on
exact upstream text:

| Edit | What it does |
|---|---|
| 1 | `#include "NvgxFleetSink.h"` |
| 2, 6, 7 | `--fleet-url` / `--fleet-node` options and their parsing |
| 3, 4, 5 | Swap the concrete `DuckDbTableSink` for `TeeSink<DuckDbTableSink, FleetSink>` in the state, the export hook and the `TableExporter` type |
| 8 | Open the FleetSink after the database (hostname as the default node id) |
| 9 | Close it at shutdown |

It works: all 9 edits apply to both `beta-preview-update1` and `beta-preview-update2` (checked 2026-12-25; the
exporter source did not change between them). The problems are structural:

- **Every SDK release can break it.** An anchor that moves or changes stops the build. The SDK is a beta with
  roughly monthly releases (2026-11-04, 11-17, 12-17).
- **The patch keeps growing.** [otel-export.md](otel-export.md) §2 adds `--spool-dir`, `--spool-max-bytes` and
  `--no-duckdb`, plus a runtime switch inside the TeeSink. Capture on demand (M3 in
  [fleet-profiling.md](fleet-profiling.md) §14) needs another hook in the same file.
- **We ship a fork of NVIDIA's tool.** Users run our build of `nvtrace_continuous_export`, not NVIDIA's, and
  every bug report has to start with "which patch level?".
- **The sink can't change without rebuilding the exporter.** Sink code and exporter code are one binary.

**NVIDIA's own docs expect this extension point.** The ContinuousExport README says: *"Sending rows to a backend
server requires modifying the export hook"* and *"`NvTraceDuckDbTableSink.h` implements the schema in DuckDB. It
could be replaced with another sink for a different database."* The SDK just has no way to plug a sink in
without editing source.

## 2. Where the code lives in the SDK

The Nsight Perf SDK for AI is an umbrella repository; its code sits in component repositories pulled in as git
submodules:

| Component | Repository | What matters here |
|---|---|---|
| SDK (umbrella) | `NVIDIA/nsight-perf-sdk-for-ai` | Releases (`-src.tar.gz`, binaries), docs, build; the front door |
| `nvtrace-client` | `NVIDIA/nvtrace-client` | Library headers: `TableExporter`, `DuckDbTableSink`, `TableValue`, the table schema (`TableSchemaVersion = 1`) |
| `nvtrace-tools` | `NVIDIA/nvtrace-tools` | Command-line tools, including `nvtrace_continuous_export` and its export hook `ExportSnapshotToDatabase` |
| `nsight-perf-daemon` | `NVIDIA/nsight-perf-daemon` | The `nvidia-nsight-perf` service (proprietary binaries); not touched |

**Why a sink can't be added without a patch today:**

- `TableExporter<TTraceReader, TTableSink>` takes the sink as a **template parameter**. Any type with the right
  methods works, but only when it is compiled in.
- `ApplicationState` holds a concrete `nv::trace::DuckDbTableSink`, and the export hook names that type.
- `TableValue` is a `std::variant<…, std::string_view, NVTRACE_UUID>`. That is fine inside one build, but too
  fragile to be the boundary between two separately compiled binaries (compiler, standard library and layout
  must all match).

**What already makes a plugin easy:** the sink contract is small and database-agnostic. `Open` receives the
table descriptions and the schema version; each snapshot is `BeginSnapshotIngestionTransaction` → many
`AppendRow` / `QueueUpdate` → `CommitSnapshotIngestionTransaction` (or `AbortSnapshotIngestionTransaction`).
`TableDesc`, `TableColumnDesc` and `TableUpdateDesc` are plain names, types and roles, which map directly to C
structs.

## 3. What the plugin does

`libnvgx_profile_sink.so` is ProfileSink moved out of the exporter. Its logic does not change.

```text
nvidia-nsight-perf (root) ── ring buffers ──► nvtrace_continuous_export (stock NVIDIA build)
                                                 every snapshot (5 s): DataModel → TableExporter → ~30 tables
                                                     ├─► DuckDbTableSink      (dev boxes; off with --no-duckdb)
                                                     └─► plugin adapter ──C ABI──► libnvgx_profile_sink.so
                                                                                     ProfileSink: families, phases,
                                                                                     histograms, top 20, verdict
                                                                                     └─► spool: OTLP JSON per window
                                                                                         (otel-export.md §2)
```

| Stage | Call | What ProfileSink does |
|---|---|---|
| Startup | `init(args, tables, updates, schemaVersion)` | Parse `spool-dir`, `spool-max-bytes`, `node`; resolve every column it needs **by name**; refuse an unknown schema version |
| Each snapshot | `beginSnapshot(n)` | Reset the per-window state |
| | `appendRow(table, values)` / `queueUpdate(update, values)` | Collect kernels, API calls, NVTX ranges, PM samples, NCCL kernels (what `FleetSink::AppendRow` does today) |
| | `commitSnapshot()` | Build the workload profile, write OTLP JSON to `spool/.tmp/`, rename into the spool, enforce the cap |
| | `abortSnapshot()` | Drop the window |
| Shutdown | `finalize()` | Flush, release memory |

**What the plugin does not do:** open network connections, talk to the daemon, own the capture loop, or decide
when snapshots happen. The exporter keeps all of that.

## 4. The interface to propose

### 4.1 C header in `nvtrace-client` (sketch)

`NvTrace/Offline/Exporter/NvTraceTableSinkPlugin.h`, plain C, no SDK C++ headers needed to build a plugin:

```c
#define NVTRACE_TABLE_SINK_PLUGIN_API_VERSION 1

typedef enum { NVTRACE_TV_NULL, NVTRACE_TV_BOOL, NVTRACE_TV_I8, NVTRACE_TV_I32, NVTRACE_TV_I64,
               NVTRACE_TV_U8, NVTRACE_TV_U16, NVTRACE_TV_U32, NVTRACE_TV_U64, NVTRACE_TV_F64,
               NVTRACE_TV_STRING, NVTRACE_TV_UUID } NvTraceTableValueType;

typedef struct {
    uint8_t type;                                   /* NvTraceTableValueType */
    union { int64_t i; uint64_t u; double f;
            struct { const char* data; size_t size; } str;   /* not NUL-terminated */
            uint8_t uuid[16]; } v;
} NvTraceTableValue;                                /* pointers valid only during the call */

typedef struct { const char* name; uint8_t type; uint8_t role; uint8_t mergePolicy; } NvTraceTableColumnDesc;
typedef struct { const char* name; const NvTraceTableColumnDesc* columns; size_t columnCount; } NvTraceTableDesc;
typedef struct { const char* name; size_t tableIndex;
                 const char* const* valueColumns; size_t valueCount; } NvTraceTableUpdateDesc;

typedef struct {
    uint32_t    apiVersion;                         /* NVTRACE_TABLE_SINK_PLUGIN_API_VERSION */
    const char* name;                               /* for logs */
    int  (*init)(void** ctx, const char* args, int32_t schemaVersion,
                 const NvTraceTableDesc* tables, size_t tableCount,
                 const NvTraceTableUpdateDesc* updates, size_t updateCount);
    int  (*beginSnapshot)(void* ctx, uint64_t snapshotNumber);
    int  (*appendRow)(void* ctx, size_t tableIndex, const NvTraceTableValue* values, size_t count);
    int  (*queueUpdate)(void* ctx, size_t updateIndex, const NvTraceTableValue* values, size_t count);
    int  (*commitSnapshot)(void* ctx);
    void (*abortSnapshot)(void* ctx);
    void (*finalize)(void* ctx);
} NvTraceTableSinkPlugin_v1;

/* A plugin exports:  extern const NvTraceTableSinkPlugin_v1 nvtraceTableSinkPlugin_v1; */
```

In the same component: a `PluginTableSink` adapter (loads the library, converts `TableValue` and the
descriptions to the C types, forwards the five calls) and a small `TeeTableSink`, so the exporter can feed
DuckDB and a plugin together. Our `TeeSink` in `NvgxFleetSink.h` already does what `TeeTableSink` would do.

**The model is NVIDIA's own NCCL profiler plugin**, which this repo already uses
([plan/nccl-two-spark.md](../plan/nccl-two-spark.md)): a shared library exports versioned C structs, and NCCL
takes the newest version it knows. Our build of NCCL's example plugin exports API v5–v8, so NCCL 2.31.2 loads it
as v7 and 2.32.6 as v8, from one binary.

### 4.2 Exporter changes in `nvtrace-tools`

| Flag | Default | Behaviour |
|---|---|---|
| `--table-sink-plugin PATH` | empty = off | Load `PATH` and send every snapshot to it, alongside DuckDB |
| `--table-sink-plugin-args STRING` | empty | Passed to the plugin's `init` as is (we use `key=value,key=value`) |
| `--no-duckdb` | off = DuckDB as today | Snapshots go only to the plugin; the database is never opened or created. Same name and rules as [otel-export.md](otel-export.md) §2 |

### 4.3 Rules

- **Versioning.** The exporter looks for `nvtraceTableSinkPlugin_vN` from the newest `N` it knows down to 1.
  A later v2 adds a symbol; v1 plugins keep loading.
- **Schema.** The plugin gets the schema version and the full table descriptions, and must find columns by name,
  not position. An unknown major schema version makes `init` fail, so a plugin never misreads columns.
- **Failure isolation.** A plugin call that returns an error is logged and counted; DuckDB still commits the
  snapshot. A plugin that fails `init` is a startup error, since the user asked for it explicitly.
  `--no-duckdb` without `--table-sink-plugin` is a startup error, as in otel-export §2.
- **Threading.** All calls come from the export thread, one at a time. The plugin must finish within the
  snapshot interval; the exporter already measures export time per snapshot (`exportDurationNsec`).
- **Memory.** Strings and arrays are valid only during the call; the plugin copies what it keeps.
- **Security.** The exporter can run as root. When it does, it loads a plugin only from a file owned by root and
  not writable by group or others, and logs the path and the plugin's `name`.

### 4.4 Size of the upstream change (estimate)

| Component | Change | Size |
|---|---|---|
| `nvtrace-client` | C header, `PluginTableSink` adapter, `TeeTableSink` | ~400 lines |
| `nvtrace-tools` | Three flags, load and validate the plugin, tee in `ExportSnapshotToDatabase`, skip the database with `--no-duckdb` | ~120 lines |
| Sample | A small plugin that counts rows per table and writes JSON lines per snapshot, with a README | ~150 lines |

### 4.5 Alternatives considered

| Option | For | Against |
|---|---|---|
| **C ABI plugin (this proposal)** | Small, stable boundary; proven by NCCL's profiler plugins; no extra serialization | A plugin crash takes down the exporter (we need a supervisor anyway, [fleet-profiling.md](fleet-profiling.md) §13) |
| C++ virtual interface | Smallest code change | Plugin and exporter must use the same compiler and standard library; breaks silently |
| Out of process: per-snapshot Arrow or Parquet files that any program can read | Crash isolation; any language | Writes and rereads all raw rows (~4 MB/s per GPU, [system design](system-design.md)) every snapshot; the reduction moves to a second process |
| Built-in OTLP exporter in the SDK | No plugin at all | NVIDIA would own the metric semantics; the verdict and phase logic still need a hook |
| Keep the patch | Works today | Everything in §1 |

**A separate, smaller ask: capture on demand.** The exporter cuts snapshots on a timer. A trigger for an
immediate snapshot is what M3 needs. It deserves its own issue, so the plugin proposal stays focused.

## 5. Where to open the issue

- **Repository: `NVIDIA/nsight-perf-sdk-for-ai`.** It is the SDK's front door, and the change spans two
  components (`nvtrace-client` and `nvtrace-tools`), so it belongs at the SDK level.
- **Code, if NVIDIA wants it,** goes as pull requests to `NVIDIA/nvtrace-client` and `NVIDIA/nvtrace-tools`,
  where the code lives.
- **Contribution rules** (CONTRIBUTING.md in each repository): open an issue before substantial work; every
  commit signed off under the Developer Certificate of Origin (`git commit -s`).
- **What to expect.** The public repositories are release snapshots: one commit per release, and no outside
  issues or pull requests so far (checked 2026-12-25). A proposal will most likely be reworked internally and,
  if accepted, ship in a later beta in NVIDIA's own shape. Our plan must not depend on it landing.

**What the issue contains:**

1. The problem, quoting the ContinuousExport README (§1).
2. The proposal: the header, flags and rules from §4, with the NCCL profiler plugin as precedent.
3. Evidence from the POC: 5 s snapshots streamed live, DuckDB growth (~6 GB/hour with NVTX rows) and export
   time rising from 0.1–0.6 s to 2.8–3.8 s after an hour, which `--no-duckdb` avoids.
4. A link to the reference implementation (§6, stage 5) and an offer to send pull requests.

**A separate bug issue:** the exporter crashes in `DataModelBuilderBase::ReconstructGpuKernelLaunches` when
short-lived traced processes start or exit ([fleet-profiling.md](fleet-profiling.md) §13), with a reproduction.

**Status:** not filed. The order is to build the reference implementation first (§6, stages 1–4) and file with
it working. The reference fork stays private until then.

## 6. How we implement it

Until NVIDIA ships an interface, we carry the plugin loader ourselves, as **one unified diff** applied with
`git apply` instead of text anchors. That diff is exactly the change proposed upstream, so the fork and the
proposal never drift apart.

| Stage | Work | Done when |
|---|---|---|
| 1. Loader | In a private fork of `nvtrace-client` and `nvtrace-tools` at `beta-preview-update2`: the header, `PluginTableSink`, `TeeTableSink`, the three flags (§4). Export it as `poc/agent/sink-plugin-loader.patch`; it replaces `apply_fleet_patch.py` | The stock-behaviour run (no flags) matches an unpatched build; the sample plugin runs |
| 2. Port ProfileSink | `NvgxFleetSink.h` → `poc/agent/plugin/nvgx_profile_sink.cpp`, built with CMake as `libnvgx_profile_sink.so` against the C header only. Columns found by name at `init`. `TeeSink` and `Sender` deleted (the exporter tees; otel-export moves output to the spool) | Builds without SDK C++ headers |
| 3. OTLP output | The otel-export §2 spool writer lands in the plugin, not in the patch. `--spool-dir` and `--spool-max-bytes` become plugin args; `--no-duckdb` becomes the exporter flag | Spool files load in a stock collector's `otlpjsonfile` receiver |
| 4. Check on DGX Spark | Same profiles as the patched POC build on a replayed workload (seeded `mixed` run); overhead within noise; export time per snapshot; a plugin error leaves the DuckDB snapshot intact | Results written to `results/` |
| 5. CI | GitHub Actions, no GPU: `git apply --check` and build the loader against each SDK release; unit tests that feed recorded table rows to the plugin; a scheduled job that opens an issue in this repo when a new SDK release breaks the diff | Green on update2 |
| 6. File upstream | The issue in §5, then the bug issue | Filed |
| 7. Follow upstream | If NVIDIA ships an interface: drop the diff and build the plugin against their header. If their shape differs, only the thin ABI layer of the plugin changes | Stock NVIDIA exporter loads our plugin |

**Effort (estimate, to POC parity):**

| Work | Estimate |
|---|---|
| Loader diff: header, adapter, tee, flags, sample plugin | ~650 lines of C/C++, 2–3 days |
| Port ProfileSink to the plugin ABI (column lookup by name, lifecycle) | ~1 day; the profile logic moves unchanged |
| Spool writer and OTLP output | Already estimated in [otel-export.md](otel-export.md) §11; it moves into the plugin |
| Spark check and results write-up | 1 day |
| CI (apply, build, unit tests, release watch) | 1 day |
| **Total, on top of otel-export** | **~1–1.5 weeks** |

## 7. Changes to other documents

To make once this draft is accepted:

| Document | Change |
|---|---|
| [otel-export.md](otel-export.md) §2 | Flags table: `--table-sink-plugin /usr/lib/nvgx/libnvgx_profile_sink.so --table-sink-plugin-args "spool-dir=/var/lib/nvgx/spool,spool-max-bytes=1GiB" --no-duckdb`; the TeeSink runtime-switch bullet goes away; §11 effort moves into the plugin |
| [system-design.md](system-design.md) §1 | "nvgx-agent (fork of nvtrace_continuous_export)" → stock exporter plus `libnvgx_profile_sink.so` (plus the loader diff until upstream has one) |
| [fleet-profiling.md](fleet-profiling.md) §5.1 | "Why extend NVIDIA's exporter": extend through the plugin interface instead of a fork |
| [poc/README.md](../poc/README.md) | Build steps: `git apply` the loader diff, build the plugin, run with the flags above |

## 8. Open questions

1. **One plugin or several** in v1. This draft: one plugin plus DuckDB; `TeeTableSink` makes more easy later.
2. **Argument format:** one opaque string (this draft), repeated `key=value` flags, or a config file path.
3. **Rows or data model:** table rows (this draft: stable schema, C-friendly) or the richer C++ `DataModel`,
   which would tie plugins to C++ again.
4. **Time budget:** should the exporter skip a plugin that overruns the snapshot interval, or only report it?
5. **Cost of converting values** to the C struct per row: expected to be small next to building the data model
   (~20k kernels/s per GPU, [system design](system-design.md)); measure in stage 4.
6. **Licensing:** the plugin is Apache-2.0 and built only against an Apache-2.0 header; nothing from the SDK's
   proprietary binaries is redistributed (as today).
