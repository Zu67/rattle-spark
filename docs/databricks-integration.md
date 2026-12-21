# Databricks integration analysis

Milestone 1 was executed and differentially tested only on local open-source
Apache Spark 4.3.0. Nothing in this note was measured on a Databricks
workspace.

Access to Spark SQL APIs does not imply access to Databricks' execution
engine, and the ability to run a local native worker does not imply that the
same worker can be injected into Photon.

## Local open-source Spark

This is the measured path. The driver uses the public PySpark SQL API,
Catalyst's optimized plan, and Arrow conversion of the projected input
columns. Unsupported expressions fall back to Spark. The native worker is a
separate process.

## Distributed open-source Spark

The same SQL extraction can run on the driver, but a correct distributed
design has to place the native worker on executors, preserve task failure
and retry, and avoid collecting the whole table to the driver. Milestone 1
does none of that. A driver-side collect is acceptable only for this local
slice.

## Databricks classic dedicated and standard compute

Classic clusters can often install libraries and run custom code, subject to
the workspace's library and init-script policy. That still does not provide
a supported hook for replacing Photon operators. A Rattle worker could at
most sit beside Spark, for example behind a carefully isolated data-source
or `mapInArrow` path, and only where the cluster permits the binary and the
local files or memory it needs. Standard compute adds further restrictions
on what a user process may install. None of these paths were tested here.

Unity Catalog governs table access and credentials. It does not provide an
execution API for a verified native kernel. A UC table can still be read
through Spark, after which the same local constraints apply.

## Databricks serverless compute

Serverless compute does not offer a general place to install a custom
static-PIE worker or a shared library, and it does not expose Photon
internals. Milestone 1's process-and-file worker should be assumed
unavailable there until a supported extension point is demonstrated.

## Photon

Photon is a separate native engine. Do not assume that a Catalyst expression
accepted by Spark SQL will run through a user-supplied kernel when Photon is
enabled. Coexistence means falling back to the platform engine whenever the
query, the runtime, or the deployment cannot host the verified worker.

## Integration mechanisms, relative to the measured proof boundary

| Mechanism | Fit for a verdict-checked worker | Main constraint |
|---|---|---|
| Driver-side SQL extract plus local process | Measured in Milestone 1 | Collects input to the driver |
| `mapInArrow` | Possible later host for a worker | Python and Arrow stay outside the Rattle proof |
| Arrow C Data Interface | Useful for buffer exchange | Rattle `mmap` is absent; ownership must be explicit |
| JNI or a C ABI `.so` | Callable, but `rattle verdict --image` refuses exported `extern "C"` functions | An `--unproved` `.so` is not end-to-end verified |
| Catalyst or physical-operator injection | Not demonstrated | Requires Spark internals and is not a Photon hook |
| Gluten or Substrait | Possible later interchange | Would add another translator outside the current proof |
| Persistent native worker | Compatible with the static-PIE design | Needs a process supervisor and a framed columnar protocol |

The reliable fallback remains the original Spark or Databricks execution
path.
