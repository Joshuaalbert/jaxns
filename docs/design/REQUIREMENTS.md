# Design requirements

This is the authoritative list of scientific, implementation and release requirements. Each entry has a stable ID. A unit test declares the requirements it exercises with `@pytest.mark.requirement("REQ-001", ...)`. The complete pytest collection checks both directions. A passing coverage check establishes traceability. The linked assertions establish whether a requirement holds.

Keep the ID when wording changes and allocate an unused ID for a new requirement. Multiple tests may cover one requirement and one test may cover several requirements.

## Design Sources

- **REQ-001** The scientific algorithm and release paper are documented in `docs/design/paper.tex`.
  Tests exercise its strict-volume, shrinkage and evidence laws.
- **REQ-002** The intended run orchestration is documented in `docs/design/interface/run_pattern.py`
  and must be updated when the accepted local or distributed run pattern changes.
- **REQ-003** Production source files, classes and variables use unversioned scientific names.
- **REQ-004** Distributed execution follows the accepted process, serialization, failure,
  scheduling, and reproducibility decision recorded on issue 252; changes to those boundaries
  require new evidence and an updated design decision.

## Package And Public API

- **REQ-005** Production code lives under `src/jaxns`, tests remain outside `src`, and the package
  supports Python 3.10 and newer.
- **REQ-006** State, samples, result, block-data, shrinkage-data, and scheduler-data containers use
  frozen, slotted dataclasses registered through `PureDataclassPytree` where their contents are
  JAX-compatible data.
- **REQ-007** Every array-valued dataclass field has an adjacent shape comment using symbolic axis
  names such as `# [N, D]` or `# []`.
- **REQ-008** User-facing state and result objects carry thin methods for operations naturally
  applied to their data, so scientific users can work object-orientedly without moving core
  orchestration into those containers.
- **REQ-009** The runner owns phantom collection. It requests all intermediate states supported by
  the selected sampler when enabled, and zero when disabled. Slice chains have S − 1 eligible states
  and reflection chains have C − 1.
- **REQ-010** Evidence-time phantom prefix selection is independent of retained storage; `None` uses
  all saved states and an explicit positive count physically slices the start-prefix before the
  compiled Monte Carlo kernel so an unused suffix adds no device work or memory.
- **REQ-011** `NestedSamplerResults` keeps the commonly used evidence, posterior, and sample fields
  visually primary and stores block-aligned implementation detail in one `BlockData` field.
- **REQ-012** Persistent samples store parent likelihood contours and out-degrees, not parent
  storage indices.
- **REQ-013** Parent indices may exist only as transient scheduling or scatter operands and must not
  survive into persistent state or results.
- **REQ-014** A compatible parent graph is reconstructed as a derived diagnostic when a caller
  requests it; parent storage indices are not added to scientific state to make reconstruction
  convenient.
- **REQ-015** Result block data is derived consistently from classic likelihoods, parent contours,
  out-degrees, and the valid-sample count.
- **REQ-016** End-user state and result methods compute from the data carried by that object and do
  not depend on an unrelated global run.
- **REQ-017** Public methods validate incompatible shapes, missing metadata, and unsupported modes
  before launching expensive compiled work.
- **REQ-018** Public APIs have concise Google-style docstrings that state non-obvious scientific
  behavior, arguments, returns, and failures.
- **REQ-019** Serialization is supported through the shared pytree serialization surface rather than
  bespoke serialization hidden in individual algorithms.
- **REQ-020** Serializing and restoring a supported state or result preserves its scientific arrays,
  model association, and posterior and evidence behavior.
- **REQ-021** Runtime and optional dependencies are declared only in `pyproject.toml`, with the
  rationale and public entry-point audit recorded in `docs/design/DEPENDENCIES.md`.
- **REQ-022** The base install includes JAX, JAXCTX, NumPy, SciPy, and TFP because these support the
  documented model-authoring, local nested-sampling, and public diagnostic workflow.
- **REQ-023** JAX selects its compatible `jaxlib`; JAXNS does not independently constrain that
  transitive runtime or interfere with accelerator-specific JAX installations.
- **REQ-024** Matplotlib is supplied by the base installation but imported only when a plotting
  operation is requested; extras do not repeat dependencies already supplied by the base.
- **REQ-025** ZeroMQ and Cloudpickle are isolated in the `distributed` extra, while the installed
  `jaxns-cli` configuration-validation command remains usable without importing JAX, ZeroMQ, or
  model-serialization support.

## Distributed Execution

- **REQ-026** Distributed execution is an opt-in `DistributedNestedSampler`; the established local
  `NestedSampler` remains the compiled, dependency-light execution path.
- **REQ-027** A completed local goal boundary can become a fresh `DistributedState` without altering
  its scientific state or keys. A drained distributed state can expose that full `State` for local
  continuation; pending tasks and active schedules must not be discarded.
- **REQ-028** `jaxns-cli` owns one named coordinator or worker node and provides idempotent `config
  validate`, `up`, `status`, and `down` operations from a TOML configuration.
- **REQ-029** A coordinator publishes a versioned same-user ownership manifest containing its IPC
  endpoint, TCP port, protocol version, process identity, and resolved configuration fingerprint.
  Remote nodes use an explicit TOML endpoint because they cannot read that local discovery record.
- **REQ-030** The scientific client and same-machine workers discover and use same-user IPC; remote
  workers use TCP on a trusted scientific network. Pickle and Cloudpickle registration payloads are
  explicitly not a safe interface for untrusted nodes.
- **REQ-031** The supervisor imports no JAX or model code and routes opaque registration, request,
  and result bytes between scientific clients and workers.
- **REQ-032** Protocol headers have a defensive size limit, while scientific payload sizes are not
  artificially capped. Model registration rejects workers whose Python, JAXNS, JAX/JAXLIB, x64, or
  measure-dtype semantics differ from the scientific process. Device platform may differ
  intentionally.
- **REQ-033** Each worker is one OS process with one configured JAX device and a fixed chain
  capacity. The execution layer can cap a physical model call separately. A single
  worker lane or a model batch size of one keeps likelihood execution scalar. Larger batches
  use `jax.vmap`. `jax.lax.map` is never used.
- **REQ-034** A worker's public name is derived exactly as `{platform}-{device}`; configuration does
  not introduce a second user-selected name for the same physical specialization.
- **REQ-035** Every worker process sets `XLA_PYTHON_CLIENT_PREALLOCATE=false` before importing JAX
  so multiple worker processes can share accelerator memory.
- **REQ-036** Distributed scientific scheduling has no shell size. The main process submits scalar
  logical lineage threads continuously to fill compatible live pool lanes from currently known
  allocation gaps; worker batch size is only a device-execution choice and cannot change allocation
  targets or random task identity.
- **REQ-037** Outstanding reservations are bounded by the scientific seed window. The
  coordinator may queue them ahead of worker capacity. Each worker holds at most its
  configured number of live chains.
- **REQ-038** The coordinator groups only tasks from the same session and direction-state
  specialization. A partial group may run after a short bounded fill interval so a wide worker
  cannot deadlock a sparsely populated queue.
- **REQ-039** Workers group tasks with identical frozen direction geometry or Hessian peak.
  Each lane retains its own stationary seed coordinates and seed ID for factor selection.
- **REQ-040** A worker executes complete constrained-sampling tasks and keeps their continuation
  state locally; individual likelihood evaluations inside data-dependent sampler loops never cross
  IPC.
- **REQ-041** The scientific process performs no likelihood evaluation in distributed mode. Root
  unit-hypercube points are drawn before state construction, their likelihoods are dispatched
  through an explicit worker operation, and constrained chains keep their internal likelihood loops
  entirely within workers.
- **REQ-042** Model, sampler, arguments, and parameters are registered once per scientific session;
  task messages contain only task-specific keys, strict contours, stationary seeds, validity, and
  direction state.
- **REQ-043** Each worker keeps a small bounded cache of compiled session programs keyed by the
  exact registration payload so releasing and later resuming the same model does not force an
  avoidable recompilation or create unbounded executable retention.
- **REQ-044** The main scientific process exclusively owns nested-sampling state, parent out-degree
  commits, PRNG assignment, task identity, allocation, growth, and goal evaluation.
- **REQ-045** Dispatch creates a separate provisional lineage reservation before transport;
  reservations influence allocation planning but are not observations in user-facing `State`.
- **REQ-046** The asynchronous pool consumes the shared logical-thread queue without a wave barrier;
  an unknown pending endpoint is conservatively reserved beyond known contours and a newly joined
  worker can immediately consume already queued work.
- **REQ-047** Physical capacity accounts for committed and reserved rows, and capacity growth
  preserves the active depth epoch and already dispatched immutable task payloads.
- **REQ-048** Task submission is idempotent by session and task identity, a retry retains the exact
  scientific payload and keys, and a completed payload remains replayable until the client
  acknowledges its exactly-once commit.
- **REQ-049** Return finished built-in chains while their peers are active. Refill compatible
  vacancies and replay each completed subset until acknowledged. Commit deterministic
  task-ID prefixes independently of packet boundaries, worker capacity and arrival times.
- **REQ-050** Worker death, missed heartbeats, or task timeout requeues an unchanged task and causes
  its local or remote node supervisor to create a replacement process with bounded backoff.
  Replacement attempts remain unbounded so transient partitions do not permanently starve a long
  run.
- **REQ-051** A remote node supervisor maintains a node-initiated bidirectional control heartbeat.
  The coordinator retains an instance-targeted restart request until the node acknowledges it or a
  fresh lease proves it obsolete, and replays the request when that node reconnects. Worker nodes
  require no inbound connection from the coordinator.
- **REQ-052** Zero compatible worker capacity is an indefinite operational wait state. The
  scientific process logs starvation once, preserves queued tasks and immutable scientific state,
  and resumes when capacity returns; only loss of the coordinator/control protocol is a resumable
  distributed error.
- **REQ-053** Coordinator restart is explicit rather than transparent. Its ownership lock fences a
  second local owner; old worker leases become invalid, workers self-quarantine, node stacks are
  restarted by the operator, and the scientific process resumes its immutable checkpoint.
- **REQ-054** Every worker has a coordinator-issued lease and sends heartbeats independently of
  data-dependent JAX sampling. Two missed heartbeats fence and drop the worker; two missed lease
  acknowledgements make the worker self-quarantine, and assignment generations reject late results
  from an old lease.
- **REQ-055** A worker node may join an active session and receives its immutable registration
  before work. Registration remains open without a deadline for the complete scientific session.
  Removing a node drains running work before stopping its processes; an ungraceful loss remains
  bounded by heartbeat detection and exact task requeue. A fresh worker instance with the same
  logical identity supersedes and fences any stale lease left by a non-graceful node restart.
- **REQ-056** Coordinator status exposes node identity, worker identity, device specialization,
  readiness, busy/draining/dropped state, compile time, synchronized execution time, and memory
  high-water mark without exposing registered scientific model or sampler payloads. Report
  active coordinator time and completed worker assignment counts, round-trip and service
  durations so transport plus queueing costs can be estimated without aligning node clocks.
- **REQ-057** The supervisor fairly rotates among registered sessions with dispatchable work; one
  client cannot permanently monopolize every compatible idle worker.
- **REQ-058** Goal conditions run only at a drained depth boundary; pending results and provisional
  reservations are committed or explicitly retained in a resumable distributed checkpoint before
  results can be exposed.
- **REQ-059** Pool topology and completion latency do not select the commit order or the
  random stream. Numeric reductions on different devices or vector widths can round
  differently and change a subsequent contour decision.

## Core Run Architecture

- **REQ-060** The outer goal loop is Pythonic and calls a user-provided condition on `State`.
- **REQ-061** Optional verbose progress uses existing scalar state, task counters, and Python
  wall-clock timings at completed goal iterations, without constructing results or recomputing
  evidence summaries for logging.
- **REQ-062** One depth epoch is a pure JAX computation suitable for JIT compilation and returns
  control at a depth boundary, capacity boundary, or explicit no-progress boundary.
- **REQ-063** The compiled depth loop computes allocation gaps, selects parents, selects stationary
  seeds, reparents seedless work, and commits the planned work without host callbacks.
- **REQ-064** Ready evaluations use scalar calls at width one and `jax.vmap` for larger
  batches. Logical chains progress independently across slice-transition boundaries.
- **REQ-065** Mask inactive lanes out of scientific state and likelihood counts.
- **REQ-066** All allocation policies default to one root degree of additional allocation.
- **REQ-067** The depth hot path does not repeatedly sort all stored samples; append-order samples
  are paired with a lightweight likelihood-order index and block reductions.
- **REQ-068** Sample storage remains append ordered, and derived likelihood order is updated without
  rewriting existing sample payload rows.
- **REQ-069** Core functions document the scientific consequences of non-obvious selection, masking,
  lineage updates and numerical operations. The run architecture guide identifies the owning code.
- **REQ-070** Accelerated block, shrinkage, and phantom calculations retain a clear NumPy or
  pure-Python reference implementation for correctness comparison.
- **REQ-071** JAXCTX owns periodic prior declarations and their scoped metadata; JAXNS resolves that
  metadata once per run into the constrained sampler and does not expose a second flat-index
  topology API.
- **REQ-072** Every isotropic slice transition draws a fresh state-independent random chart for
  periodic coordinates, retains that chart across proposal retries, evaluates likelihoods in
  canonical coordinates, and stores classic and phantom samples in the half-open unit cube.
- **REQ-073** Static all-false periodic metadata preserves the exact ordinary sampler random-key
  schedule and compiled hot path without modulo operations or device mask materialisation.
- **REQ-074** Euclidean population whitening is disabled for periodic coordinates. Reflections wrap
  periodic coordinates and exact Hessian slice moves use the usual randomized periodic charts.

## Capacity And Return State

- **REQ-075** A finite `max_samples` is a scientific capacity limit; unlimited automatic growth is
  an explicit opt-in mode rather than the default meaning of an omitted limit.
- **REQ-076** The default finite maximum capacity is proportional to the root out-degree, with a
  target default of approximately one thousand samples per root lineage unless the user supplies a
  limit.
- **REQ-077** The initial physical allocation is the root batch plus approximately 64 replacement
  batches, clamped to a finite maximum; it is smaller than a large finite maximum so unused padding
  does not dominate compiled block operations.
- **REQ-078** When unlimited growth is enabled and a depth epoch fills storage, the Python goal loop
  doubles physical capacity sufficiently to fit the next full replacement batch and resumes
  transparently after recompilation.
- **REQ-079** `State` carries `needs_growth`, `depth_reached`, and a termination reason code so
  callers do not infer return causes from unrelated counters or buffer sizes.
- **REQ-080** Returning from a depth epoch solely because storage filled does not increment
  `goal_loop_iter`.
- **REQ-081** Resizing preserves every existing pytree leaf, likelihood-order entry, count,
  diagnostic, and random key exactly.
- **REQ-082** Padded storage entries contribute no prior volume, evidence, posterior mass, block
  multiplicity, or lineage count.
- **REQ-083** A result is built only after block capacity and lineage consistency have been
  validated over the valid sample prefix.

## Automatic Checkpointing

- **REQ-084** Local and distributed run, run-until-goal, explicit-resume, and single-depth run entry
  points accept a checkpoint directory and a cadence in seconds; checkpointing performs no
  filesystem operation when the directory is omitted.
- **REQ-085** Automatic checkpointing is opt-in and defaults to a one-hour cadence when a checkpoint
  directory is supplied. Cadence is checked only at coherent Python depth boundaries, and a changed
  final state is saved regardless of elapsed cadence.
- **REQ-086** A checkpoint serializes the entire `State` or `DistributedState` through the shared
  `Pytree.save` surface. Model, arguments, sampler, and runner compatibility are the caller's
  responsibility and are not fingerprinted or inferred by the checkpoint layer.
- **REQ-087** A state generation is written to a same-directory temporary file, flushed and fsynced,
  checksummed with SHA-256, and atomically published before a final atomic `CHECKPOINT` manifest
  commit. The containing directory is fsynced at each publication boundary on platforms that support
  directory fsync.
- **REQ-088** Loading verifies the exact manifest schema and state checksum before deserialization.
  Missing, malformed, unsupported, incomplete, and checksum-mismatched checkpoints fail with an
  actionable error rather than silently starting or rolling back.
- **REQ-089** The newest two state generations are retained, but recovery never silently falls back
  from a corrupt committed generation to an older state.
- **REQ-090** One process owns a checkpoint-directory lock for the complete run so two writers
  cannot resume and publish competing continuations.
- **REQ-091** A retryable distributed execution error checkpoints the complete `DistributedState`,
  including pending task identities, immutable requests, and provisional reservations, before
  exposing the error when checkpointing is enabled.
- **REQ-092** SIGINT checkpoints the latest coherent local or distributed continuation when enabled,
  then propagates KeyboardInterrupt. Checkpointed local depths return after a bounded number of
  replacement batches without host callbacks or extra goal evaluations. Distributed interruption
  cancels only its own runtime session after saving pending requests, fencing busy workers through
  the existing node restart lifecycle and preserving other registered sessions.
- **REQ-093** Checkpoints use trusted Python pickle serialization and are recovery artifacts for a
  compatible Python environment, not a safe untrusted-data or archival interchange format.

## Allocation And Seed Scheduling

- **REQ-094** Supported allocation targets are uniform, evidence improving, and posterior improving,
  individually or in normalized nonnegative weighted combinations.
- **REQ-095** Allocation utilities use expectation-based block volumes and cumulative reductions
  rather than Monte Carlo evidence draws inside the depth loop.
- **REQ-096** Plan eligible thread heads in bounded seed reservation windows without sorting
  sample payloads or exposing a replacement count as an execution setting.
- **REQ-097** Stationary seed eligibility is determined from each candidate's likelihood and
  recorded parent contour.
- **REQ-098** Seed reuse is prevented only among simultaneous children of the same parent contour;
  seeds for distinct parent contours do not need to be globally distinct.
- **REQ-099** If a requested parent has no stationary seed, work is reassigned to the closest valid
  contour that has an eligible stationary seed and the child records that actual contour.
- **REQ-100** Seed-reuse and reparenting event counters are not part of the user-facing result
  schema.

## Constrained Sampler

- **REQ-101** The release sampler supports explicitly isotropic directions and perfect
  unit-hypercube bracketing with greedy interval shrinkage, preserving isotropic directions as an
  explicit correctness reference and fallback.
- **REQ-102** On multidimensional nonperiodic models the slice sampler defaults to caching
  a regularized covariance of classic points alive at the dispatch contour (birth at or
  below it, death strictly above it).
  Each chain's direction fit excludes its own seed. Transform standard Gaussian draws by the
  fitted Cholesky factor and normalize them to unit length. The fit is frozen within chains,
  refreshed at a configurable change in expected log prior volume and persisted on state.
- **REQ-104** Optional exact Hessian directions use the actual cube log-likelihood Hessian, the
  pre-dispatch observed peak and an endpoint angular-density Metropolis correction.
- **REQ-105** The reflection sampler alternates ordinary slices with reversible midpoint paths,
  checking strict support at the endpoint and retaining rejected states. Coordinate chords are
  the default and visit each axis once per independent random sweep. Isotropic chords remain
  available. Both use a fresh dense Gaussian velocity for each path. Unless explicitly set,
  the cycle count is max(18, D) for D scalar cube coordinates. Resolve it for the active
  model inputs before sizing phantom storage.
- **REQ-262** Reflection runs adapt the central step by default. Diagonal velocity scaling
  is opt-in. Requests freeze the independently selected settings. Updates use only
  completed, current-generation non-root chains, after at least 150 such replacements. Preserve
  partial windows and settings on compatible resume, independently of phantom retention. Use
  circular distances for periodic coordinates and scale drift and gradient consistently.
- **REQ-106** Logical IDs and random streams are independent of the local runner's
  `likelihood_batch_size`. Apply that cap to ready evaluations including roots, gradients
  and Hessians. Discard filler results from scientific state, tuning and counts.
- **REQ-107** Scheduled built-in samplers resume independent chains and refill finished
  slots from queued work. Keep scalar and complete-chain reference implementations.
- **REQ-108** Continuation batching preserves every chain's scalar PRNG stream, strict parent
  contour, stationary seed, generated phantom order, classic child, and logical likelihood count.
- **REQ-109** Retained phantoms are the earliest generated intermediate states of a chain, are
  ordered as generated, and exclude the final classic child.
- **REQ-110** Merely enabling phantom retention cannot change the number of slice transitions or
  random choices that determine the final classic child.

## Shrinkage And Evidence

- **REQ-111** Singleton blocks set equality concentration and equality phantom contribution to
  exactly zero and implement their complement as `A - B`.
- **REQ-112** Plateau blocks use the paper's three-class concentrations with the configured equality
  prior, whose current neutral value is epsilon equal to one half.
- **REQ-113** The classic expectation calculation supplies depth conditions at planning or drain
  boundaries and inexpensive state summaries; it is not maintained per replacement batch.
- **REQ-114** State and result evidence summaries use classic expectation calculations. A separately
  keyed Monte Carlo method defaults to classic shrinkage and explicitly opts into phantom
  conditioning, returning its own evidence draws and summaries.
- **REQ-115** The default phantom gate uses the Kish participating-cluster count with `C_min = 20`,
  while public final-inference APIs may accept an explicit alternative threshold.
- **REQ-116** One Gamma(1, 1) weight is drawn per phantom cluster and Monte Carlo draw and is reused
  for all counts and blocks from that cluster.
- **REQ-117** Monte Carlo shrinkage supports bounded batching so requested draw count does not
  require materializing every draw and every block at once.
- **REQ-118** Final evidence sampling defaults to an economical result without per-draw block
  diagnostics and evaluates at most 64 independent draws per batch unless explicitly changed.
- **REQ-119** Evidence batches execute sequentially at device runtime, or synchronize at a host
  batching boundary, so asynchronous dispatch cannot make several nominally bounded workspaces live
  concurrently.
- **REQ-120** Batched per-block evidence moments are merged from first and second sufficient
  statistics; batches are not averaged with equal weight when the final batch is partial.
- **REQ-121** Phantom coordinates are not required for evidence conditioning once likelihoods,
  validity, cluster identity, and parent-contour metadata have been retained.

## Defaults And Scientific Comparability

- **REQ-122** Both runners default to `ReflectionSampler()` and a root out-degree of
  thirty times unit-hypercube dimensionality. Reflection configuration warns once per
  resolution about all named prior outputs with neither floating nor complex dtype,
  without changing the sampler. Explicit ordinary slice sampling needs no gradients.
  Preserve the internal seed reservation horizon of the smaller of root degree and
  ten times dimensionality.
- **REQ-123** Default evidence stopping uses `log1p(1e-3)` so v2 and v3 scientific comparisons use
  the same remaining-evidence condition.
- **REQ-124** Benchmark comparisons explicitly report and match termination condition, root or
  live-point count, slice count, phantom setting, hardware, precision, and compilation treatment.
- **REQ-125** Standard-problem acceptance retains the established tolerances in
  `cicd/tests/test_ns_standard_problems.py`; v3 may not pass by loosening those tolerances.
- **REQ-126** Standard-problem tests exercise phantom collection both disabled and enabled and
  assess Monte Carlo evidence estimates against known expectations.
- **REQ-127** The standard 18-dimensional stiff curved ridge from #312 uses the supported midpoint
  reflection sampler with two coordinate sweeps and 150 roots. Compare the known log evidence
  with the classic estimate, classic Monte Carlo estimate, and phantom-conditioned Monte Carlo
  estimate at two quoted standard deviations. Report empirical coverage over independent trees
  separately.
- **REQ-128** Release evidence uses approximately thirty independent seeds per standard problem and
  reports each problem separately rather than pooling unlike problems into one row.
- **REQ-129** Per-problem release evidence reports log-evidence bias, root-mean-square error,
  normalized-error mean and dispersion, reported uncertainty, likelihood evaluations, wall time, and
  posterior diagnostics where a reference posterior exists.
- **REQ-130** v2 and v3 performance comparisons use the same scientific stopping rule and equivalent
  sampler budgets; defaults are never assumed silently in the report.
- **REQ-131** Phantom-off and phantom-on comparisons report both how many phantoms were retained and
  how many blocks passed the conditioning gate.
- **REQ-132** Difficult multimodal problems, including spike-slab mode-weight recovery, are judged
  on posterior mode weights as well as aggregate evidence error.
- **REQ-133** Diagnostic artifacts for maintained benchmark runs include corner plots and evidence
  or shrinkage diagnostics sufficient to investigate anomalous per-problem results.
- **REQ-134** JAXNS v3 must be at least as accurate and performant as the latest released v2 on the
  maintained standard-problem benchmark, with regressions explained and resolved before release.

## CI/CD Test Ownership

- **REQ-135** Maintain stable, unique requirement identifiers in this document. Keep older
  identifiers stable when wording or section order changes.
- **REQ-136** Every unit test declares one or more valid requirement identifiers through a pytest
  requirement marker. A marker may cover several requirements.
- **REQ-137** Every requirement is exercised by at least one collected unit test. Several unit tests
  may exercise the same requirement.
- **REQ-138** CI validates requirement-marker coverage, repository structure and contributor review
  checks on feature pull requests.
- **REQ-139** Feature pull requests into develop run unit tests and reviewer checks. Release pull
  requests from develop into main additionally run the system tests.
- **REQ-140** The unit-test workflow is a required pass for Python 3.10, 3.11, 3.12, 3.13, and 3.14.
- **REQ-141** Complete unit-suite collection fails on a missing link in either direction. A targeted
  test selection validates its own markers without requiring unrelated tests.
- **REQ-142** System tests have an explicit design specification and validate composed public
  behavior rather than private implementation state.
- **REQ-143** Demos are executable, deterministic, network-independent examples of supported user
  workflows and contain enough assertions to fail when the demonstrated contract drifts.
- **REQ-144** Demos run automatically on `develop` after feature integration.
- **REQ-145** Maintained benchmarks exercise production entry points, keep validation and
  compilation outside timed steady-state regions, and record enough metadata for comparisons across
  commits.
- **REQ-146** Benchmark programs are not ordinary unit tests and do not make a pull request fail
  solely because shared-runner wall time fluctuates.
- **REQ-266** The lensed-quasar showcase fits one shared source with a delayed second
  image and a brightness trend. Check its normalized likelihood and an independent
  trend-marginalized delay calculation, preserve posterior weights in the offline
  viewer and use reproducible fixed requests for the separate throughput benchmark.
- **REQ-263** The performance suite crosses uniform and evidence-improving allocation with
  five slices per dimension and the default reflection sampler. Report separate bias and
  RMSE on high-dimensional curved, weak-mode and many-mode targets, total evaluations to an
  explicit uncertainty goal, and warm single-process and distributed wall time on those same
  challenging targets with inexpensive likelihoods. Pair seeds across settings and runners,
  report missed goals and show evidence and posterior errors alongside timing.
- **REQ-265** The multi-node pulsar walkthrough fits the same 29-parameter timing model
  locally and across workers. Keep the third campaign out of the fit, check the response
  likelihood and dynamics against independent calculations, preserve posterior weights
  in the forecast, and report worker utilization without machine identifiers.

## Model And Configuration Ownership

- **REQ-147** The runner owns its model and default depth condition. Constrained samplers receive
  the model explicitly when executing a request rather than retaining another model.
- **REQ-148** Local and distributed construction share default resolution. Distributed execution
  neither constructs a local runner nor exposes a replacement width.
- **REQ-149** Posterior resampling returns equally weighted posterior samples with integration
  methods, without copying run-level evidence, uncertainty, ESS, or race metadata.

## Model And Prior Measure

- **REQ-150** A model defines a likelihood over a normalized prior measure, and the evidence is the
  prior expectation of that likelihood.
- **REQ-151** Sampling the model's unit-hypercube representation and transforming it to parameter
  space produces draws from the declared prior, including declared parameter dependencies.
- **REQ-152** Evaluating a model through its unit-hypercube representation gives the same likelihood
  as evaluating the corresponding transformed parameter values.
- **REQ-153** Model arguments and parameters used to create a run remain the arguments and
  parameters associated with every state and result derived from that run.
- **REQ-154** A model's reported unit-hypercube dimensionality equals the number of scalar
  unit-hypercube coordinates consumed by its prior transformation.
- **REQ-155** A declared continuous periodic coordinate identifies its two unit-hypercube endpoints
  while preserving the normalized prior measure and canonical storage in the half-open unit
  interval.
- **REQ-156** Model sanity checks report invalid raw outputs before likelihood conversion, while
  accepting explicit zero likelihoods.
- **REQ-157** Normal model evaluation maps NaN log-likelihoods to zero likelihood throughout
  sampling, retaining the prior mass of those regions.
- **REQ-264** A model uses float32 by default or an explicitly selected float32 or float64
  for unit-cube coordinates and unconstrained parameters. The choice survives compilation,
  checkpoint resume and worker registration. Unsupported precision requests fail explicitly.

## Strict Constrained-Prior Sampling

- **REQ-158** Every nested-sampling contour is strict: a point satisfies contour lambda exactly when
  its likelihood is greater than lambda.
- **REQ-159** A classic child associated with a parent contour has the constrained-prior marginal
  distribution above that parent contour.
- **REQ-160** A constrained-sampling transition leaves the parent constrained-prior distribution
  invariant.
- **REQ-161** Every emitted classic child satisfies its recorded parent contour strictly.
- **REQ-162** A seed used for a constrained chain is stationary for the requested parent contour
  before the chain starts.
- **REQ-163** Changing how valid constrained-sampling work is batched or scheduled does not change
  the marginal law of any classic child.
- **REQ-164** Changing the chart origin of a periodic coordinate does not change the constrained
  target, while non-periodic coordinates retain their hard unit-hypercube endpoints.
- **REQ-165** Likelihood-evaluation accounting for a generated sample counts every likelihood
  evaluation used to generate that sample and no evaluations belonging to another sample.

## Race Tree

- **REQ-166** Every classic sample has exactly one parent contour, while the sentinel root has no
  parent and has strictly positive out-degree.
- **REQ-167** A sample's out-degree is exactly the number of classic children generated from that
  sample's contour.
- **REQ-168** The sentinel out-degree plus all classic-sample out-degrees equals the number of
  classic samples in a complete stored race tree.
- **REQ-169** The first race has active lineage count equal to the sentinel out-degree.
- **REQ-170** After one sample arrives with out-degree d, the active lineage count changes from K to
  K minus one plus d.
- **REQ-171** Every valid race arrival has a strictly positive incoming active-lineage count.
- **REQ-172** The likelihood contours and out-degrees determine the race shrinkage law independently
  of the physical storage order of samples.
- **REQ-173** Permuting samples within an equal-likelihood block does not change block lineage
  counts, shrinkage, evidence, or posterior mass.

## Likelihood Blocks And Plateaus

- **REQ-174** All classic samples at the same likelihood form one block, and distinct valid blocks
  are ordered by strictly increasing likelihood.
- **REQ-175** A block's multiplicity is the number of classic samples at its likelihood and its
  out-degree is the sum of their out-degrees.
- **REQ-176** A block cannot contain more race arrivals than its incoming active lineage count.
- **REQ-177** The probability beyond a block is the strict prior-volume ratio across that block, the
  equality probability is the atom at the block likelihood, and the remaining probability is the
  open race interval.
- **REQ-178** The beyond, equality, and open-interval probabilities of every valid block are
  non-negative and sum to one.
- **REQ-179** A singleton block is not evidence for a likelihood atom and uses the exact two-class
  shrinkage law Beta(K, 1).
- **REQ-180** A plateau block with multiplicity greater than one uses a three-class model that
  separates strict volume beyond the plateau, equality-atom mass, and the open race interval.
- **REQ-181** Equality-atom posterior mass for a plateau is divided equally among the classic
  samples in that plateau.
- **REQ-182** Strict prior volume after a plateau excludes the plateau's equality-atom mass.

## Classic Shrinkage, Evidence, And Posterior Mass

- **REQ-183** The initial prior volume is one and the valid strict prior-volume sequence is
  non-increasing and remains between zero and one.
- **REQ-184** Every valid evidence contribution and unnormalized posterior weight is non-negative.
- **REQ-185** Evidence and posterior calculations use the strict volume beyond each block rather
  than a race rank censored inside a plateau.
- **REQ-186** Normalized posterior weights over valid samples sum to one whenever the evidence is
  finite and positive.
- **REQ-187** Classic Monte Carlo shrinkage draws follow the same block probability model used by
  the corresponding classic expectation calculation.
- **REQ-188** Increasing the number of independent shrinkage draws makes Monte Carlo evidence
  summaries converge to the moments implied by the classic shrinkage model.
- **REQ-189** Evidence and posterior results are invariant to a compatible reordering of stored
  classic samples.

## Phantom Samples And Conditioning

- **REQ-190** Phantom samples are auxiliary constrained-prior observations and never participate as
  arrivals or lineages in the classic race tree.
- **REQ-191** Every phantom cluster is associated with one classic child and contains only a
  start-prefix of retained chain states generated under that child's recorded parent contour, with
  the final classic replacement excluded.
- **REQ-192** Retained phantom states have the constrained-prior marginal distribution of their
  cluster's parent contour.
- **REQ-193** Dependence within a phantom cluster is preserved by sharing one random cluster weight
  across all observations and all blocks contributed by that cluster in one shrinkage draw.
- **REQ-194** Changing how independent final Monte Carlo draws are batched does not change
  phantom-cluster identity, the joint shrinkage law, or the evidence distribution.
- **REQ-195** Selecting a shorter phantom-conditioning prefix uses the first requested retained
  states of every cluster and is equivalent to physically truncating the result's phantom axis to
  that prefix.
- **REQ-196** Phantom clusters treated as independent contributions originate from independently
  initialized stationary chains.
- **REQ-197** A phantom contributes to a block only when its cluster parent contour is no stricter
  than the preceding block contour and the phantom lies beyond that preceding contour.
- **REQ-198** For a plateau block, an eligible phantom is classified exactly once as beyond the
  block, equal to the block, or in the open race interval.
- **REQ-199** For a singleton block, phantom conditioning remains a two-class model: an eligible
  phantom is either beyond the block or in its complement, and no equality class is introduced.
- **REQ-200** Phantom conditioning is applied to a block only when the participating clusters
  provide the configured minimum effective independent information.
- **REQ-201** When phantom conditioning is inactive for a block, that block has exactly the classic
  shrinkage law.
- **REQ-202** When all eligible phantom clusters are independent singletons, phantom conditioning
  reduces to ordinary conjugate categorical-count conditioning.
- **REQ-203** Collecting or retaining phantoms does not change the classic samples, race tree, or
  classic-conditioned result for the same random run.
- **REQ-204** Phantom-conditioned evidence is an optional final inference over a completed state and
  does not alter the state used to generate the race.

## Lineage Allocation And Work Scheduling

- **REQ-205** A generated edge from parent likelihood L_i to child likelihood L_j adds one active
  lineage to every existing block whose likelihood satisfies L_i less than L_g less than or equal to
  L_j.
- **REQ-206** The allocation gap at a block is the positive part of its target lineage count minus
  its current lineage count.
- **REQ-207** Advancing a logical thread fills allocation gaps only along contours crossed by the
  generated lineage.
- **REQ-208** A parent selected for new work is chosen from a contour with an outstanding allocation
  gap or from a scientifically equivalent seedable reparenting contour.
- **REQ-209** A seed is eligible for parent contour lambda only when its likelihood is greater than
  lambda and the contour from which it was generated is no greater than lambda.
- **REQ-210** Concurrent children requested from the same parent contour use distinct eligible seeds
  whenever enough distinct eligible seeds exist.
- **REQ-211** Reparenting caused by a lack of stationary seeds preserves the constrained-prior law
  required by the newly recorded parent contour.
- **REQ-212** Allocation strategy may change where precision is added but cannot change the
  shrinkage law implied by the completed race tree.

## Run Control, State, And Resumption

- **REQ-213** A state contains all scientific data and random-stream position needed to continue its
  run without hidden mutable sampler state.
- **REQ-214** Resuming a state with its stored random-stream position is scientifically equivalent
  to uninterrupted continuation under the same conditions.
- **REQ-215** Automatic checkpoint resume restores exactly the last committed full run state,
  including its random stream and any retry-stable distributed work.
- **REQ-216** An interrupted or corrupted checkpoint cannot be accepted as a valid run state, and
  corrupted state bytes are rejected before deserialization.
- **REQ-217** The user-supplied goal condition is evaluated against complete immutable run states
  and determines successful user-goal termination.
- **REQ-218** A depth condition bounds one allocation epoch without being reported as successful
  satisfaction of the user's outer goal.
- **REQ-219** Depth-loop evidence and posterior-tail conditions use the expected classic shrinkage
  path reconstructed at planning or drain boundaries and do not use phantom-conditioned Monte Carlo
  draws.
- **REQ-220** A finite scientific sample limit is never exceeded, including by a partially filled
  replacement batch.
- **REQ-221** A run that cannot satisfy its goal returns its resumable state rather than silently
  claiming that the goal was met.
- **REQ-222** Retrying one logical sampling task preserves its original random choices and can
  change committed scientific state at most once.
- **REQ-223** In distributed execution every likelihood evaluation, including root initialization,
  executes on a registered worker and not in the scientific coordinator process.
- **REQ-224** Joining, losing, or replacing worker capacity cannot discard or duplicate a logical
  task, and cannot permanently close an active run to later compatible capacity.
- **REQ-225** Losing every distributed worker leaves scientific state unchanged and waits for
  compatible capacity rather than converting worker starvation into a scientific run failure.
- **REQ-226** A resumable distributed checkpoint identifies every outstanding logical sample and its
  random stream without treating an unreturned sample as an observed race-tree arrival.
- **REQ-227** A completed distributed state exposed to a user contains no provisional lineage or
  uncommitted sampling work.

## User-Facing Results

- **REQ-228** Converting a state to results preserves every valid classic sample and excludes every
  unused capacity entry from user-facing sample statistics.
- **REQ-229** User-facing evidence sampling defaults to classic conditioning and requires an
  explicit opt-in to phantom conditioning.
- **REQ-230** Classic evidence sampling remains available whether or not phantom samples were
  collected.
- **REQ-231** Phantom evidence sampling fails clearly when the state lacks the metadata required for
  valid conditioning.
- **REQ-232** Posterior resampling draws from the normalized posterior weights represented by the
  result.
- **REQ-233** Integrating a function over the posterior uses the result's normalized posterior
  measure and preserves the function's pytree structure.
- **REQ-234** Summary and plotting operations do not mutate the scientific result from which they
  are produced.
- **REQ-235** The default installation supplies plotting dependencies, scientific imports do not
  eagerly import them, and requesting plotting when they are unavailable fails with an actionable
  installation remedy.

## Randomness, Numerics, And Validation

- **REQ-236** Independent logical random choices use non-overlapping random streams derived from the
  run key.
- **REQ-237** Repeating a run with the same model, configuration, inputs, and random key reproduces
  the same scientific state on the same supported execution platform.
- **REQ-238** Changing only the random key may change a realization but does not change the target
  nested-sampling law.
- **REQ-239** Invalid shapes, invalid lineage capacity, inconsistent block membership, or
  incompatible phantom metadata fail visibly before producing scientific summaries.
- **REQ-240** Numerically stable evidence arithmetic represents values across the supported
  likelihood dynamic range without converting avoidable underflow or overflow into finite scientific
  conclusions.
- **REQ-241** Public effective-sample-size, uncertainty, and diagnostic quantities are finite
  whenever their mathematical inputs are finite and non-degenerate, and otherwise report the
  degenerate case explicitly.

## Scientific Calibration

- **REQ-242** On a problem with known evidence, repeated normalized evidence errors are centered at
  zero and have unit-scale dispersion when the reported uncertainty is calibrated.
- **REQ-243** On a problem with a known posterior, posterior estimates converge to the known
  posterior as independent nested-sampling information increases.
- **REQ-244** On a likelihood with known equality atoms, inferred strict volume and atom mass
  converge to their known values without treating singleton observations as atom evidence.
- **REQ-245** Enabling valid phantom conditioning may reduce uncertainty but does not introduce
  systematic evidence or posterior bias.

## Numerical utilities and benchmark controls

- **REQ-246** Independent compatible states merge their valid observations and preserve the
  resulting evidence and posterior.
- **REQ-247** Signed log-space and complex arithmetic preserve signs and cancellations through
  reductions.
- **REQ-248** Partial, JIT-wrapped and decorated prior models retain bound arguments, likelihood
  semantics and distinct compilation identities.
- **REQ-249** Cumulative operations and batched reductions agree with their sequential reference for
  supported operations, shapes and pytrees.
- **REQ-250** Weighted Gaussian-mixture fitting preserves normalized component weights, supports
  warm starts and excludes invalid or padded observations.
- **REQ-251** Repeated equivalent local runs reuse compatible compiled work with bounded memory
  growth.
- **REQ-252** A wrapped NumPy likelihood agrees with its scalar and vectorized JAX call paths.
- **REQ-253** Prior-model migration preserves supported conditional dependencies and rejects
  unsupported generator constructs.
- **REQ-254** Ellipsoid volume, coordinate transforms, covariance axes and enclosing ellipsoids
  agree with their geometric definitions.
- **REQ-255** Paper benchmark controls use their stated kernel and compute posterior diagnostics
  from the completed classic tree only.
- **REQ-256** TreeField operations preserve the wrapped pytree structure and agree with dense
  arithmetic when flattened.
- **REQ-257** Random orthogonal matrices preserve vector norms and the special orthogonal option has
  determinant one.
- **REQ-258** Sampling indices follows the requested weights and replacement policy.
- **REQ-259** Diagnostic plots follow prior-volume order and use the authoritative MAP and
  maximum-likelihood point. Summaries distinguish stopping reasons, lineage counts and posterior
  ESS.
- **REQ-260** Weighted summary statistics use the posterior weights, including dominant boundary
  mass and the Kish effective sample size.
- **REQ-261** Brute-force reference integration preserves input cube dtypes, integrates constant
  likelihoods over unit volume and agrees across batch sizes.
