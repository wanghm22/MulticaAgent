PASI-381 validation and promotion protocol
=========================================

Seven operators: abs, aminmax, topk, softmax, mv, mm, conv2d. Flash attention
forward source and benchmark must remain unchanged.

Roles have distinct ownership: Designer writes sketches; Coder implements
Triton kernels and host wrappers; Verifier alone runs remote measurements;
Conductor routes failures, records history and promotes verified winners.

Round 0 establishes correctness for each operator. Any failed baseline must be repaired using
Designer feedback for ALGORITHM/MEMORYPATTERN, or Coder feedback for
SYNTAX/APIMISUSE/RUNTIME, and revalidated before that operator's round 1 starts. Baseline
repairs are separate from the three optimization rounds.

Independent implementation may begin for already verified operators
while a different operator's baseline or earlier round is being repaired. The initial selection
manifest is explicitly PARTIAL until all seven passing sources exist; no
unverified placeholder source is created. Each operator advances only after
its own previous round winner is frozen; there is no cross-operator barrier.
A round manifest is COMPLETE only when all seven selections are recorded.
Published ready files are immutable and
allow Verifier to freeze and measure completed candidates while Coder writes
other operators. Only Verifier performs remote measurements.

For rounds 1, 2 and 3:

1. Freeze each operator's correct incumbent and record its source hash.
2. Designer specifies a candidate relative to that incumbent; Coder writes
   a separate candidate without overwriting the frozen version.
3. Verifier checks the original benchmark and additional semantic cases.
   Original benchmark assertions, reference math, dimensions and dtypes are
   unchanged. A crash, compile error, incorrect value/index, or unsupported
   public API case disqualifies the affected path.
4. Measure candidate and incumbent in the same isolated remote environment,
   sequentially to avoid interference, after warmup. Record seeds, affinity,
   thread counts, package versions, source hashes and sampling conditions.
   Repeated medians determine performance; uncertain improvements retain
   the incumbent. A rejected candidate still counts as an evaluated trial,
   never as a correct starting version.
5. Select separately for each operator among all previously correct versions
   and the current correct candidates. Save selected sources and a manifest
   containing correctness evidence, timings, winner and promotion reason.
6. The next round uses exactly those selected sources. Never advance a
   candidate whose correctness is still pending.

If a new boundary probe reveals that a previously accepted starting source
also fails, suspend that operator's lineage, preserve earlier snapshots as
superseded evidence, repair a fresh round0 in a separate recovery series,
then redo that operator's three optimization rounds. Other operators keep
their independently valid progress. A shared incumbent/candidate failure
is not converted to PASS or hidden as a successful subpath. The final
delivery manifests combine only the active correct lineage of each operator.

Final verification reruns the selected implementation on the original
benchmark, including the full 60-second performance window where runnable.
Reports distinguish the original repository source, the corrected baseline,
each candidate, and the selected final source. Report any performance loss,
unmeasured semantic coverage or environment blocker explicitly.

Scope clarification after the original extended run: the original seven
benchmark workloads define the primary performance domain. Extended cases
check affected paths and prevent regressions. Previously unsupported inputs
are reported as existing limits, separately from passing coverage; this task
does not claim to implement the entire PyTorch API. In particular, original
BF16 compiler failures in aminmax/softmax/mv/mm/conv2d and the original topk
nonlast-dimension assertion may be recorded without repeatedly compiling
them. Abs BF16 and original topk BF16 passed, so their replacement paths must
preserve that capability. Existing functional bugs in scalar/complex abs,
NaN or strided aminmax, out interfaces, strided/nonfinite softmax and mm
empty-K/SYRK are repaired and rechecked before the counted rounds.

Implementation exceptions and recoveries are recorded as:
next_agent, error_classification, root_cause_analysis, suggestion,
iteration_note. No candidate is reported as faster without measured evidence.
