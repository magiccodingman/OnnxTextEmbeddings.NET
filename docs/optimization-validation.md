# Optimization scope and validation

The review implementation reduces repeated deterministic work and limits document inference admission while keeping the existing semantic transforms.

## Immutable SRHT plans

`SRHT-v1` signs and coordinate ordering depend on the source dimension, not on vector contents or target dimension. The implementation now builds one immutable plan for a source dimension and reuses it across vectors and target dimensions. Transform arithmetic, coordinate tie-breaking, normalization for ordinary values, child fingerprint derivation, and `SRHT-v1` profile metadata remain unchanged.

The cache retains at most 16 plans and at most 1 MiB of sign and coordinate arrays. Container/object overhead is additional. Creation and eviction are protected by one lock; callers use immutable plans after leaving it. A plan larger than the retained-byte budget is computed for that call and not stored. Such very large uncommon dimensions can still consume substantial temporary allocation and repeat setup work; the bound is on retained cache memory.

`SrhtPlanCacheTests` compares every FP32 bit against a frozen pre-cache implementation across power-of-two and non-power-of-two source dimensions, including 2048-to-512 and 2048-to-1024. It also exercises concurrent reuse with different target dimensions, eviction pressure, oversized plans, and identity-version preservation. The numerical boundary continues to reject zero vectors.

```bash
dotnet test tests/OnnxTextEmbeddings.Tests/OnnxTextEmbeddings.Tests.csproj \
  -c Release -p:UseLocalStackDependencies=true \
  --filter FullyQualifiedName~SrhtPlanCacheTests
```

### Measured production-cache result

The standalone probe in [`eng/measure-srht.cs`](../eng/measure-srht.cs) compares a frozen pre-cache numerical implementation with the actual production cache, including its lookup and locking cost. It checks exact FP32 bits before timing, warms both paths, then alternates five baseline and production batches of 200 calls. Tiered compilation is disabled so later cases do not benefit from a different JIT tier than earlier ones.

On December 1, 2026, the probe passed **320 of 320 exact vector comparisons** on .NET 10.0.15, Debian 13, x64. The process reported one available processor (`DOTNET_PROCESSOR_COUNT=1`), and its managed heap was capped at 256 MiB for the constrained review host. The following values are medians from that one host; allocations are per-call measurements rounded to bytes.

| Dimensions | Uncached time | Production cache time | Relative speed | Uncached allocation | Cached allocation |
| --- | ---: | ---: | ---: | ---: | ---: |
| 384 → 128 | 631.93 µs | 2.76 µs | 228.8× | 232,597 B | 4,656 B |
| 768 → 256 | 1,241.48 µs | 5.61 µs | 221.2× | 464,725 B | 9,264 B |
| 1024 → 512 | 1,479.10 µs | 6.83 µs | 216.5× | 534,661 B | 10,288 B |
| 2048 → 512 | 3,172.28 µs | 12.82 µs | 247.4× | 1,067,141 B | 18,480 B |
| 2048 → 1024 | 3,302.80 µs | 14.83 µs | 222.7× | 1,077,381 B | 20,528 B |

The large difference comes from removing per-vector SHA-256 sign generation and coordinate sorting. These are **warm numerical transform measurements**, with about 98% less per-call allocation in these cases. They do not measure ONNX inference, the public serialization wrapper, cold plan construction, concurrent service throughput, or retrieval quality. Retained plan memory is bounded separately as described above.

Full individual batches, environment metadata, the frozen baseline commit, and a SHA-256 of the measured production assembly are recorded in [`srht-production-2026-12-01.json`](benchmarks/srht-production-2026-12-01.json). The review host's file-app restore timed out under resource contention, so this recorded run compiled the same probe directly with the SDK compiler against the clean Release core assembly; the actual numeric production code was not replaced with a cache prototype.

The documented file-app command was subsequently verified with `UseReviewStackPackages=true` against the pinned companion packages: it exited successfully, produced valid JSON and passed all 320 exact comparisons. Its explicit JSON writer keeps the trimming/AOT analyzers enabled without reflection-serialization warnings. CI also runs the file app and uploads its report.

To reproduce with the .NET 10 SDK and sibling source checkouts:

```bash
dotnet run --file eng/measure-srht.cs -c Release -p:UseLocalStackDependencies=true
```

Omit the local-stack property when using the coordinated fixed packages. The file app disables tiered compilation itself; use the JSON's environment controls when comparing closely with the recorded run. The first-call timing includes setup/JIT and may reuse a source-dimension plan from an earlier case, so it should not be interpreted as a separate cold-start benchmark.

## Document work admission

The document path uses at most `TotalConcurrentRequests` asynchronous chunk workers for one document. Previously it created one task per chunk and let all those tasks compete to write to the bounded runtime queue. A bounded queue alone did not bound the number of waiting tasks.

Results are written by original chunk index, preserving output order. One generation lease spans the entire document, so a model swap cannot mix coordinate systems between chunks. The chunker checks cancellation during section traversal, splitting, packing, and corrective token-budget fitting.

This is not a streaming document API: the chunk list, prepared token arrays, and result array are still retained for the call. Multiple concurrently submitted documents also have independent worker limits. Measure process memory and admission at the application level before selecting a global concurrency limit for very large workloads.

## Source-range lookups

Monotonic tokenizer offsets now use two binary searches to find a chunk's token range. Duplicate offsets are supported. Tokenizers that return non-monotonic offsets retain the earlier ordered scan, preserving their existing behavior. The tests cover duplicate and unusual offsets plus real native offsets for emoji, accented text, and non-Latin characters.

The token-budget fitting loop remains conservative: a tokenizer's count for a text prefix is not assumed to be a monotonic function suitable for binary search.

## Native pooling allocation

For a dense token-state output `[1,T,D]`, the executor reads the live tensor buffer directly while the ONNX result collection owns it. It allocates the final `D`-element pooled vector, without copying all `T*D` floats into another managed array first. Non-dense tensors use indexed access. Sentence-vector outputs still need their returned vector allocation.

`NativeInferenceContractTests` checks masked pooling with an actual ONNX constant graph, as well as mismatched sequence length, multiple output rows, and all-masked rejection. Pooling uses the existing mean-and-L2 policy.

## Experiments that remain workload dependent

The changes above do not establish an end-to-end inference or retrieval-quality improvement. The following experiments should use pinned graph/tokenizer digests and representative production inputs:

| Experiment | Compare | Acceptance criteria |
| --- | --- | --- |
| ONNX concurrency | A single session with 1, 2, 4, and 8 admitted requests, then additional sessions only if memory permits | Sustained throughput and p50/p95/p99 latency improve at the application's concurrency; memory fits the deployment budget. |
| Large-document admission | Pre-change and bounded-worker paths at increasing chunk counts and simultaneous document counts | Identical ordered output/provenance for the same generation; fewer waiting task allocations; no unacceptable cancellation latency. |
| Pooling allocations | `[1,T,D]` outputs at production sequence lengths and embedding dimensions | Same normalized values; removal of the extra `T*D*sizeof(float)` managed buffer from each token-output inference. |
| Reduction quality | Full dimensions versus the deployed SRHT target dimensions and storage formats | Recall@k, MRR or nDCG on labeled queries meets the application's explicit quality budget. |
| Document aggregation quality | Existing multi-vector search versus each configured single-vector aggregation policy | Retrieval metrics meet a predeclared budget; measure short and long documents separately. |
| Streaming/batching design | A future streaming chunk interface or true multi-row model batches | Stable provenance, exact identity compatibility, bounded memory, correct per-row masks, and measured throughput gains. |

The repository's BenchmarkDotNet vector benchmarks remain useful for numeric storage and cosine operations:

```bash
dotnet run -c Release --project benchmarks/OnnxTextEmbeddings.Benchmarks \
  -p:UseLocalStackDependencies=true
```

Synthetic SRHT timing isolates the transform. It must not be reported as an ONNX-inference speedup or a retrieval-quality result.
