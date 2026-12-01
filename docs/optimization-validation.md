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
