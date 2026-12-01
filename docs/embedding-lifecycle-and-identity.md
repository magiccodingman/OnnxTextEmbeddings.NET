# Embedding lifecycle and identity migration

Each admitted embedding operation owns one immutable model generation: its tokenizer, chunker, ONNX runtime, selected model snapshot, embedding-space identity, and retained artifact lease. This applies to token-count operations, queries, and an entire document including every chunk.

## Model updates

`UpdateModelAsync` resolves a candidate, loads its tokenizer and native model, and runs validation inference before publication. A failed candidate leaves the serving generation available. Publication replaces the complete generation under the same lock used to admit operations.

| Operation at publication | Behavior |
| --- | --- |
| Query or token-count operation already admitted | Finishes using its original generation. |
| Document already admitted | Every chunk continues using its original generation, including chunks that have not started inference yet. |
| Operation admitted after publication | Uses the replacement generation. |
| A second model update | Waits until the previous update finishes retiring its old generation. |

Caller cancellation can prevent publication before a remote artifact promotion commits. Once its cache pointer commits, the live service publishes the matching generation even if the caller cancels. Service disposal still closes admission and prevents publication into a disposed service.

The update task waits for old operations to drain and for old native resources to be disposed. New requests can use the replacement while that drain is in progress. Consequently, an update can remain incomplete even though `ModelInfo` already describes the replacement. No long-held service lock is needed during inference or draining.

Each managed snapshot stays protected by an independent `ModelArtifacts.NET` snapshot lease until its generation has drained and its runtime and tokenizer have been disposed. Candidate promotion releases the candidate lease without releasing that independent generation lease. Cache cleanup can therefore run concurrently in other processes without deleting a live managed generation's files.

Local-directory sources remain caller-owned. Use a dedicated directory containing only model assets, including any external weights. Treat its files as immutable while they are in use; publish model changes into a new versioned directory instead of rewriting loaded ONNX files in place. This also protects any later native-session recovery from reloading different bytes at the same path.

## Cancellation and disposal

Disposal closes admission immediately, cancels the service lifetime, joins initialization or update work, and then drains the last active generation. Concurrent `DisposeAsync` calls share the same completion task. A candidate that finishes construction after disposal begins cannot become the serving generation.

The ONNX executor uses a separate `RunOptions` instance for each invocation and requests native termination when its cancellation token is canceled. Cancellation is cooperative: the task and generation lease remain alive until execution has relinquished its input and output memory. Disposal therefore waits for native work to unwind; it does not release an in-use tokenizer or model snapshot early.

Applications that construct services themselves must dispose the embedding service before its artifact manager. The provided dependency-injection registration creates that dependency relationship and supports asynchronous provider disposal.

## Identity contract version 2

The historical fingerprint hashed a directory's runtime assets. Selecting two different ONNX graphs from the same directory could therefore give different coordinate systems the same fingerprint. A directory hash also did not identify the effective tokenizer or output interpretation policy.

Newly generated identities have `EmbeddingSpaceIdentityVersion = 2`. Their base fingerprints begin with `ote-space-v2:` and hash the following length-delimited, versioned inputs:

- The selected ONNX graph's canonical relative path.
- The selected tokenizer's canonical relative path.
- The effective tokenizer policy: complete text, with serialized truncation and padding disabled.
- The executor policy: first graph output (FP32), one batch row, mask-aligned mean pooling for token outputs, and L2 normalization.
- Canonical relative paths and SHA-256 content digests of all assets in the acquired snapshot, sorted with ordinal comparison.

Absolute installation paths are excluded, so identical snapshots produce the same identity in different installation roots. Local directories include all files, and HTTP manifest sources include every declared asset. Declare all model files in the manifest, including external tensors with custom names. Automatic Hugging Face selection recognizes the standard runtime suffixes `.onnx`, `.json`, `.txt`, `.model`, `.data`, and `.onnx_data`. Use a curated local directory or a complete HTTP manifest if a model uses other suffixes. A change to an unused snapshot file can also change the fingerprint.

When a source contains multiple ONNX graphs, set `Model.ModelFile` explicitly unless a unique `model.onnx` supplies the unambiguous default. Multiple `tokenizer.json` files are rejected; provide a source containing the one tokenizer appropriate to the selected graph.

The identity version is independent of the serialized document protocol version. Older serialized identities that omit the new field deserialize with `EmbeddingSpaceIdentityVersion = 1`. Numeric storage conversion retains the identity. Dimension reduction derives a child fingerprint and retains the identity version. A version-2 reduced fingerprint is an opaque hash and need not start with `ote-space-v2:`; use the version field for inventory and the complete fingerprint for compatibility.

`ModelInfo.LegacyEmbeddingSpaceFingerprint` exposes the historical directory digest for migration inventory. A match to that value does **not** prove which graph generated an old vector or whether a truncated tokenizer silently omitted its text. It never authorizes automatic relabeling.

## Migrating persisted vectors

Regenerate stored vectors under the version-2 contract before comparing them with newly generated version-2 queries. This is an intentional compatibility boundary.

1. Inventory stored identities, selected graph settings, tokenizer files, model versions, dimension-reduction profiles, and original text availability. Treat missing identity-version fields as version 1.
2. Create a separate target index or collection for version-2 embeddings. Retain the existing index while rebuilding so its records are available for rollback and comparison.
3. Re-embed source documents with the exact production graph and tokenizer selection. Apply the same configured document aggregation, dimension reduction, and storage format used by the query pipeline.
4. Validate record coverage, character/token provenance, vector dimensions and fingerprints, and representative retrieval results against the source corpus.
5. Switch the query generator and index together after validation. Retire the old index according to the application's normal retention process.

Do not copy old vector bytes into the new index and replace only their fingerprint or version field. If original text is unavailable, keep those records in their legacy space until the source can be recovered or the application can independently establish a valid migration. The library supplies no automatic conversion from unknown legacy model output to a version-2 embedding.

The SRHT plan-cache optimization preserves the existing `SRHT-v1` coordinate transform for valid ordinary inputs. It does not itself require a new reduction profile. Regeneration here is required by the base model/tokenizer identity change and the correction of previously truncated inputs.

## Tokenizer and native-model contract

The tokenizer loads a private configuration with truncation and padding disabled; the acquired tokenizer file is never modified. Source counts represent all source tokens. Input counts include the tokenizer's real special tokens. An over-limit query fails explicitly, while documents are chunked to the configured limit without silently losing the tail of the text.

The executor accepts FP32 sentence output shaped `[D]` or `[1,D]`, or token states shaped `[1,inputTokenCount,D]`. Token states are pooled across active attention-mask positions and normalized. Multiple batch rows, mismatched sequence lengths, and an entirely masked token output are rejected. The first graph output remains the selected embedding output. Models requiring different output selection, input types, static padding, custom pooling, or batching need an explicit adapter contract; merely having an `.onnx` file is insufficient.

## Regression coverage

The tests embed valid tiny ONNX graphs and load the real native tokenizer without model downloads or Python. They cover orthogonal graphs in one directory, unchanged-model checks, root-independent identity, ambiguous tokenizer rejection, serialized truncation, left/right padding and special tokens, Unicode chunk provenance, query/document hot swaps, failed candidate validation, concurrent disposal, disposal during model construction, and native pooling/shape validation.

With the sibling stack checkouts available, run:

```bash
dotnet test tests/OnnxTextEmbeddings.Tests/OnnxTextEmbeddings.Tests.csproj \
  -c Release -p:UseLocalStackDependencies=true \
  --filter 'FullyQualifiedName~EmbeddingIdentityTests|FullyQualifiedName~EmbeddingLifecycleTests|FullyQualifiedName~NativeTokenizerPolicyTests|FullyQualifiedName~NativeInferenceContractTests'
```

Published-package builds should use dependency versions containing the shared-runtime cancellation/lifetime fixes and the artifact snapshot-lease APIs. See the coordinated release notes for their package versions and release order.
