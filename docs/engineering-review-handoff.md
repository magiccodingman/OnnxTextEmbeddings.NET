# Engineering review implementation and handoff

This branch implements the 30 November 2026 review of the embedding, artifact and runtime libraries. The original audit describes the reviewed baseline, not defects claimed to remain after these fixes.

## Linked pull requests

| Repository | Pull request | Intended release |
|---|---|---|
| ModelArtifacts.NET | [#3](https://github.com/magiccodingman/ModelArtifacts.NET/pull/3) | 0.1.1 |
| OnnxModelRuntime.NET | [#5](https://github.com/magiccodingman/OnnxModelRuntime.NET/pull/5) | 0.1.2 |
| OnnxTextEmbeddings.NET | [#15](https://github.com/magiccodingman/OnnxTextEmbeddings.NET/pull/15) | at least 0.2.0 |

All target `main`. No merge or NuGet publication was performed. Release the infrastructure packages first, then validate the embedding release against the published versions. The embedding release resolver has a one-time 0.2.0 floor because identity and portable-filter behavior change.

TextReranking.NET had no C# implementation in the reviewed baseline (three tracked scaffolding files). It has no implementation PR, consistent with the request to leave unfinished reranking work aside.

## Read the original evidence

- [Engineering review PDF](review/Engineering-Review.pdf)
- [Original review evidence ZIP](review/Original-Review-Evidence.zip), including exact baseline source snapshots and reproduction commands

The ZIP is the immutable original evidence. Fixed-code regressions live in the normal test projects; do not mistake an original probe observing a defect for a passing regression against the PR.

## Reproduce the combined stack before package release

Install a .NET 10 SDK, Python 3 and Git. From this repository:

```bash
python eng/prepare_review_dependencies.py
dotnet test tests/OnnxTextEmbeddings.Tests/OnnxTextEmbeddings.Tests.csproj -c Release -p:UseReviewStackPackages=true
dotnet run --project tests/OnnxTextEmbeddings.SqliteVecIntegration -c Release -p:UseReviewStackPackages=true
```

`eng/review-stack.json` pins full companion commit SHAs. The preparation script fetches those commits and builds local packages with commit-specific prerelease versions. That prevents an existing public/global-cache package from accidentally standing in for the reviewed code. It records package hashes and provenance under `.artifacts/review-dependencies/` and never publishes anything. Specify `--dotnet /absolute/path/to/dotnet` for a non-PATH SDK, or `--existing-root /parent/of/clean/checkouts` to reuse exact clean source checkouts.

On this PR branch, CI runs the same preparation before ordinary package-based restore, tests, database integration and AOT workflows. Main/release workflows use published package references. The generated override is explicitly enabled by `UseReviewStackPackages=true`; a stale local feed cannot silently affect a normal release build.

For local development against uncommitted adjacent checkouts:

```bash
dotnet test tests/OnnxTextEmbeddings.Tests -c Release -p:UseLocalStackDependencies=true
```

The default parent directory must contain this repository, ModelArtifacts.NET and OnnxModelRuntime.NET. Override it with `-p:StackDependencyRoot=/absolute/parent`. This source-reference path is for joint development; the package-feed path above verifies package boundaries.

## Findings and resulting behavior

| Audit ID | Change | Regression evidence |
|---|---|---|
| E-01 / E-04 | An operation retains one immutable generation across counting, chunking, inference and identity. Updates and shutdown coordinate publication, draining and resource ownership. | Native tiny-ONNX hot-swap, document, initialization/disposal and repeated-disposal tests |
| E-02 | Selected graph/tokenizer and processing contract enter v2 identity; legacy hash is inventory only. | Distinct valid graphs, canonical asset names and serialized identity tests |
| E-03 | Private tokenizer configuration disables inherited truncation/padding; complete source token counts drive coverage and limits. | Real native tokenizer fixtures with truncation, fixed padding, special tokens and Unicode |
| E-05 | Empty selected-field intersections and all-zero stages return no contributions before embedding or database retrieval. FTS zero weights cannot re-enter through RRF. | Real FP32/INT8 sqlite-vec and FTS5 tests, with another tenant as a negative control |
| E-06 | Explicit dialect compilation gives literal, ordinal text matching and stable null behavior; numeric CLR widths compare consistently. | Shared 37-case memory/database conformance fixture, used by SQLite/PostgreSQL/SQL Server integration projects |
| E-07 | Binary/JSON boundaries validate finite payloads, schemes, scales, ranges and inverse norms. Scoring rejects malformed numeric vectors; FP16 overflow is explicit. | Malformed integer/float, mixed-format, round-trip and finite-extreme tests |
| A-01 through A-07 | Correct refs/cache identity, safe activation/discard, integrity repair, process-held leases, canonical paths and origin-scoped credentials. | Companion artifact suite, including actual child-process crash recovery |
| R-01 / R-02 / C-01 / C-02 | Requests always complete despite classifier failure; permanent faults are separate; borrowed inputs and disposal have explicit completion boundaries. | Companion runtime scheduler, cancellation, disposal and recovery suite |

## Compatibility and migration

### Embedding identity

Read [lifecycle and identity migration](embedding-lifecycle-and-identity.md) before upgrading an existing index. Do not relabel stored v1 vectors as v2. Re-embed/reindex, or separately prove exact equivalence for a deliberately scoped migration. Reduced fingerprints are opaque hashes, so prefix inspection alone cannot classify them. `EmbeddingSpaceIdentityVersion` defaults to 1 for legacy records and is 2 for new generations and their derived vectors.

### Portable filters

Text equality, sets and literal contains/prefix/suffix operations are now **ordinal and case-sensitive**. The old in-memory `OrdinalIgnoreCase` behavior disagreed with database collation. SQL adapters specify their dialect and binary comparison explicitly; `%`, `_`, brackets and backslashes are ordinary characters in literal operations. SQL Server uses explicit UTF-16 lengths so supplementary-character defaults cannot change prefix/suffix behavior. String ordering is deliberately rejected in the portable subset; use a provider-specific predicate for collation-dependent ranges.

The two-argument SQL compiler still handles numeric/null predicates. Text predicates require the new explicit dialect overload. Applications needing case-insensitive or linguistic matching should use deliberately normalized logical fields on both sides, or an explicit provider-native predicate. Map logical fields to corresponding types and numeric precision; this API does not promise arbitrary database coercions of strings into numbers. Portable text parameters must not contain NUL.

### Vectors and cancellation

Imported/mutated vector records must pass `EmbeddingVectorMath.Validate` before persistence/use. Floating zero vectors have cosine zero; zero integer payloads cannot carry a valid inverse norm. Public byte arrays remain mutable and must not be changed concurrently with conversion/scoring. Encoding cannot silently persist NaN/infinity or invalid quantization metadata.

Runtime cancellation before execution prevents adapter invocation. Once execution borrows an input, public completion waits for execution to relinquish it. A successful response returned despite late cancellation remains caller-owned. Shared disposal completion covers draining and resource release.

### Artifact HTTP clients

The embedding DI registration disables automatic redirects, allowing ModelArtifacts to enforce origin-scoped credentials on every hop. Custom injected clients must satisfy the companion library's documented redirect/default-header contract. Candidate and generation leases are distinct; always retain a generation lease until its model/tokenizer resources have retired.

## Optimizations implemented and experiments retained

- Bounded immutable SRHT plan caching with exact-output/concurrency/eviction tests.
- Bounded document inference workers, monotonic token-offset lookup with a safe fallback, and direct output pooling without a full tensor copy.
- Streaming artifact hashes, optional bounded transfers and explicit transfer timeout/fallback policies in ModelArtifacts.
- [Optimization validation](optimization-validation.md) and the standalone `eng/measure-srht.cs` harness distinguish cold/warm/public-API work from model inference.
- [Retrieval evaluation](retrieval-evaluation.md) supplies a strict held-out JSONL scoring harness. Compare dimensions, precision, aggregation and document-diverse candidates on the same labeled queries; no real corpus-quality improvement is claimed here.

Network transfer remains inside the artifact cache lock. Shortening that lock needs a separately designed staging-ownership/publication protocol. Model-copy/thread/concurrency tuning, batching, tokenizer pooling, and alternative retrieval/aggregation policies remain measured experiments rather than assumed improvements.

## Validation and next-agent work

The companion checks below ran on the exact commits pinned in `eng/review-stack.json`:

| Scope | Observed result |
|---|---|
| ModelArtifacts managed | 77 tests passed locally; Release solution build had zero warnings/errors. [CI](https://github.com/magiccodingman/ModelArtifacts.NET/actions/runs/46581990396) passed on Linux, Windows and macOS. |
| ModelArtifacts Native AOT | [CI](https://github.com/magiccodingman/ModelArtifacts.NET/actions/runs/46581990450) passed on Linux x64, Windows x64, macOS arm64 and macOS x64, including the managed smoke and shared-library C consumer. |
| OnnxModelRuntime managed | 41 tests passed locally; Release solution build had zero warnings/errors. [CI](https://github.com/magiccodingman/OnnxModelRuntime.NET/actions/runs/46581998105) passed on Linux, Windows and macOS. |
| OnnxModelRuntime Native AOT | No workflow run exists on the PR head. The available connector cannot enable/dispatch the workflow; the local SDK cannot initialize its AOT task host. This remains a validation gap. |
| Embedding native regressions | 20 tokenizer, identity, lifecycle and inference cases passed using small actual ONNX/native-tokenizer fixtures. The final core Release build had zero warnings/errors. |
| Vector validation | 26 targeted malformed-vector, mixed-format and finite-extreme tests passed. |
| Retrieval evaluation harness | 21 Python tests passed, including hand-computed nDCG, missing queries, absent profiles and output hard-link protection. |
| SRHT production-cache probe | 320/320 vectors matched the frozen pre-cache implementation bit for bit. [Raw measurements and scope](optimization-validation.md) record warm numeric-transform timing and allocation, including cache lookup. |

At embedding checkpoint `96c3a616277fd0731ecba7d89da7a600452daafc`, the package-based [managed CI](https://github.com/magiccodingman/OnnxTextEmbeddings.NET/actions/runs/46583780265) passed **148 tests, zero failed/skipped on each of Linux, Windows and macOS**. [SQLite integration](https://github.com/magiccodingman/OnnxTextEmbeddings.NET/actions/runs/46583780226) passed on all three operating systems; [PostgreSQL](https://github.com/magiccodingman/OnnxTextEmbeddings.NET/actions/runs/46583780232) and [SQL Server](https://github.com/magiccodingman/OnnxTextEmbeddings.NET/actions/runs/46583780386) also passed, including the shared portable-filter fixture. SQL Server exercised native vector search, full-text search and hybrid RRF, with approximate search available.

That checkpoint exposed one subsequent Linux pack-smoke error: a stable package cannot depend on the temporary prerelease review packages (NU5104). The follow-up CI change supplies a unique prerelease package version only for this review pack. It also runs the Python scorer tests and records SRHT equivalence/timing; consult the PR checks for results on the latest commit.

Local full-suite compilation hit code 137 under host memory pressure; the complete managed results above came from GitHub CI. No embedding Native AOT or Jasper/default-model workflow started on the reviewed checkpoint, and the connector cannot enable/dispatch them. Those executions remain next-agent gates. The pinned-package script itself completed locally, and the CI checks use those exact companion commits rather than older public dependencies.

Before approving the combined release, inspect the exact pinned commit checks and repeat supported-platform/AOT/database tests. Use representative long documents plus short concurrent queries for peak memory and p95/p99 latency. Run held-out relevance comparisons before changing ranking or aggregation policy. Preserve schema/identity compatibility deliberately and report any remaining limitations separately from passing tests.

The local SQL Server restore additionally exposed vulnerable transitive `System.Security.Cryptography.Pkcs` 9.0.13. The adapter pins 9.0.21, the patched 9.x version documented by Microsoft for [CVE-2026-84008](https://github.com/advisories/GHSA-846f-f764-76mx) and [CVE-2026-70162](https://github.com/advisories/GHSA-2fmv-rv2c-59x7); no advisory suppression was added.
