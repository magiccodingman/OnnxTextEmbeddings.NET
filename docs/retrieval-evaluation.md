# Retrieval quality evaluation

`eng/evaluate_retrieval.py` compares saved rankings against heldout relevance judgments using only Python's standard library. It reports Recall@k, nDCG@k, MRR@k, query coverage, and per-query metrics. It does not run an embedding model, search a database, download a corpus, or contain patient data. The included tests use synthetic IDs and hand-computed expectations.

This is evaluation groundwork for comparing full dimensions, SRHT reduction, numeric precision, semantic aggregation, and chunk diversity. It establishes a scoring contract; it does not establish a retrieval-quality improvement for any profile.

## Input contract

Use UTF-8 JSONL: one JSON object per nonblank line. IDs and profile names are nonempty, case-sensitive strings with no surrounding whitespace. Use stable document IDs shared by the corpus, judgments, and every ranking export. Do not put query or document text in these files.

The judgments file has one row per query and exactly these fields:

```jsonl
{"query_id":"q1","relevance":{"A":3,"B":1,"X":0}}
{"query_id":"q2","relevance":{"C":2}}
```

`relevance` maps document IDs to integer grades from 0 through 4. Zero means nonrelevant; any positive grade counts as relevant for Recall and MRR. Choose and document the meaning of the positive grades before judging. Booleans, floating-point values, negative grades, and grades above 4 are rejected. An empty relevance map is allowed; its metrics are zero, and the report counts queries with no relevant documents explicitly.

The rankings file has one row per profile/query pair and exactly these fields:

```jsonl
{"profile":"full-fp32","query_id":"q1","document_ids":["A","B","X"]}
{"profile":"full-fp32","query_id":"q2","document_ids":["C"]}
{"profile":"srht-1024-fp32","query_id":"q1","document_ids":["X","B","A"]}
{"profile":"srht-1024-fp32","query_id":"q2","document_ids":["C"]}
```

These are synthetic examples, not model outputs. The array order is the final retrieval order, with the first item at rank 1. The scorer never reorders or silently deduplicates it. Unjudged document IDs occupy their original rank and receive grade zero. Duplicate document IDs within a ranking are rejected, including duplicates beyond the requested cutoff. The same document may appear for different queries or profiles.

Malformed JSON, duplicate JSON keys, duplicate judgment queries, repeated profile/query rows, unknown query IDs, invalid grades, missing fields, and unexpected fields fail the run with exit code 2. Repeated ranking rows also fail when they occur across separate input files. Blank lines are ignored. No partial report is emitted on input validation failure.

## Run the scorer

From the repository root, using Python 3.10 or later:

```sh
python3 eng/evaluate_retrieval.py \
  --judgments heldout-judgments.jsonl \
  --rankings heldout-rankings.jsonl \
  --profile full-fp32 \
  --profile srht-1024-fp32 \
  --k 1 5 10 \
  --output retrieval-report.json
```

Repeat `--rankings` to combine files. Repeat `--profile` to declare the complete comparison set: an entirely absent profile is retained with zero coverage and zero scores, and unexpected profiles fail. Without `--profile`, the scorer uses only profiles found in the files, so it cannot detect a run that produced no rows at all. An empty rankings file is accepted when expected profiles are declared. Without `--output`, the report goes to stdout. An output path that resolves to an input or names the same existing file, including a hard link, is rejected.

Cutoffs must be positive integers; defaults are 1, 5, and 10. Repeated cutoffs are collapsed and sorted. Export at least the maximum requested depth for each successful query. Short rankings remain valid and earn credit only for the results actually present.

Run the deterministic regression suite:

```sh
python3 -m unittest discover -s eng -p 'test_evaluate_retrieval.py' -v
```

## Metric and coverage definitions

Every profile is evaluated on **every query in the judgments file**, with the same denominator. Missing query rows score zero. A present row with an empty ranking also scores zero; coverage distinguishes it from a missing row.

For one query at cutoff k:

| Metric | Definition |
| --- | --- |
| Recall@k | Number of distinct judged relevant documents in the first k results divided by the number of relevant documents in the complete judgment row. |
| nDCG@k | DCG@k divided by ideal DCG@k. A grade g has gain `2**g - 1`; gain at rank r is divided by `log2(r + 1)`. The ideal order sorts all judged grades descending before taking k. |
| MRR@k | Reciprocal of the rank of the first positively judged result within the first k results, or zero if there is none. The profile metric is the mean of these reciprocal ranks. |

When a query has no positively judged documents, all three metrics are defined as zero and it remains in the mean. Inspect `queries_without_relevant_documents` when interpreting aggregate results. If the benchmark excludes such queries, define that exclusion in the heldout judgment set before comparing profiles; do not filter differently for each run.

Each profile's `mean_metrics` is an unweighted arithmetic mean over the full query set. `query_coverage` reports submitted queries, total judgment queries, their fraction, and the number of nonempty rankings. A present empty ranking counts as submitted. `per_query` includes the same query IDs for every profile, with presence, retrieved-document count, relevant-document count, and individual metric values.

Output keys and iteration order are deterministic; no timestamps or random sampling are added. Example: for q1 above, the ranking `X, B, A` has Recall@2 = 0.5 and MRR@2 = 0.5. Its DCG@2 is `1/log2(3)` and its ideal DCG@2 is `7 + 1/log2(3)`, giving nDCG@2 approximately 0.0826805873. At k=3 its nDCG is approximately 0.5413402936. These values are checked independently in the tests.

Unjudged documents are treated as nonrelevant for scoring, so the completeness of the judgment pool matters. Recall measures recovery of the judged relevant set, not unknown relevant documents elsewhere in a corpus. Use the same judgment pool for all profiles, and document how it was built.

## Capture comparable rankings

Freeze a public or synthetic corpus, stable document IDs, query set, and judgments. Obtain raw rankings using the application or backend being evaluated and export the ordered document IDs to this contract. There is no presumed library or database API in the scorer.

Record a separate run manifest with repository commit, model and tokenizer identities, corpus/query/judgment versions or hashes, embedding-space identity, preprocessing, chunking, vector dimensions and format, transform version, aggregation settings, search backend and index parameters, candidate limits, tie-breaking policy, and ranking-export depth. Profile names identify these recorded settings; they are not interpreted by the scorer.

Compare one factor at a time before testing combinations:

| Comparison | Capture and control |
| --- | --- |
| Full dimensions vs SRHT | Start from the same model outputs and chunk/query inputs. Apply the matching documented transform to documents and queries. Record source and target dimensions and the exact transform profile. |
| Numeric precision | Keep semantic representation, dimension, and search settings fixed. Record the actual persisted format and the scoring path used by the backend. |
| Semantic aggregation | Compare explicit document representations, including direct chunks where appropriate. Record pooling/aggregation options, source chunking, and how document scores are obtained. |
| Chunk diversity | Fix the retrieval candidate budget, document grouping, and diversity policy. Export the final ordered unique document IDs after that policy has run. Record the amount of chunk evidence considered per document. |

For document-level judgments, a search that returns several chunks from one document must produce a unique document ranking before export. Define that collapse and tie-breaking policy ahead of time, apply it consistently, and keep the raw chunk results separately if needed to audit diversity decisions. Simply dropping duplicate IDs after the experiment can change the evaluated policy. Chunk-level evaluation needs a separate judgment set whose IDs identify chunks; do not mix document and chunk IDs in one comparison.

Use the same query set, corpus, filters, search depth, and deterministic tie-breaking rule. Distinguish representation comparisons under exact scoring from comparisons that also change approximate-index behavior. Capture latency, memory, build cost, and storage measurements separately using a consistent environment; this scorer measures ranking quality only.

## Keep tuning and heldout evaluation separate

Choose profiles, cutoffs, candidate budgets, aggregation, and diversity settings using a tuning split. Freeze those choices before producing the heldout rankings. Keep related queries and duplicate document families from leaking across splits when they would reveal the heldout answers.

Predeclare the expected profiles with `--profile`, run them on the complete heldout query set, and keep missing-query penalties visible. Compare aggregate metrics together with coverage and the paired per-query results. The JSON supports a later paired uncertainty analysis; this tool does not calculate confidence intervals, significance, or an acceptance threshold.

A follow-up agent should supply the versioned corpus and judgments, the profile manifest, original ranking exports, the scorer command, and resulting JSON before claiming a quality gain or accepting a quality/performance tradeoff. The synthetic regression suite verifies metric arithmetic and input handling only.
