#!/usr/bin/env python3
"""Score comparable retrieval rankings using heldout judgments (stdlib only)."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
from typing import Iterable


class InputError(ValueError):
    """An input does not satisfy the evaluation contract."""


def _unique_object(pairs: list[tuple[str, object]]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise InputError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def _reject_constant(value: str) -> None:
    raise InputError(f"invalid JSON constant {value!r}")


def _rows(path: Path) -> Iterable[tuple[str, dict]]:
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            location = f"{path}:{number}"
            try:
                row = json.loads(line, object_pairs_hook=_unique_object,
                                 parse_constant=_reject_constant)
            except ValueError as error:
                raise InputError(f"{location}: {error}") from error
            if not isinstance(row, dict):
                raise InputError(f"{location}: expected a JSON object")
            yield location, row


def _fields(row: dict, required: set[str], location: str) -> None:
    if set(row) != required:
        raise InputError(f"{location}: expected exactly these fields: "
                         + ", ".join(sorted(required)))


def _name(value: object, location: str) -> str:
    if not isinstance(value, str) or not value or value != value.strip():
        raise InputError(f"{location}: expected a nonempty string with no surrounding whitespace")
    return value


def load_judgments(path: Path) -> dict[str, dict[str, int]]:
    """Read one relevance map per query; duplicate keys/queries are errors."""
    judgments = {}
    for location, row in _rows(path):
        _fields(row, {"query_id", "relevance"}, location)
        query_id = _name(row["query_id"], f"{location}: query_id")
        if query_id in judgments:
            raise InputError(f"{location}: duplicate judgment query {query_id!r}")
        relevance = row["relevance"]
        if not isinstance(relevance, dict):
            raise InputError(f"{location}: relevance must be a document ID to grade object")
        for document_id, grade in relevance.items():
            _name(document_id, f"{location}: document ID")
            if type(grade) is not int or not 0 <= grade <= 4:
                raise InputError(f"{location}: grade for {document_id!r} must be an integer from 0 to 4")
        judgments[query_id] = relevance
    if not judgments:
        raise InputError(f"{path}: no judgment queries")
    return judgments


def load_rankings(paths: Iterable[Path], query_ids: set[str],
                  profiles: list[str] | None = None) -> dict[str, dict[str, list[str]]]:
    """Load all profiles; an explicit profile list also includes absent runs."""
    rankings: dict[str, dict[str, list[str]]] = {}
    if profiles is not None:
        if not profiles:
            raise InputError("the explicit profile list cannot be empty")
        for profile in profiles:
            _name(profile, "profile")
            if profile in rankings:
                raise InputError(f"duplicate expected profile {profile!r}")
            rankings[profile] = {}
    for path in paths:
        for location, row in _rows(path):
            _fields(row, {"profile", "query_id", "document_ids"}, location)
            profile = _name(row["profile"], f"{location}: profile")
            query_id = _name(row["query_id"], f"{location}: query_id")
            if query_id not in query_ids:
                raise InputError(f"{location}: unknown query_id {query_id!r}")
            if profiles is not None and profile not in rankings:
                raise InputError(f"{location}: unexpected profile {profile!r}")
            queries = rankings.setdefault(profile, {})
            if query_id in queries:
                raise InputError(f"{location}: duplicate ranking for {profile!r}/{query_id!r}")
            documents = row["document_ids"]
            if not isinstance(documents, list):
                raise InputError(f"{location}: document_ids must be an ordered array")
            seen = set()
            for document in documents:
                _name(document, f"{location}: document ID")
                if document in seen:
                    raise InputError(f"{location}: duplicate ranking document ID {document!r}")
                seen.add(document)
            queries[query_id] = documents
    if not rankings:
        raise InputError("no ranking profiles; use --profile to include an entirely absent run")
    return rankings


def score_query(documents: list[str], relevance: dict[str, int], k: int) -> dict[str, float]:
    """Positive grades are relevant; unjudged documents have grade zero."""
    grades = [relevance.get(document, 0) for document in documents[:k]]
    relevant_count = sum(grade > 0 for grade in relevance.values())
    recalled = sum(grade > 0 for grade in grades)
    reciprocal_rank = next((1.0 / rank for rank, grade in enumerate(grades, 1)
                            if grade > 0), 0.0)
    dcg = sum((2 ** grade - 1) / math.log2(rank + 1)
              for rank, grade in enumerate(grades, 1))
    ideal_grades = sorted(relevance.values(), reverse=True)[:k]
    ideal_dcg = sum((2 ** grade - 1) / math.log2(rank + 1)
                    for rank, grade in enumerate(ideal_grades, 1))
    return {f"recall@{k}": recalled / relevant_count if relevant_count else 0.0,
            f"ndcg@{k}": dcg / ideal_dcg if ideal_dcg else 0.0,
            f"mrr@{k}": reciprocal_rank}


def evaluate(judgments: dict[str, dict[str, int]],
             rankings: dict[str, dict[str, list[str]]], cutoffs: list[int]) -> dict:
    """Macro-average over every judgment query, including missing rankings."""
    if not judgments or not rankings:
        raise InputError("evaluation requires judgment queries and at least one profile")
    if not cutoffs or any(type(k) is not int or k <= 0 for k in cutoffs):
        raise InputError("cutoffs must be positive integers")
    cutoffs = sorted(set(cutoffs))
    query_ids = sorted(judgments)
    report = {"schema_version": 1, "query_count": len(query_ids), "cutoffs": cutoffs,
              "queries_without_relevant_documents": sum(
                  not any(grade > 0 for grade in relevance.values())
                  for relevance in judgments.values()), "profiles": {}}
    for profile in sorted(rankings):
        queries = rankings[profile]
        if set(queries) - set(judgments):
            raise InputError(f"profile {profile!r} contains unknown query IDs")
        per_query = {}
        for query_id in query_ids:
            relevance = judgments[query_id]
            documents = queries.get(query_id, [])
            metrics = {}
            for k in cutoffs:
                metrics.update(score_query(documents, relevance, k))
            per_query[query_id] = {"ranking_present": query_id in queries,
                                   "retrieved_documents": len(documents),
                                   "relevant_documents": sum(g > 0 for g in relevance.values()),
                                   "metrics": metrics}
        metric_names = per_query[query_ids[0]]["metrics"]
        report["profiles"][profile] = {
            "query_coverage": {"submitted_queries": len(queries), "total_queries": len(query_ids),
                               "fraction": len(queries) / len(query_ids),
                               "nonempty_queries": sum(bool(documents) for documents in queries.values())},
            "mean_metrics": {metric: math.fsum(per_query[q]["metrics"][metric] for q in query_ids)
                             / len(query_ids) for metric in metric_names},
            "per_query": per_query}
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--judgments", type=Path, required=True, help="heldout judgments JSONL")
    parser.add_argument("--rankings", type=Path, action="append", required=True,
                        help="rankings JSONL; repeat to combine files")
    parser.add_argument("--profile", action="append", help="expected profile; repeat for every run")
    parser.add_argument("--k", type=int, nargs="+", default=[1, 5, 10], help="positive metric cutoffs")
    parser.add_argument("--output", type=Path, help="write JSON to this file instead of stdout")
    args = parser.parse_args(argv)
    try:
        judgments = load_judgments(args.judgments)
        rankings = load_rankings(args.rankings, set(judgments), args.profile)
        report = evaluate(judgments, rankings, args.k)
        serialized = json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
        if args.output:
            input_paths = [args.judgments, *args.rankings]
            if any(args.output.resolve() == path.resolve()
                   or (args.output.exists() and args.output.samefile(path)) for path in input_paths):
                raise InputError("output must not overwrite an input file")
            args.output.write_text(serialized, encoding="utf-8")
        else:
            sys.stdout.write(serialized)
    except (InputError, OSError, UnicodeError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
