"""Deterministic metric and input-boundary regressions; no model or corpus needed."""

import errno
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import evaluate_retrieval as scorer


class MetricTests(unittest.TestCase):
    def test_hand_computed_graded_ranking(self):
        # A has gain 7; B has gain 1. Ranking X, B, A has gains 0, 1, 7.
        # IDCG@2 and @3 = 7 + 1/log2(3) = 7.630929753571458.
        # DCG@2 = 0.6309297535714575; DCG@3 = 4.130929753571458.
        relevance = {"A": 3, "B": 1, "X": 0}
        ranking = ["X", "B", "A"]
        self.assertEqual(scorer.score_query(ranking, relevance, 1),
                         {"recall@1": 0.0, "ndcg@1": 0.0, "mrr@1": 0.0})
        at_two = scorer.score_query(ranking, relevance, 2)
        self.assertEqual(at_two["recall@2"], 0.5)
        self.assertAlmostEqual(at_two["ndcg@2"], 0.0826805872870429)
        self.assertEqual(at_two["mrr@2"], 0.5)
        at_three = scorer.score_query(ranking, relevance, 3)
        self.assertEqual(at_three["recall@3"], 1.0)
        self.assertAlmostEqual(at_three["ndcg@3"], 0.5413402936435214)
        self.assertEqual(at_three["mrr@3"], 0.5)

    def test_perfect_ranking_and_cutoff_longer_than_ranking(self):
        for k in (3, 10):
            self.assertEqual(scorer.score_query(["A", "B", "C"], {"A": 3, "B": 2, "C": 1}, k),
                             {f"recall@{k}": 1.0, f"ndcg@{k}": 1.0, f"mrr@{k}": 1.0})

    def test_unjudged_documents_occupy_a_rank(self):
        metrics = scorer.score_query(["unjudged", "A"], {"A": 1}, 2)
        self.assertEqual(metrics["recall@2"], 1.0)
        self.assertEqual(metrics["mrr@2"], 0.5)
        self.assertAlmostEqual(metrics["ndcg@2"], 0.6309297535714575)

    def test_no_relevant_documents_scores_zero(self):
        for relevance in ({}, {"A": 0}):
            self.assertEqual(scorer.score_query(["A"], relevance, 5),
                             {"recall@5": 0.0, "ndcg@5": 0.0, "mrr@5": 0.0})

    def test_profiles_share_all_queries_and_missing_queries_score_zero(self):
        judgments = {"q1": {"A": 3, "B": 1, "X": 0}, "q2": {"C": 2}, "q3": {"Z": 0}}
        rankings = {"full": {"q1": ["X", "B", "A"], "q2": ["C"], "q3": []},
                    "partial": {"q2": ["C"]}, "absent": {}}
        report = scorer.evaluate(judgments, rankings, [3, 1, 3])
        self.assertEqual(report["cutoffs"], [1, 3])
        self.assertEqual(report["query_count"], 3)
        self.assertEqual(report["queries_without_relevant_documents"], 1)
        full = report["profiles"]["full"]
        self.assertEqual(full["query_coverage"],
                         {"submitted_queries": 3, "total_queries": 3, "fraction": 1.0, "nonempty_queries": 2})
        self.assertAlmostEqual(full["mean_metrics"]["recall@1"], 1 / 3)
        self.assertAlmostEqual(full["mean_metrics"]["recall@3"], 2 / 3)
        self.assertAlmostEqual(full["mean_metrics"]["ndcg@3"], 0.5137800978811738)
        self.assertEqual(full["mean_metrics"]["mrr@3"], 0.5)
        partial = report["profiles"]["partial"]
        self.assertEqual(set(partial["per_query"]), set(judgments))
        self.assertFalse(partial["per_query"]["q1"]["ranking_present"])
        self.assertEqual(partial["query_coverage"]["fraction"], 1 / 3)
        self.assertAlmostEqual(partial["mean_metrics"]["recall@3"], 1 / 3)
        self.assertTrue(all(value == 0.0 for value in report["profiles"]["absent"]["mean_metrics"].values()))

    def test_report_does_not_depend_on_input_row_order(self):
        judgments = {"q2": {"C": 2}, "q1": {"B": 1, "A": 3}}
        rankings = {"z": {"q2": ["C"], "q1": ["B", "A"]}, "a": {"q1": []}}
        reversed_judgments = {q: dict(reversed(list(grades.items())))
                              for q, grades in reversed(list(judgments.items()))}
        reversed_rankings = {p: dict(reversed(list(queries.items())))
                             for p, queries in reversed(list(rankings.items()))}
        self.assertEqual(json.dumps(scorer.evaluate(judgments, rankings, [3, 1])),
                         json.dumps(scorer.evaluate(reversed_judgments, reversed_rankings, [1, 3])))

    def test_invalid_cutoffs_fail(self):
        for cutoffs in ([], [0], [-1], [1.5], [True]):
            with self.subTest(cutoffs=cutoffs), self.assertRaises(scorer.InputError):
                scorer.evaluate({"q": {"A": 1}}, {"p": {"q": ["A"]}}, cutoffs)


class InputTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def write_rows(self, name, rows):
        path = self.root / name
        path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        return path

    def test_valid_contract_and_explicit_absent_profile(self):
        judgments_path = self.write_rows("judgments.jsonl", [{"query_id": "q", "relevance": {"A": 4}}])
        rankings_path = self.write_rows("rankings.jsonl", [{"profile": "full", "query_id": "q", "document_ids": ["A"]}])
        judgments = scorer.load_judgments(judgments_path)
        rankings = scorer.load_rankings([rankings_path], set(judgments), ["full", "missing"])
        self.assertEqual(rankings, {"full": {"q": ["A"]}, "missing": {}})

    def test_invalid_grades_fail(self):
        for grade in (-1, 5, True, False, 1.0, 0.5, "1", None, [], {}):
            path = self.write_rows("judgments.jsonl", [{"query_id": "q", "relevance": {"A": grade}}])
            with self.subTest(grade=grade), self.assertRaisesRegex(scorer.InputError, "integer from 0 to 4"):
                scorer.load_judgments(path)

    def test_duplicate_judgment_query_fails(self):
        row = {"query_id": "q", "relevance": {"A": 1}}
        path = self.write_rows("judgments.jsonl", [row, row])
        with self.assertRaisesRegex(scorer.InputError, "duplicate judgment query"):
            scorer.load_judgments(path)

    def test_duplicate_json_keys_and_nonfinite_constants_fail(self):
        invalid = ['{"query_id":"q","relevance":{"A":1,"A":2}}',
                   '{"query_id":"q","query_id":"other","relevance":{}}',
                   '{"query_id":"q","relevance":{"A":NaN}}',
                   '{"query_id":"q","relevance":{"A":Infinity}}']
        path = self.root / "judgments.jsonl"
        for text in invalid:
            path.write_text(text, encoding="utf-8")
            with self.subTest(text=text), self.assertRaises(scorer.InputError):
                scorer.load_judgments(path)

    def test_malformed_judgment_rows_fail(self):
        for row in ([], None, {}, {"query_id": "q", "relevance": []},
                    {"query_id": " ", "relevance": {}}, {"query_id": "q", "relevance": {"": 1}},
                    {"query_id": "q", "relevance": {}, "extra": 1}):
            path = self.write_rows("judgments.jsonl", [row])
            with self.subTest(row=row), self.assertRaises(scorer.InputError):
                scorer.load_judgments(path)

    def test_duplicate_ranking_documents_fail_even_beyond_cutoff(self):
        path = self.write_rows("rankings.jsonl", [
            {"profile": "p", "query_id": "q", "document_ids": ["A", "B", "B"]}])
        with self.assertRaisesRegex(scorer.InputError, "duplicate ranking document ID"):
            scorer.load_rankings([path], {"q"})

    def test_unknown_query_and_unexpected_profile_fail(self):
        path = self.write_rows("rankings.jsonl", [{"profile": "p", "query_id": "q", "document_ids": []}])
        with self.assertRaisesRegex(scorer.InputError, "unknown query_id"):
            scorer.load_rankings([path], {"other"})
        with self.assertRaisesRegex(scorer.InputError, "unexpected profile"):
            scorer.load_rankings([path], {"q"}, ["expected"])

    def test_duplicate_profile_query_across_files_fails(self):
        row = {"profile": "p", "query_id": "q", "document_ids": []}
        paths = [self.write_rows(name, [row]) for name in ("first.jsonl", "second.jsonl")]
        with self.assertRaisesRegex(scorer.InputError, "duplicate ranking"):
            scorer.load_rankings(paths, {"q"})

    def test_malformed_ranking_rows_fail(self):
        valid = {"profile": "p", "query_id": "q", "document_ids": []}
        invalid = [{**valid, "document_ids": "A"}, {**valid, "document_ids": [1]},
                   {**valid, "document_ids": [""]}, {**valid, "document_ids": [" A"]},
                   {**valid, "profile": ""}, {**valid, "extra": 1}, {"profile": "p", "query_id": "q"}]
        for row in invalid:
            path = self.write_rows("rankings.jsonl", [row])
            with self.subTest(row=row), self.assertRaises(scorer.InputError):
                scorer.load_rankings([path], {"q"})

    def test_empty_files_require_queries_and_explicit_profiles(self):
        path = self.write_rows("empty.jsonl", [])
        with self.assertRaisesRegex(scorer.InputError, "no judgment queries"):
            scorer.load_judgments(path)
        with self.assertRaisesRegex(scorer.InputError, "no ranking profiles"):
            scorer.load_rankings([path], {"q"})
        self.assertEqual(scorer.load_rankings([path], {"q"}, ["absent"]), {"absent": {}})
        for profiles in ([], ["p", "p"], [" "]):
            with self.subTest(profiles=profiles), self.assertRaises(scorer.InputError):
                scorer.load_rankings([path], {"q"}, profiles)

    def run_cli(self, *args):
        return subprocess.run([sys.executable, str(Path(__file__).with_name("evaluate_retrieval.py")), *args],
                              cwd=self.root, capture_output=True, text=True, check=False)

    def test_cli_writes_deterministic_report(self):
        judgments = self.write_rows("judgments.jsonl", [{"query_id": "q", "relevance": {"A": 1}}])
        rankings = self.write_rows("rankings.jsonl", [{"profile": "p", "query_id": "q", "document_ids": ["A"]}])
        arguments = ["--judgments", str(judgments), "--rankings", str(rankings), "--k", "1", "10",
                     "--profile", "p", "--profile", "absent"]
        first = self.run_cli(*arguments)
        self.assertEqual(first.returncode, 0, first.stderr)
        output = self.root / "report.json"
        second = self.run_cli(*arguments, "--output", str(output))
        self.assertEqual(second.returncode, 0, second.stderr)
        self.assertEqual(first.stdout, output.read_text(encoding="utf-8"))
        report = json.loads(first.stdout)
        self.assertEqual(report["profiles"]["p"]["mean_metrics"]["recall@1"], 1.0)
        self.assertEqual(report["profiles"]["absent"]["query_coverage"]["fraction"], 0.0)

    def test_cli_malformed_input_fails_without_report_and_identifies_line(self):
        judgments = self.root / "judgments.jsonl"
        judgments.write_text('\n{"query_id":', encoding="utf-8")
        rankings = self.write_rows("rankings.jsonl", [])
        result = self.run_cli("--judgments", str(judgments), "--rankings", str(rankings))
        self.assertEqual(result.returncode, 2)
        self.assertEqual(result.stdout, "")
        self.assertIn(f"{judgments}:2:", result.stderr)

    def test_cli_does_not_overwrite_input(self):
        judgments = self.write_rows("judgments.jsonl", [{"query_id": "q", "relevance": {"A": 1}}])
        rankings = self.write_rows("rankings.jsonl", [{"profile": "p", "query_id": "q", "document_ids": []}])
        before = judgments.read_bytes()
        result = self.run_cli("--judgments", str(judgments), "--rankings", str(rankings), "--output", str(judgments))
        self.assertEqual(result.returncode, 2)
        self.assertEqual(judgments.read_bytes(), before)

    def test_cli_does_not_overwrite_input_through_hard_link(self):
        judgments = self.write_rows("judgments.jsonl", [{"query_id": "q", "relevance": {"A": 1}}])
        rankings = self.write_rows("rankings.jsonl", [{"profile": "p", "query_id": "q", "document_ids": []}])
        originals = {path: path.read_bytes() for path in (judgments, rankings)}
        for input_path in originals:
            with self.subTest(input_path=input_path.name):
                output = self.root / ("alias-" + input_path.name)
                try:
                    output.hardlink_to(input_path)
                except NotImplementedError:
                    self.skipTest("hard links are not supported")
                except OSError as error:
                    if error.errno in {errno.ENOSYS, errno.ENOTSUP, errno.EOPNOTSUPP}:
                        self.skipTest(f"filesystem does not support hard links: {error}")
                    raise
                self.assertNotEqual(output.resolve(), input_path.resolve())
                self.assertTrue(output.samefile(input_path))
                result = self.run_cli("--judgments", str(judgments), "--rankings", str(rankings),
                                      "--output", str(output))
                self.assertEqual(result.returncode, 2)
                self.assertIn("output must not overwrite an input file", result.stderr)
                self.assertEqual(result.stdout, "")
                for path, before in originals.items():
                    self.assertEqual(path.read_bytes(), before)
                self.assertEqual(output.read_bytes(), originals[input_path])


if __name__ == "__main__":
    unittest.main()
