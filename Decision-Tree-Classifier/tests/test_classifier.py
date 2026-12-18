import itertools
import random
import tempfile
import unittest
from pathlib import Path

from ex11 import Diagnoser, Node, Record, build_tree, optimal_tree, parse_data


class ClassifierTests(unittest.TestCase):
    def setUp(self):
        self.rows = [
            Record("A", []),
            Record("A", ["y"]),
            Record("B", ["x"]),
            Record("B", ["x", "y"]),
        ]

    def test_manual_tree(self):
        model = Diagnoser(Node("x", Node("yes"), Node("no")))
        self.assertEqual(model.predict(["x"]), "yes")
        self.assertEqual(model.diagnose([]), "no")

    def test_build_tree_order(self):
        model = build_tree(self.rows, ["y", "x"])
        self.assertEqual(model.root.data, "y")
        self.assertEqual(model.calculate_success_rate(self.rows), 1)

    def test_unseen_combination(self):
        model = build_tree([Record("A", ["x"])], ["x"])
        self.assertIsNone(model.predict([]))

    def test_majority_label(self):
        model = build_tree([Record("A", []), Record("B", []), Record("B", [])], [])
        self.assertEqual(model.predict([]), "B")

    def test_tie_first_seen(self):
        model = build_tree([Record("B", []), Record("A", [])], [])
        self.assertEqual(model.predict([]), "B")

    def test_ignore_features_not_selected(self):
        model = build_tree(self.rows, ["x"])
        self.assertEqual(model.predict(["x", "unknown"]), "B")

    def test_accuracy(self):
        model = build_tree(self.rows, ["x"])
        self.assertEqual(model.calculate_success_rate([Record("A", ["x"]), Record("B", ["x"])]), .5)

    def test_paths(self):
        model = build_tree(self.rows, ["x", "y"])
        self.assertEqual(model.paths_to_illness("B"), [[True, True], [True, False]])

    def test_paths_to_none(self):
        model = Diagnoser(Node("x", Node("A"), Node(None)))
        self.assertEqual(model.paths_to_illness(None), [[False]])

    def test_paths_no_shared_mutable_state(self):
        model = build_tree(self.rows, ["x", "y"])
        expected = [[False, True], [False, False]]
        self.assertEqual(model.paths_to_illness("A"), expected)
        self.assertEqual(model.paths_to_illness("A"), expected)

    def test_leaf_path(self):
        self.assertEqual(Diagnoser(Node("A")).paths_to_illness("A"), [[]])

    def test_rank_labels(self):
        model = Diagnoser(Node("x", Node("A"), Node("y", Node("B"), Node("B"))))
        self.assertEqual(model.all_illnesses(), ["B", "A"])

    def test_label_list_ignores_none(self):
        self.assertEqual(Diagnoser(Node("x", Node("A"), Node(None))).all_illnesses(), ["A"])

    def test_optimal_feature(self):
        model = optimal_tree(self.rows, ["y", "x"], 1)
        self.assertEqual(model.root.data, "x")
        self.assertEqual(model.calculate_success_rate(self.rows), 1)

    def test_depth_zero(self):
        self.assertTrue(optimal_tree(self.rows, ["x", "y"], 0).root.is_leaf())

    def test_optimal_tie_is_deterministic(self):
        model = optimal_tree([Record("A", [])], ["y", "x"], 1)
        self.assertEqual(model.root.data, "y")

    def test_original_tree_unchanged(self):
        full = build_tree(self.rows, ["x", "y"])
        minimized = full.minimize()
        self.assertEqual(full.node_count(), 7)
        self.assertEqual(minimized.node_count(), 3)

    def test_pruning_predictions(self):
        full = build_tree(self.rows, ["x", "y"])
        pruned = full.minimize()
        for row in self.rows:
            self.assertEqual(full.predict(row.symptoms), pruned.predict(row.symptoms))

    def test_pruning_preserves_unknown(self):
        full = build_tree([Record("A", ["x"])], ["x", "y"])
        self.assertIsNone(full.minimize().predict([]))

    def test_remove_empty_is_opt_in(self):
        full = build_tree([Record("A", ["x"])], ["x"])
        self.assertIsNone(full.minimize().predict([]))
        self.assertEqual(full.minimize(remove_empty=True).predict([]), "A")

    def test_repeated_tree_build(self):
        first = build_tree(self.rows, ["x", "y"])
        second = build_tree(self.rows, ["x", "y"])
        self.assertEqual(first.root, second.root)

    def test_empty_training_data(self):
        with self.assertRaises(ValueError):
            build_tree([], ["x"])

    def test_empty_evaluation_data(self):
        with self.assertRaises(ValueError):
            build_tree(self.rows, ["x"]).calculate_success_rate([])

    def test_invalid_depth(self):
        for depth in (-1, 3, 1.5, True):
            with self.subTest(depth=depth), self.assertRaises(ValueError):
                optimal_tree(self.rows, ["x", "y"], depth)

    def test_invalid_records(self):
        with self.assertRaises(TypeError):
            build_tree([("A", [])], ["x"])

    def test_invalid_feature(self):
        with self.assertRaises(TypeError):
            build_tree(self.rows, [5])

    def test_duplicate_features(self):
        with self.assertRaises(ValueError):
            build_tree(self.rows, ["x", "x"])

    def test_parse_skips_blank_lines(self):
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory) / "records.txt"
            p.write_text("A x y\n\nB\n", encoding="utf-8")
            rows = parse_data(str(p))
            self.assertEqual([(r.illness, r.symptoms) for r in rows], [("A", ["x", "y"]), ("B", [])])

    def test_randomized_pruning_equivalence(self):
        rng = random.Random(42)
        features = ["a", "b", "c", "d"]
        all_inputs = [list(combination) for depth in range(5)
                      for combination in itertools.combinations(features, depth)]
        for _ in range(50):
            rows = [Record(rng.choice(["A", "B", "C"]), rng.choice(all_inputs))
                    for _ in range(12)]
            full = build_tree(rows, features)
            pruned = full.minimize()
            self.assertLessEqual(pruned.node_count(), full.node_count())
            for sample in all_inputs:
                self.assertEqual(full.predict(sample), pruned.predict(sample))


if __name__ == "__main__":
    unittest.main()
