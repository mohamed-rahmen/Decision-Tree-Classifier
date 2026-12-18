"""Educational binary decision-tree classifier for categorical features.

The academic API names (Record.illness and Diagnoser) are retained for
compatibility with this project's original source. Labels are arbitrary
strings, and the module is not intended for medical decision-making.
"""

from collections import Counter
from dataclasses import dataclass
from itertools import combinations
from typing import Iterable, List, Optional, Sequence, Tuple


@dataclass
class Node:
    data: Optional[str]
    positive_child: Optional["Node"] = None
    negative_child: Optional["Node"] = None

    def is_leaf(self) -> bool:
        return self.positive_child is None and self.negative_child is None


class Record:
    """A labeled example with a collection of present binary features."""

    def __init__(self, illness: str, symptoms: Iterable[str]):
        if not isinstance(illness, str):
            raise TypeError("label must be a string")
        self.illness = illness
        self.symptoms = list(symptoms)
        if not all(isinstance(feature, str) for feature in self.symptoms):
            raise TypeError("features must be strings")


def parse_data(filepath: str) -> List[Record]:
    """Read whitespace-separated lines: label feature1 feature2 ..."""
    records = []
    with open(filepath, encoding="utf-8") as data_file:
        for line in data_file:
            words = line.split()
            if words:
                records.append(Record(words[0], words[1:]))
    return records


def _validated_records(records: Iterable[Record]) -> List[Record]:
    rows = list(records)
    if not rows:
        raise ValueError("at least one labeled record is required")
    if not all(isinstance(row, Record) for row in rows):
        raise TypeError("records must contain Record objects")
    return rows


def _validated_features(features: Iterable[str]) -> Tuple[str, ...]:
    result = tuple(features)
    if not all(isinstance(feature, str) for feature in result):
        raise TypeError("features must be strings")
    if len(set(result)) != len(result):
        raise ValueError("candidate features must be unique")
    return result


class Diagnoser:
    """Traverse a binary tree. An unsupported leaf returns None."""

    def __init__(self, root: Node):
        if not isinstance(root, Node):
            raise TypeError("root must be a Node")
        self.root = root

    def predict(self, features: Iterable[str]) -> Optional[str]:
        present = set(features)
        node = self.root
        while node is not None and not node.is_leaf():
            node = (node.positive_child if node.data in present
                    else node.negative_child)
        return None if node is None else node.data

    def diagnose(self, symptoms: Iterable[str]) -> Optional[str]:
        """Backward-compatible name for predict."""
        return self.predict(symptoms)

    def calculate_success_rate(self, records: Iterable[Record]) -> float:
        rows = _validated_records(records)
        correct = sum(row.illness == self.predict(row.symptoms) for row in rows)
        return correct / len(rows)

    def all_illnesses(self) -> List[str]:
        """Unique non-None leaf labels, most frequent first (stable ties)."""
        counts = Counter()

        def visit(node: Optional[Node]) -> None:
            if node is None:
                return
            if node.is_leaf():
                if node.data is not None:
                    counts[node.data] += 1
                return
            visit(node.positive_child)
            visit(node.negative_child)

        visit(self.root)
        return [label for label, _ in counts.most_common()]

    def paths_to_illness(self, illness: Optional[str]) -> List[List[bool]]:
        """Return paths to matching leaves; True=present, False=absent."""
        paths: List[List[bool]] = []
        path: List[bool] = []

        def visit(node: Optional[Node]) -> None:
            if node is None:
                return
            if node.is_leaf():
                if node.data == illness:
                    paths.append(path.copy())
                return
            path.append(True)
            visit(node.positive_child)
            path[-1] = False
            visit(node.negative_child)
            path.pop()

        visit(self.root)
        return paths

    def node_count(self) -> int:
        def count(node: Optional[Node]) -> int:
            if node is None:
                return 0
            return 1 + count(node.positive_child) + count(node.negative_child)

        return count(self.root)

    def minimize(self, remove_empty: bool = False) -> "Diagnoser":
        """Return a new pruned tree without modifying the original.

        Default pruning merges identical branches and preserves predictions,
        including None. Optional remove_empty removes unsupported branches,
        which CAN change predictions on inputs without training examples.
        """
        def prune(node: Optional[Node]) -> Node:
            if node is None:
                return Node(None)
            if node.is_leaf():
                return Node(node.data)
            positive = prune(node.positive_child)
            negative = prune(node.negative_child)
            if positive == negative:
                return positive
            if remove_empty:
                if positive.is_leaf() and positive.data is None:
                    return negative
                if negative.is_leaf() and negative.data is None:
                    return positive
            return Node(node.data, positive, negative)

        return Diagnoser(prune(self.root))


def _build_tree(rows: Sequence[Record], features: Tuple[str, ...]) -> Diagnoser:
    # Precompute membership sets once, rather than rescan lists at each leaf.
    indexed_rows = [(row.illness, frozenset(row.symptoms)) for row in rows]

    def build(subset, level: int) -> Node:
        if level == len(features):
            # Counter preserves encounter order for ties.
            counts = Counter(label for label, _ in subset)
            label = counts.most_common(1)[0][0] if counts else None
            return Node(label)
        feature = features[level]
        positive, negative = [], []
        for label, present in subset:
            (positive if feature in present else negative).append((label, present))
        return Node(feature, build(positive, level + 1),
                    build(negative, level + 1))

    return Diagnoser(build(indexed_rows, 0))


def build_tree(records: Iterable[Record], symptoms: Iterable[str]) -> Diagnoser:
    """Build a complete binary tree using the caller-supplied feature order."""
    return _build_tree(_validated_records(records), _validated_features(symptoms))


def optimal_tree(records: Iterable[Record], symptoms: Iterable[str],
                 depth: int) -> Diagnoser:
    """Search all feature subsets of the specified depth by sample accuracy.

    The first best subset wins ties; this is exhaustive subset selection,
    not information-gain training (CART/ID3) or an accuracy guarantee.
    """
    rows = _validated_records(records)
    features = _validated_features(symptoms)
    if type(depth) is not int or not 0 <= depth <= len(features):
        raise ValueError("depth must be an integer in [0, feature count]")
    best = None
    best_score = -1.0
    for subset in combinations(features, depth):
        candidate = _build_tree(rows, subset)
        score = candidate.calculate_success_rate(rows)
        if score > best_score:
            best, best_score = candidate, score
    return best
