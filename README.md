# Decision Tree Classifier

An educational Python implementation of binary decision trees for categorical
features, originally written as a university programming exercise. It builds
trees from labeled examples, compares candidate feature subsets, traverses
decision paths, and prunes redundant branches.

The original exercise used illness labels and symptom strings. This standalone
portfolio revision uses synthetic, non-medical classification examples. It is
not a medical diagnostic system.

## Features

- Recursive construction of binary decision trees.
- Prediction by testing the presence or absence of features.
- Majority-label selection at leaves, with deterministic ties.
- Exhaustive feature-subset selection at a specified depth.
- Decision-path enumeration and sample accuracy evaluation.
- Non-mutating tree pruning that preserves predictions by default.
- Unit tests and reproducible synthetic examples.

## Architecture

| Component | Responsibility |
| --- | --- |
| `Node` | Stores a feature decision or a leaf label |
| `Record` | Represents a labeled example |
| `Diagnoser` | Traversal, prediction, evaluation, path discovery, pruning |
| `build_tree` | Recursively partitions labeled examples by chosen features |
| `optimal_tree` | Enumerates feature subsets and selects the best sample score |

```mermaid
flowchart TD
    A[Feature: vibration present?]
    A -->|Yes| B[Label: inspect]
    A -->|No| C[Label: normal]
```

This diagram illustrates the pruned tree in the **synthetic equipment example**,
not a real-world equipment diagnostic recommendation.

## Quick Start

Requires Python 3.8 or newer. No third-party packages are required.

```bash
python demo.py
python -m unittest discover -s tests -v
```

On systems where the executable is named `python3`, use that instead.

Example output:

```text
Synthetic equipment classification
Full tree nodes: 7
Pruned tree nodes: 3
Selected feature: vibration
Training example accuracy: 1.0
[] -> normal
['indicator'] -> normal
['vibration'] -> inspect
```

The reported accuracy is for four synthetic **training** examples only; it is
not a measure of real-world predictive performance.

## Usage

```python
from ex11 import Record, build_tree, optimal_tree

rows = [
    Record("normal", []),
    Record("normal", ["indicator"]),
    Record("inspect", ["vibration"]),
    Record("inspect", ["vibration", "indicator"]),
]

tree = build_tree(rows, ["vibration", "indicator"])
compact = tree.minimize()
assert tree.node_count() == 7
assert compact.node_count() == 3
assert compact.predict(["vibration"]) == "inspect"

selected = optimal_tree(rows, ["vibration", "indicator"], depth=1)
print(selected.predict([]))
```

The original names `Diagnoser` and `diagnose` remain available for the academic
API; prefer `predict` for general classification.

An unsupported leaf returns `None`. By default `minimize()` copies the tree,
merges equivalent branches, and preserves this behavior. The optional
`remove_empty=True` mode collapses unsupported branches and can change
predictions on unrepresented inputs.

## Algorithmic Considerations

For n records and d chosen binary features, the complete tree has
2^(d+1) - 1 nodes. After preprocessing each record's features into a set,
construction partitions records once at each depth, taking O(n d + 2^d)
time in addition to feature preprocessing, assuming ordinary hash operations.
A prediction follows at most d decisions after building a set of its input
features.

With m candidate features, exhaustive subset selection explores C(m, d)
trees and scores each on the provided records. It is suitable for small feature
sets, not large-scale learning. This is not a CART/ID3 implementation:
it uses caller-supplied feature order and exhaustive subset selection rather
than information gain or learned thresholds.

## Verification

The suite contains 29 tests, including a seeded randomized check of 50 small
trees over every combination of four features. The tests cover label selection,
unknown combinations, path enumeration, feature search, input validation, and
prediction preservation under default pruning.

## Academic Context

Originally implemented as university coursework. The standalone refactoring,
bug fixes, generic demo, regression tests and documentation were prepared
with AI assistance in a later portfolio revision. See
[revision notes](docs/PORTFOLIO-REVISION.md) for the changes and limitations.

The original submission remains separate in the original archive / repository
history. This revision has not been tested against the original course grader.
