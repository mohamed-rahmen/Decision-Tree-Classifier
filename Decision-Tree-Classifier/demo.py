"""Run a small, synthetic equipment-classification example."""
from ex11 import Record, build_tree, optimal_tree


def main():
    # Synthetic labels and non-medical features; not a real diagnostic model.
    training = [
        Record("normal", []),
        Record("normal", ["indicator"]),
        Record("inspect", ["vibration"]),
        Record("inspect", ["vibration", "indicator"]),
    ]
    features = ["vibration", "indicator"]
    full = build_tree(training, features)
    compact = full.minimize()
    selected = optimal_tree(training, features, depth=1)

    print("Synthetic equipment classification")
    print("Full tree nodes:", full.node_count())
    print("Pruned tree nodes:", compact.node_count())
    print("Selected feature:", selected.root.data)
    print("Training example accuracy:", selected.calculate_success_rate(training))
    for sample in ([], ["indicator"], ["vibration"]):
        print(f"{sample!r} -> {selected.predict(sample)}")


if __name__ == "__main__":
    main()
