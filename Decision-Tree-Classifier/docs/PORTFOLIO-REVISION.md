# Portfolio revision

## Provenance

The source was originally one Python file, ex11.py. The original archive was
preserved unchanged. The academic project contains a Node type, labeled Record
type, Diagnoser, tree-building logic, accuracy evaluation, path enumeration,
subset search and an initial minimization attempt.

The rewritten ex11.py keeps that educational algorithmic structure and its
main API names. The new implementation, demo, regression suite and documentation
were prepared with AI assistance. This work should not be claimed as an
independently authored new personal project or as the untouched course code.

## Changes

- Replaced shared mutable default arguments in recursive helpers with local
  state, and fixed exact matching for paths to None.
- Replaced leaf selection scans with recursive partitioning of labeled records.
  Precomputed feature membership sets and deterministic majority-label voting.
- Added bottom-up branch pruning. Identical branches collapse into one subtree
  without changing predictions, and the input tree is left untouched. Removing
  unsupported branches is a separate optional, prediction-changing mode.
- Retained exhaustive feature-subset search and added deterministic ties and
  depth validation without materializing the combinations list.
- Added parsing that handles blank lines, validation of candidate feature lists,
  and a generic predict method.
- Added a synthetic equipment example, 29 standard-library unit tests, and
  README documentation.

## Test results

Python source compilation and all 29 unit tests passed. The suite includes
one deterministic randomized test containing 50 generated datasets and
16 feature combinations per dataset, for 800 before/after pruning comparisons.
The demonstration prints 7 nodes before pruning and 3 afterward. The reported
training accuracy of 1.0 applies only to the provided synthetic examples.

## Limitations

- Tests are bounded checks, not a proof of correctness for arbitrary input.
- The original university grader and full API specification were unavailable.
  Helper methods were restructured; compatibility with all legacy calls is
  not guaranteed.
- The tree has exponential worst-case space and time with respect to the chosen
  feature count. Feature selection uses an exhaustive combinations search.
- Candidate selection scores the same records on which each tree is built;
  there is no independent evaluation, generalization estimate or validation
  on real data.
- Unsupported combinations produce no prediction by default; opting into
  remove_empty may produce a label for combinations with no training examples.
- Examples are synthetic and non-medical. This code is not validated for
  healthcare, industrial diagnostics, or other high-stakes decisions.
