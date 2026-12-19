# Architecture

```mermaid
flowchart TD
 A[Seed configuration] --> B[Generate fictional visits]
 B --> C[Observation eligibility ledger]
 C --> D[Training validation and final partitions]
 D --> E[Development fitting]
 D --> F[Disposable leakage comparison]
 E --> G[SQLite run registry]
 G --> H[Frozen model and threshold]
 H --> I[Single final evaluation]
 I --> J[Reports and error explorer]
 G --> J
```

**scenario.py** validates seeds and produces visits, outcomes, eligibility decisions, ordered feature tables and person-disjoint time groups. Feature aggregation and the timeline use the same ledger function.

**learning.py** fits candidates, computes validation metrics and stores numeric tree arrays or logistic coefficients with fitted preprocessing values. It compares the saved representation with scikit-learn on validation rows. No executable serialized model is imported. The separate leakage function uses temporary development arrays only.

**workspace.py** keeps one immutable run per seed. An integer ID, feature list, dependency versions, scenario hash, evaluation metrics and parameter values are stored together. A unique lock row binds a digest to the experiment, selected model and threshold. An immediate SQLite transaction prevents concurrent final evaluations. Restoring an older backup that would unlock a seed fails. A seed file never imports a model.

**app.py** owns all Tk widgets and database writes. A single background thread fits models. The UI checks results periodically. Cancellation is cooperative between fits, with an extra check before saving. Validation, export and recovery are synchronous local operations. The demo cannot write registry records. Reports reflect validation until the final result is revealed.

## Boundaries

This is an educational lock. Someone who can replace the database, change code or generate many seeds can still bias an experiment. Digests detect accidental changes and cannot establish a snapshot's origin. Restore only backups you created. Runs use fixed low-complexity settings. The exercise compares these candidates rather than searching hyperparameters on test data.
