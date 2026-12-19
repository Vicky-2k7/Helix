# Release verification

Use Python 3.12 with Tk. In a clean environment run

    python -m pip install -r requirements-test.txt
    python -m pip check
    python -m pytest -q -rs

Desktop checks require a display. On Linux with Xvfb installed, run `xvfb-run -a python -m pytest -q -rs`. Investigate any skips before claiming desktop coverage.

## Local evidence

- First combined run had 21 passes and one failure. The raw JSON export escaped the middle dot in the education notice. Export now writes readable UTF-8 and checks all three formats.
- Next run passed 24 tests, including rejecting a mismatched model or cutoff after freezing and preserving a prior run when fitting fails.
- Expanded suite passed 25 tests on Linux with a virtual display. It includes real Tk controls, pointer and keyboard events, window resizing, 980×680 and 1280×840 journeys, cancellation, both themes, model selection, freeze, reveal, exports, backup, restore and restart. Native file and confirmation dialogs are replaced with isolated test paths and responses.
- Data tests cover duplicate and shuffled visits, time ties, late observations, missing channels, exact boundaries, short follow-up, cross-partition people, future-value perturbation, single-class outcomes, a manual confusion matrix and ward suppression.
- Recovery tests cover a damaged database, a restore that would undo the final lock, an invalid export destination and overwriting an existing snapshot. Final predictions are checked against the exported counts.
- A separate starter check created a clean virtual environment, opened the real application and reopened it with package index access disabled.

Native Windows and physical-device scaling remain untested. No human usability study or clinical evaluation was performed. Local test results do not establish hosted CI status.
