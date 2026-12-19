# HELIX

**Synthetic data · Education only**

An offline Python desktop lab for spotting time leakage in machine learning. Make a forecast after six hours of a fictional encounter, then see how a model can score perfectly by reading the answer from the future. All channels use invented units. HELIX has no medical interpretation or real patient input.

## Start

Extract everything into a writable folder. Use Python 3.12 with Tk and pip. The first launch installs dependencies into a private .venv folder and needs internet access. Later launches use that local environment.

- Windows — double-click Start-Windows.bat. If Python is missing, install Python 3.12 with Tcl/Tk support.
- Fedora — use Python 3.12 with python3-tkinter, then run `python3.12 start.py`.
- Existing virtual environment — install `python -m pip install -r requirements.txt` and run `python app.py`.

Use one instance at a time. Minimum usable window size is 980 × 680. Alt+1 through Alt+8 switches screens. Guide toggles exercises. Double-click or press Enter on a selected table row to open it where supported.

## Try this first

1. Keep the default seed 42. In **Leakage lab**, run the isolated comparison. Why did an invalid predictor look so good? Open the example timeline and compare the event time with the six-hour cutoff.
2. In **Data studio**, inspect a training visit. In **Timeline**, select a point. Each horizontal segment connects observation to availability. Teal means included. Orange means unavailable. A future event in the final partition stays hidden until evaluation.
3. In **Model lab**, train four candidates. Double-click a model row or choose from the dropdown. Adjust the cutoff and compare flags per 100 with missed events. See the selected model's cases in **Error explorer**.
4. **Freeze selection** permanently records the chosen model and cutoff for this seed in this workspace. Reveal the final results only after choosing. The upper metrics switch to final data. The lower comparison remains validation-only.
5. In **Reports**, export the current evaluation and make a backup. Reopen results from **Run history** after restarting. To repeat the experiment with a different dataset, generate a new seed. A seed file contains configuration only.

The workspace defaults to .helix/helix.db in your home folder. HELIX_HOME can select a separate location. Restore accepts trusted HELIX snapshots and protects existing freezes. It replaces the workspace after making a safety copy. Back up before moving between systems. Local data is not encrypted.

## Project guide

- [Architecture and data flow](ARCHITECTURE.md)
- [Synthetic dataset and labels](DATASET.md)
- [Model card](MODEL_CARD.md)
- [Leakage checklist](LEAKAGE_CHECKLIST.md)
- [Test evidence](TESTING.md)
- [LevelUp mapping](ROADMAP_MAPPING.md)
- [Practice exercises](LEARNING_GUIDE.md)
- [Interview guide](INTERVIEW_PREPARATION.md)

This AI-assisted project is a learning exercise. It does not estimate patient risk, recommend care or establish real-world model accuracy.
