# Experiment checklist

- [ ] State the prediction time, future interval and follow-up requirement before training.
- [ ] Check a reading received late, an exact tie and a channel with no data.
- [ ] Confirm that labels, IDs, wards, hidden variables and future measurements are absent from model inputs.
- [ ] Verify person sets are disjoint and training outcomes end before the next group.
- [ ] Check fold-specific imputation and scaling. Avoid using validation rows to estimate them.
- [ ] Compare candidates on the same rows. Record the chosen validation threshold and why.
- [ ] Keep the deliberately invalid demonstration outside stored runs and exports.
- [ ] Freeze the decision before final evaluation. Report the result even if it underperforms.
- [ ] State which denominators were too small to report. Avoid claims about clinical utility.
