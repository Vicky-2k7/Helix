# A first guided experiment

1. **Find a late reading.** Systems rarely receive all measurements immediately. Use Timeline to locate one reading observed before six hours and delivered later. Write down why it must be excluded.
2. **Rebuild one feature.** List included values for channel A and calculate their mean and last-minus-first difference. Compare with extract() in scenario.py. Explain why one reading does not establish a change.
3. **Predict a baseline.** The training event rate is below half in seed 42. Before fitting, predict how often the majority model will flag an event. Why can accuracy be misleading?
4. **Make a decision.** Compare two validation cutoffs. Record false alarms and misses at both. Choose one without looking at the final results. Explain the trade-off in plain language.
5. **Investigate an error.** Open a missed visit, compare it with its nearest neighbour and change one input mentally. Why might two similar visits still have different outcomes?
6. **Audit the experiment.** Export the report after locking. Independently count flagged rows and true positives from scores.csv. Write a new test for an observation at 06:00 received one minute later.
