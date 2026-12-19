# Interview practice

**What did HELIX teach you?** A feature can accurately describe the past in a database yet be unavailable at prediction time. Show the observation and availability clocks and demonstrate the deliberate leak.

**How can a perfect model fail?** The invalid model sees the target as a predictor. It solves an easier question using information that does not exist at hour six. High validation performance cannot repair an invalid question.

**Why remove repeat people?** Repeated visits can share patterns. Holding out people prevents evaluation from rewarding memorization. Purging overlapping outcome windows also prevents information from crossing time boundaries.

**Why three data groups?** Training estimates parameters. Validation supports model and threshold choice. The final group estimates performance after those decisions. Repeatedly checking it would turn it into another validation set.

**What if precision is undefined?** There were no positive predictions. For 8 true flags, 2 false flags and 4 misses, precision is 8/10 = 80%, recall is 8/12 ≈ 66.7%, and F1 is 16/22 ≈ 72.7%.

**How do you choose between a forest and logistic regression?** Compare development scores, workload, stability and interpretability. A larger model is not automatically better. Explain the smaller model first.

**What survives restarting?** A numeric snapshot, training configuration fingerprint, scores and the evaluation lock. Regenerating the same seed reproduces the feature table and verifies the fingerprint. No final labels are used for fitting.

**What did you build yourself?** State your actual work and AI assistance. Before claiming independent skill, reproduce a feature, explain a model comparison and write a passing time-boundary test without help.
