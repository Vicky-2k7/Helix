# Synthetic data · Education only

HELIX-1 generates a fixed 2,400 fictional visits per seed. The only import is a strict JSON configuration with an integer seed from 0 to 999999, format HELIX-1 and the education notice. No record files are accepted. Use example-seed.json or Save seed. Results are reproducible in the tested environment. Cross-version differences can change a fingerprint and block reopening.

## Timing

- Admissions start on 1 January 2025 UTC, 90 minutes apart. Some people reappear. IDs are randomly generated and wards are fictional. No identifiers are learned by the model.
- Observation times are minutes since admission. Availability is observation time plus a nonnegative simulated delay. Both must be at most 360 minutes. Rows are ordered by observation time, availability, channel and numeric value. The largest value breaks a remaining exact timestamp tie.
- The outcome is one if an artificial event occurs after minute 360 and through minute 1080 inclusive. Events through minute 360 are excluded. Incomplete follow-up is excluded even when an event was recorded. A fully observed visit with no event in the window is negative.
- A hidden level and slope influence noisy signals and a probabilistic event. Conditional on no early event, the generator draws the future event with probability sigmoid(−1.5 + 1.1 × level + 0.85 × slope). The hidden values never enter the model. Timing, missing readings and artificial noise are generated locally.
- Channels A–D have no medical units. Their features are count, missing indicator, last value, mean and last minus first. With no data, count is zero and numeric summaries are missing. One observation gives no change value. Numeric missing values use training medians, with zero for entirely empty columns.

## Example audit

A measurement taken at 05:59 but received at 06:01 is excluded. A measurement received exactly at 06:00 is eligible. An event at 06:00 excludes the encounter. An event at 18:00 is positive with complete follow-up. Do not infer a negative label from missing follow-up.
