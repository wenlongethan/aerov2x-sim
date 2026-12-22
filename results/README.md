# Stored results

Copied unchanged from the full runs of version 0.1.0 on Windows 11, Python 3.10.22, SUMO 1.29.0. The same runs on Linux
gave the same numbers. The conflict runs named both rules and were made just before `fresh_observations` became the
default; a rerun with the final code on Linux gave the same numbers. The commands are in the main README, the
definitions in `docs/METHODS.md`.

| Directory | Content |
|---|---|
| `conflict/` | 10 seeds x 600 s, both confirmation rules: summary, values per seed, paired differences with intervals, collision counts |
| `outage/` | 10 seeds: hackathon setting (180 s, failure at 12 s) and ten failure times (210 s) |

Raw records, stored traffic and drone tracks are not included because of their size; the runs recreate them.
