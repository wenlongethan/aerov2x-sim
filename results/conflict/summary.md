# Conflict-warning results (auto-generated)

10 seeds, 1.67 simulated hours per condition. Open loop: all conditions and policies share the same traffic. Closed loop: warned drivers brake, one simulation per seed, condition and policy.

A distracted driver who ignores the yield sign is injected every 15 s, so the counts are for a stress test and are not real-world rates. Lead time covers detected conflicts only. The timely share uses all conflicts as denominator.

## Persistence policy: `legacy_cycles`

| Condition | Detected | Mean lead (s) | >= 3 s | Reaches a driver who can react, >= 3 s | False-alarm pairs / h | Crossing collisions | Collisions, any direction |
|---|---|---|---|---|---|---|---|
| No system | - | - | - | - | - | 56 | 56 |
| Baseline | 69/70 | 1.53 | 0% | 0% | 3.0 | 43 | 43 |
| Ideal | 69/70 | 4.41 | 93% | 84% | 71.4 | 2 | 2 |
| Normal | 70/70 | 4.21 | 93% | 90% | 72.6 | 2 | 2 |
| Congested | 70/70 | 4.36 | 97% | 93% | 99.0 | 2 | 2 |
| Poor | 70/70 | 4.00 | 91% | 81% | 118.8 | 4 | 4 |

Latency sweep, 5 % loss: 0 ms: 4.43 s / 91%, 100 ms: 4.35 s / 94%, 200 ms: 4.07 s / 89%, 300 ms: 4.06 s / 89%, 500 ms: 4.02 s / 90%, 750 ms: 3.88 s / 96%, 1000 ms: 2.61 s / 36%, 1500 ms: 1.53 s / 0%, 2000 ms: 1.53 s / 0% (mean lead / share warned >= 3 s ahead).

Loss sweep, 50 ms: 0 %: 4.32 s / 91%, 10 %: 4.41 s / 96%, 20 %: 4.33 s / 94%, 30 %: 4.46 s / 94%, 50 %: 4.52 s / 96%, 70 %: 4.44 s / 97%, 90 %: 4.16 s / 93% (mean lead / share warned >= 3 s ahead).

## Persistence policy: `fresh_observations`

| Condition | Detected | Mean lead (s) | >= 3 s | Reaches a driver who can react, >= 3 s | False-alarm pairs / h | Crossing collisions | Collisions, any direction |
|---|---|---|---|---|---|---|---|
| No system | - | - | - | - | - | 56 | 56 |
| Baseline | 69/70 | 1.53 | 0% | 0% | 3.0 | 43 | 43 |
| Ideal | 69/70 | 4.31 | 90% | 81% | 68.4 | 2 | 2 |
| Normal | 69/70 | 4.08 | 90% | 89% | 66.0 | 2 | 2 |
| Congested | 69/70 | 3.73 | 86% | 69% | 48.6 | 9 | 9 |
| Poor | 70/70 | 3.12 | 63% | 44% | 46.2 | 11 | 11 |

Latency sweep, 5 % loss: 0 ms: 4.24 s / 89%, 100 ms: 3.78 s / 79%, 200 ms: 3.65 s / 84%, 300 ms: 3.70 s / 81%, 500 ms: 3.64 s / 83%, 750 ms: 3.18 s / 69%, 1000 ms: 1.99 s / 7%, 1500 ms: 1.53 s / 0%, 2000 ms: 1.53 s / 0% (mean lead / share warned >= 3 s ahead).

Loss sweep, 50 ms: 0 %: 4.29 s / 90%, 10 %: 4.18 s / 94%, 20 %: 4.07 s / 89%, 30 %: 3.77 s / 84%, 50 %: 3.62 s / 81%, 70 %: 2.91 s / 46%, 90 %: 1.83 s / 6% (mean lead / share warned >= 3 s ahead).

`legacy_cycles` lets one received packet confirm itself through extrapolation. Do not read its flat loss curve as robustness to packet loss; compare with `fresh_observations`.
