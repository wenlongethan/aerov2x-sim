# Camera-outage results (auto-generated)

10 traffic seeds, 180 s per run, outage of 120 s, target radius 35 m around junction B.

Coverage is the share of vehicle-time samples in the target area with a report at most 0.6 s old. It is not the share of vehicles seen. Every seed has equal weight. 'Camera online' (100 %) and 'No backup' (0 %) are bounds by definition, not results.

| Failure at (s) | Patrol | Hold 25 m | Hold 55 m | Hold 55 m stops after (s) |
|---|---|---|---|---|
| 12 | 27.2 % (24.6-31.4) | 64.2 % (57.8-69.1) | 95.4 % (93.7-97.0) | 14.2 |

In brackets: lowest and highest seed.

55 m scores higher than 25 m because its geometric footprint (46 m radius) covers the 35 m target area and the 25 m footprint (21 m) does not. The model has no loss of image resolution with height, so this is not an optimal altitude.
