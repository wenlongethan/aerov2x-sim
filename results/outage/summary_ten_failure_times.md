# Camera-outage results (auto-generated)

10 traffic seeds, 210 s per run, outage of 120 s, target radius 35 m around junction B.

Coverage is the share of vehicle-time samples in the target area with a report at most 0.6 s old. It is not the share of vehicles seen. Every seed has equal weight. 'Camera online' (100 %) and 'No backup' (0 %) are bounds by definition, not results.

| Failure at (s) | Patrol | Hold 25 m | Hold 55 m | Hold 55 m stops after (s) |
|---|---|---|---|---|
| 12 | 27.2 % (24.6-31.4) | 64.2 % (57.8-69.1) | 95.4 % (93.7-97.0) | 14.2 |
| 18 | 26.0 % (23.8-29.5) | 64.9 % (58.4-69.7) | 97.2 % (96.1-97.9) | 8.2 |
| 24 | 24.0 % (21.8-26.7) | 49.1 % (45.0-52.1) | 73.1 % (66.8-79.3) | 49.6 |
| 30 | 20.9 % (17.0-23.1) | 49.9 % (46.4-53.4) | 73.6 % (67.2-80.5) | 43.6 |
| 36 | 20.0 % (16.2-22.0) | 52.6 % (48.8-56.3) | 76.8 % (71.2-82.6) | 37.6 |
| 42 | 19.7 % (16.3-22.1) | 55.6 % (51.1-60.3) | 80.8 % (76.0-85.9) | 31.6 |
| 48 | 23.5 % (19.8-26.2) | 58.3 % (53.1-63.3) | 84.7 % (79.6-90.4) | 25.6 |
| 54 | 28.5 % (25.3-31.8) | 61.2 % (55.6-65.8) | 88.9 % (84.3-94.3) | 19.6 |
| 60 | 29.0 % (25.9-32.4) | 63.8 % (58.0-69.2) | 92.9 % (90.1-96.7) | 13.6 |
| 66 | 28.6 % (25.9-31.6) | 66.7 % (61.6-73.4) | 96.9 % (96.0-98.1) | 7.6 |

In brackets: lowest and highest seed.

55 m scores higher than 25 m because its geometric footprint (46 m radius) covers the 35 m target area and the 25 m footprint (21 m) does not. The model has no loss of image resolution with height, so this is not an optimal altitude.

Across failure times the Hold 55 m mean ranges from 73.1 % (failure at 24 s) to 97.2 % (18 s): the result depends on how far the drone is from B when the camera fails.
The order Hold 55 m > Hold 25 m > Patrol holds in 100 of 100 start/seed combinations.
