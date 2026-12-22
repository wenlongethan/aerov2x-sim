# Methods, definitions and assumptions

## 1. Conflict warning at an occluded junction (`aerov2x.conflict`)

**Scene.** A four-way junction. The corner buildings start 12 m from the road axes. East-west has priority
at 50 km/h; north-south yields. Every 15 s one *distracted* driver on the minor road ignores the yield
sign, timed to meet a main-road car within +-1 s. All traffic goes straight on.

**What is idealised**

- SUMO's own right-of-way logic is switched off for main-road cars and violators. Main-road drivers brake
  only after a warning from the simulated system, so the "no system" case is worse than real driving.
- The violators never react to a warning.
- Vehicle ids are perfect. The UAV is a geometric camera model (80 m, 40 degree half-angle, detection
  probability 0.98, Gaussian noise). There is no image processing.
- The radio link is independent packet loss plus latency with +-20 % jitter. There is no channel access,
  no interference and no message size.
- A braking driver is released when the simulator's true state shows that the threat has passed.
- Decisions are taken every 0.1 s, so 50 ms latency acts as one step.

The injected violators make this a stress test (240 violations per hour). Counts and rates must not be read
as real accident figures or as an expected real-world reduction.

**Open and closed loop.** In open loop nobody reacts. One simulation per seed evaluates every channel
condition and both persistence policies on the same traffic. In closed loop warned drivers brake at
4.5 m/s2 after 1 s; this needs one simulation per seed, condition and policy.

**Persistence policy.** A warning needs five confirmations of the same predicted conflict.

| | `legacy_cycles` (hackathon) | `fresh_observations` (default) |
|---|---|---|
| One confirmation is | one decision cycle in which the conflict is predicted | one *new measurement* of the target with the conflict predicted |
| A cached object that is only extrapolated | counts again every 0.1 s | does not count, an active warning is held |
| Conflict not predicted in a cycle | reset | reset; old data cannot restart the count |
| Track older than 1 s | dropped, reset | dropped, reset |

With `legacy_cycles` a single received packet can confirm itself for up to 1 s. This is why the hackathon
version looked insensitive to packet loss. Exact rules are in `aerov2x/conflict/persistence.py`.

**Metrics**

- *Conflict*: a crossing pair (heading difference 30 to 150 degrees, both within 60 m of the junction) that
  overlaps or comes closer than 5 m, centre to centre.
- *Conflict time* `tc`: first overlap, or closest approach for a near miss.
- *Detected*: the first warning to either vehicle of the pair falls in `[tc - 15 s, tc)`.
- *Lead time*: `tc` minus that warning, for detected conflicts only.
- *Timely*: lead time of at least 3 s; the denominator is all conflicts.
- *Actionable*: the warning reached a driver who can react (not the violator).
- *False alarm*: a warned pair that never became a conflict; *over 10 m* if it never came closer than 10 m.
- `precision` keeps the hackathon definition, in which a conflict pair that was warned only after the
  conflict is a miss but not a false alarm. `precision_all_warned` divides by all warned pairs.
- *Crossing collisions* is the hackathon metric. It cannot see rear-end or head-on collisions.
  *Collisions, any direction* tests every pair in the whole network at every step; an overlap that resumes
  within 1 s is the same event.

**Statistics.** The seed is the unit of replication. `aerov2x.conflict.compare` gives paired differences with
percentile bootstrap intervals over seeds, an exact sign-flip test, and exact Poisson intervals for
collision counts. With 10 seeds these are coarse, and nothing is corrected for multiple comparisons.

## 2. Camera outage at a junction (`aerov2x.outage`)

**Scene.** Two signalised junctions, A and B, 200 m apart. One drone patrols both. The roadside camera at B
fails for 120 s. Five policies are scored on the same traffic:

| Policy | Meaning |
|---|---|
| Camera online / No backup | bounds, 100 % and 0 % by definition |
| Patrol | the drone keeps circling (25 m above A, 55 m above B) |
| Hold 25 m / Hold 55 m | at the failure the drone is ordered to stop above B on its next pass, at 25 or 55 m. The 25 m drone flies its whole patrol at 25 m |

**Metric.** Share of vehicle-time samples inside 35 m of B for which B has a report at most 0.6 s old. A car
that waits for 30 s weighs more than a car that passes in 5 s. The share of individual vehicles seen at
least once is stored separately and is higher. The result is computed per seed and then averaged.

**What is idealised**

- The drone is a SUMO vehicle on an elevated lane. There is no flight dynamics, wind or battery, and the
  drone can only stop on its outward pass. If the camera fails when the drone is too close to B to brake, it
  flies a full loop first.
- The camera footprint is a circle, `altitude x tan(40 deg)`: 21 m at 25 m and 46 m at 55 m. The model has no
  loss of image detail with height. The 55 m result therefore says that its circle covers the 35 m target
  area. It does not say that 55 m is a good or optimal altitude.
- With 0.2 s steps a latency of 150 ms +-20 % always means "next step". Differences between small latencies
  cannot be studied here.
- What junction A loses while the drone holds above B is not counted.

**Failure time.** The result depends on where the drone is when the camera fails. For every failure time the
hold flight is simulated again. Shifting the scoring window over one recorded flight would be wrong.

**Checks before scoring.** Traffic and drone track must have the same length, step numbers and time stamps;
the hold flight must arrive, stop at the right place, stay until the repair and leave. A run that fails any
check produces no report.

## 3. AirSim extension (`airsim_ext`)

Separate from the two experiments; SUMO and AirSim are not connected. See `airsim_ext/README.md`.
