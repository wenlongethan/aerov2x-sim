# AeroV2X-Sim

Two small, reproducible SUMO experiments on a simple question: when does it help road traffic if a drone
shares what it sees over V2X? It is a research and teaching tool, not a driving-safety product.

| | Question | Entry point |
|---|---|---|
| **1. Conflict warning** | Buildings hide crossing cars at a junction. How much earlier is a driver warned if a drone above the junction broadcasts what it sees, and what do packet loss and latency do to that? | `python -m aerov2x.conflict.batch` |
| **2. Camera outage** | A roadside camera fails for two minutes. How much of the junction can one patrolling drone cover instead? | `python -m aerov2x.outage.experiment` |
| Experimental: AirSim | What do a simulated camera and LiDAR return for parked cars from 25 to 80 m? | [`airsim_ext/`](airsim_ext/README.md), offline analysis checked only |

![Packet loss under both confirmation rules](docs/figures/conflict_packet_loss.png)

## Install

Python 3.10 or newer. SUMO is installed from PyPI; no separate SUMO installation, GUI or AirSim is needed.

```
python -m venv .venv
.venv\Scripts\activate            # Windows.  Linux: source .venv/bin/activate
python -m pip install -r requirements.lock
```

## First result

```
python -m aerov2x.outage.experiment --seeds 2 --out runs/first
```

This prints a coverage table and writes figures and a replay page, `runs/first/replay_fail12.html`.
Measured on a Windows 11 laptop from an empty environment: 82 s to install without a download cache, 10 s for this
run. The download time depends on the connection.

Two recorded replays need no installation. Download the file and open it in a browser:
[failure at 12 s](docs/replay/outage_fail12.html) and [failure at 24 s](docs/replay/outage_fail24.html), the least favourable of
the ten failure times.

## Full experiments

```
# 1. Conflict warning: 110 simulations
python -m aerov2x.conflict.batch --seeds 10 --duration 600 --jobs 4 --policies legacy_cycles fresh_observations --out runs/conflict
python -m aerov2x.conflict.compare runs/conflict

# 2. Camera outage: hackathon setting, then ten failure times
python -m aerov2x.outage.experiment --seeds 10 --out runs/outage
python -m aerov2x.outage.experiment --seeds 10 --starts 12 18 24 30 36 42 48 54 60 66 --end 210 --out runs/outage_starts
python -m aerov2x.outage.verify runs/outage_starts        # scores the stored tracks again

# Tests: without a simulator, then with short SUMO runs
python -m pytest -m "not sumo"
python -m pytest -m sumo
```

On that laptop (Windows 11, Python 3.10, 10 workers) the first experiment took 12 minutes and the two others 27 and 75 s.
On Linux (Python 3.13, 4 workers) the first took 21 minutes. Both systems gave the same results. A run that is incomplete or fails a check writes no report: its directory is
renamed to `<name>.INCOMPLETE-<id>` and the exit code is 2.

## Results

Definitions, assumptions and statistics are in [docs/METHODS.md](docs/METHODS.md); tables are in [`results/`](results/).

### 1. Conflict warning

10 seeds, 600 s each, 70 crossing conflicts, 1.67 simulated hours per condition. A driver who ignores the yield
sign is injected every 15 s, so this is a **stress test** and the counts are not real-world rates.

| Channel | Mean lead time | Warned >= 3 s ahead | False-alarm pairs / h | Collisions, any direction |
|---|---|---|---|---|
| No UAV (baseline) | 1.53 s | 0 % | 3.0 | 43 |
| 50 ms, 5 % loss | 4.08 s (old rule 4.21) | 90 % (93) | 66 (73) | 2 (2) |
| 200 ms, 15 % loss | 3.73 s (4.36) | 86 % (97) | 49 (99) | 9 (2) |
| 500 ms, 30 % loss | 3.12 s (4.00) | 63 % (91) | 46 (119) | 11 (4) |
| 50 ms, 90 % loss | 1.83 s (4.16) | 6 % (93) | 5 (149) | not simulated |

The first number uses `fresh_observations`, the default rule; the number in brackets uses `legacy_cycles`.

- On a good channel the drone gives about 2.5 s more warning than on-board sensors alone
  (95 % interval 2.4 to 2.7 s over seeds).
- **The hackathon version looked immune to packet loss because of a counting error.** A warning needs five
  confirmations, and one received packet could confirm itself in every cycle. If only new measurements count, the
  benefit nearly disappears at 90 % loss.
- **The corrected rule is not simply better.** It halves false alarms on bad channels, but it warns later, and in this
  small sample there were more collisions (9 and 11 instead of 2 and 4; sign-flip p = 0.06 and 0.13).
- **False alarms are high on every channel with a drone**: about 45 to 70 warned pairs per hour, against 3 without it.
- No secondary (same-direction or opposing) collisions were seen in the 1.67 h per condition. The 95 % upper limit is
  still 2.2 per hour.

### 2. Camera outage

Share of vehicle-time samples within 35 m of the failed camera's junction that a report not older than 0.6 s covers.
10 seeds, outage of 120 s.

![Coverage against failure time](docs/figures/outage_failure_time.png)

| Policy | Failure at 12 s (hackathon) | Ten failure times, 12 to 66 s |
|---|---|---|
| Drone keeps patrolling | 27.2 % | 19.7 to 29.0 % |
| Drone holds at 25 m | 64.2 % | 49.1 to 66.7 % |
| Drone holds at 55 m | 95.4 % | 73.1 to 97.2 % |

- 95.4 % is close to the best case. If the camera fails just as the drone passes, the drone flies a full loop before it can
  stop, and coverage drops to 73 %.
- The order of the three policies was the same in all 100 combinations of failure time and seed.
- **This does not make 55 m an optimal altitude.** Its view circle (46 m) covers the 35 m target area and the 25 m circle
  (21 m) does not. The model has no loss of image detail with height.
- What the other junction loses while the drone is away is not counted.

## What is not simulated

No real drones, images or radio stack. Detection is geometric with perfect vehicle ids; V2X is packet loss plus latency.
There is no connection between SUMO and AirSim, and no Artery, OMNeT++ or CARLA integration.

## Background

The project started at the IEEE ITSS Hungary Chapter hackathon "V2X Meets the Sky" (Budapest, 14 December 2026). The
presentation there was team work. The code in this directory was written by one person, LIANG Wenlong, with extensive AI
assistance. Version 0.1.0 has had no independent review. The organisers and the projects named here do not endorse it.

Changed after the event: complete-or-nothing batches, the second confirmation rule, collision detection in all directions,
track checks before scoring, simulated instead of assumed failure times, the time-stamp and speed checks in the AirSim scripts,
tests and documentation. The hackathon numbers are still reproduced by `--policies legacy_cycles` and by the 12 s failure time.

One experiment shown at the event (816 vehicles, 40 and 60 m) is not part of this project, because its source was not found.

## Licence

MIT for the original code, see [LICENSE](LICENSE). SUMO and other dependencies keep their own licences, see
[THIRD_PARTY.md](THIRD_PARTY.md).
