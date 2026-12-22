# AirSim extension (experimental, offline)

Scripts that let a simulated drone hover at 25, 40, 55 and 80 m in AirSim and record what its simulated
camera and LiDAR return for parked cars. Software simulation only. There is no link between AirSim and
the SUMO experiments of this project.

## Status

- One recorded run exists (14 December 2026, AirSimNH 1.8.1, 12 frames at each altitude, 960 x 540 camera,
  32-channel LiDAR). The raw data are not included.
- For v0.1.0 its tables were **recomputed offline** from the recorded data. The simulation was not run again.
- The start command of the recorded run was not kept. `config.json` holds the settings stored with that run
  (12 frames; the hackathon copy said 10).
- The changed capture script (LiDAR read before the slow depth request, time stamps and sync fields) has been
  tested with a fake client only.

## Files

| File | Purpose |
|---|---|
| `check_connection.py` | read-only check of a running AirSim |
| `capture_experiment.py` | flies the simulated drone and records; starts only when called explicitly |
| `speed_experiment.py` | speed of a scripted car and of the drone; same |
| `analyze_results.py`, `task2_properties.py` | offline analysis of a recorded run |
| `sync_table.py` | time differences between RGB, LiDAR and depth |
| `recompute.py` | recomputes a recorded run and compares it with its stored tables |
| `cv_hook.py` | optional place for a real detector; off, never used for a result |

```
python -m pip install -r requirements.txt          # Python 3.8 to 3.11
python recompute.py --run-dir <recorded run> --speed-dir <speed test> --out <new directory>
python capture_experiment.py --frames 12           # needs a running AirSim
python -m pytest tests                             # no AirSim needed
```

## Reading the recorded data

- **Boxes are not detections by a vision model.** `simGetDetections` returns annotations from the simulator's
  own object list. They say how large a car appears, not how well a detector would work.
- **Depth was captured once per altitude** (4 images) and reused for the other 44 frames.
- **LiDAR and RGB are not strictly synchronised.** In the first frame of every altitude the LiDAR sweep is 9.7 to
  17.5 s later than the image, because depth was read in between. The other 44 pairs differ by 0.03 to 0.20 s.
  `sync_valid` marks pairs within 0.25 s, which is less than half the shortest time between two images.
- LiDAR points belong to a car according to simulator labels and the nearest true position.
- One place, parked cars, a hovering drone: repeated frames are not independent scenes.
- Box size follows the pinhole trend with altitude. The absolute values differ from it.
