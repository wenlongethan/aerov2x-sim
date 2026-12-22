# Third-party components

The MIT licence in `LICENSE` covers only the original files of this project. It does not
relicense anything listed here. Nothing below is bundled in this directory; each package is
installed from PyPI by the user under its own licence. Licences are as declared in the package
metadata on 22 December 2026.

| Component | Version used | Licence | Used for |
|---|---|---|---|
| Eclipse SUMO (`eclipse-sumo`, `sumo-data`, `traci`, `sumolib`) | 1.29.0 | EPL-2.0 OR GPL-2.0-or-later | traffic simulation and its Python interface |
| NumPy | see `requirements.lock` | BSD-3-Clause and bundled notices | numerics |
| Matplotlib | see `requirements.lock` | Matplotlib licence (PSF-based) | figures |
| pytest | see `requirements.lock` | MIT | tests |

Only for the optional `airsim_ext/`:

| Component | Version used | Licence | Used for |
|---|---|---|---|
| Microsoft AirSim client (`airsim`) | 1.8.1 | MIT | simulator interface |
| `msgpack-rpc-python` | 0.4.1 | Apache-2.0 | dependency of the AirSim client |
| `opencv-contrib-python` | not pinned | Apache-2.0 | image files |
| pandas | not pinned | BSD-3-Clause | tables |
| Ultralytics (not installed, not used for any result) | - | AGPL-3.0 or commercial; check before use | possible back end of `cv_hook.py` |

AirSimNH, the Unreal environment in which the AirSim data were recorded, and images rendered
from it are not included here. Their redistribution terms were not established.

The SUMO network files in `aerov2x/conflict/scenario/` were generated with SUMO's `netconvert`
from node and edge files written for this project. No external map data are used.
