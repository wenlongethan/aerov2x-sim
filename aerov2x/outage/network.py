"""Two signalised junctions 200 m apart and one elevated drone lane that loops over both."""
import math
import subprocess

from aerov2x.sumo_env import binary


def build(net, high, cfg):
    """Write the network, traffic and SUMO configuration for a drone lane that is `high` metres above B."""
    b = int(cfg.b_x)
    end = f"{cfg.end_s:g}"
    # One independent centre-aligned elevated edge loops over the junctions.
    # An unrolled track avoids road junction logic on the virtual flight path.
    pts = [(-40, 0, 25)]
    for _ in range(max(5, math.ceil(cfg.end_s / 45))):       # one loop takes about 47 s
        pts += [(0, 0, 25), (b, 0, high), (b + 12, 0, high), (b + 16, 4, high), (b + 12, 8, high),
                (b, 8, high), (0, 8, 25), (-12, 8, 25), (-16, 4, 25), (-12, 0, 25)]
    pts += [(0, 0, 25), (b, 0, high), (b + 40, 0, high)]
    nodes = {"A": (0, 0, 0), "B": (b, 0, 0), "W": (-130, 0, 0), "E": (b + 130, 0, 0), "AN": (0, 125, 0), "AS": (0, -125, 0),
             "BN": (b, 125, 0), "BS": (b, -125, 0), "U0": pts[0], "U1": pts[-1]}
    lines = ["<nodes>"]
    for k, (x, y, z) in nodes.items():
        kind = "traffic_light" if k in ("A", "B") else "dead_end"
        lines.append(f'<node id="{k}" x="{x}" y="{y}" z="{z}" type="{kind}"/>')
    write(net / "map.nod.xml", lines + ["</nodes>"])
    lines = ["<edges>"]
    for a, c in [("W", "A"), ("A", "B"), ("B", "E"), ("AN", "A"), ("AS", "A"), ("BN", "B"), ("BS", "B")]:
        for u, v in [(a, c), (c, a)]:
            lines.append(f'<edge id="{u}-{v}" from="{u}" to="{v}" speed="13.89" numLanes="1" allow="passenger"/>')
    shape = " ".join(",".join(map(str, p)) for p in pts)
    lines.append(f'<edge id="air" from="U0" to="U1" spreadType="center" allow="drone" speed="10" width="1" shape="{shape}"/>')
    write(net / f"h{high}.edg.xml", lines + ["</edges>"])
    subprocess.run([binary("netconvert"), "-n", "map.nod.xml", "-e", f"h{high}.edg.xml", "-o", f"h{high}.net.xml",
                    "--offset.disable-normalization", "--no-turnarounds", "--junctions.corner-detail", "0"],
                   cwd=net, check=True, stdout=subprocess.DEVNULL)
    lines = ["<routes>",
             '<vType id="uav" vClass="drone" length="0.5" width="0.4" minGap="0" sigma="0" accel="3" decel="3" maxSpeed="10" speedFactor="1"/>',
             '<vType id="car" vClass="passenger" length="4.5" speedFactor="1"/>',
             '<vehicle id="U" type="uav" depart="0" departPos="1" departSpeed="10"><route edges="air"/></vehicle>']
    for i, edges in enumerate(["W-A A-B B-E", "E-B B-A A-W", "AN-A A-AS", "AS-A A-AN", "BN-B B-BS", "BS-B B-BN"]):
        rate = 0.15 if i < 2 else 0.085
        lines.append(f'<flow id="f{i}" type="car" begin="0" end="{end}" probability="{rate}" departSpeed="max"><route edges="{edges}"/></flow>')
    write(net / "traffic.rou.xml", lines + ["</routes>"])
    write(net / f"h{high}.sumocfg", [
        f'<configuration><input><net-file value="h{high}.net.xml"/><route-files value="traffic.rou.xml"/></input>'
        f'<time><step-length value="{cfg.dt_s}"/><end value="{end}"/></time></configuration>'])


def write(path, lines):
    path.write_text("\n".join(lines), encoding="utf-8", newline="\n")
