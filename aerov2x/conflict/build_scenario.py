"""Generate the occluded 4-way intersection (network, routes, buildings).

Run once (the generated files are also shipped in ./scenario):
    python -m aerov2x.conflict.build_scenario
"""
import os
import re
import subprocess

import aerov2x.config as C
from aerov2x.sumo_env import binary

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "scenario")


def write(name, text):
    with open(os.path.join(OUT, name), "w", encoding="utf-8", newline="\n") as f:
        f.write(text)


def build(sim_end=3600):
    os.makedirs(OUT, exist_ok=True)
    L = C.ARM_LENGTH
    write("skyguard.nod.xml", f"""<nodes>
  <node id="C" x="0" y="0" type="priority"/>
  <node id="N" x="0" y="{L}" type="dead_end"/>
  <node id="S" x="0" y="{-L}" type="dead_end"/>
  <node id="Nm" x="0" y="{C.SLOW_ZONE + 7.2}" type="priority"/>
  <node id="Sm" x="0" y="{-(C.SLOW_ZONE + 7.2)}" type="priority"/>
  <node id="E" x="{L}" y="0" type="dead_end"/>
  <node id="W" x="{-L}" y="0" type="dead_end"/>
</nodes>
""")
    m, s, z = C.MAIN_SPEED, C.SIDE_SPEED, C.SLOW_ZONE_SPEED
    write("skyguard.edg.xml", f"""<edges>
  <edge id="W2C" from="W" to="C" priority="2" numLanes="1" speed="{m}"/>
  <edge id="C2E" from="C" to="E" priority="2" numLanes="1" speed="{m}"/>
  <edge id="E2C" from="E" to="C" priority="2" numLanes="1" speed="{m}"/>
  <edge id="C2W" from="C" to="W" priority="2" numLanes="1" speed="{m}"/>
  <edge id="N2Nm" from="N" to="Nm" priority="1" numLanes="1" speed="{s}"/>
  <edge id="N2C" from="Nm" to="C" priority="1" numLanes="1" speed="{z}"/>
  <edge id="C2S" from="C" to="S" priority="1" numLanes="1" speed="{s}"/>
  <edge id="S2Sm" from="S" to="Sm" priority="1" numLanes="1" speed="{s}"/>
  <edge id="S2C" from="Sm" to="C" priority="1" numLanes="1" speed="{z}"/>
  <edge id="C2N" from="C" to="N" priority="1" numLanes="1" speed="{s}"/>
</edges>
""")
    subprocess.check_call([
        binary("netconvert"),
        "-n", os.path.join(OUT, "skyguard.nod.xml"),
        "-e", os.path.join(OUT, "skyguard.edg.xml"),
        "-o", os.path.join(OUT, "skyguard.net.xml"),
        "--no-turnarounds", "true",
        "--offset.disable-normalization", "true",
        "--junctions.corner-detail", "0",
        "--no-warnings", "true",
    ])
    # netconvert writes its call, including absolute local paths, into a leading comment
    net = os.path.join(OUT, "skyguard.net.xml")
    with open(net, encoding="utf-8") as f:
        text = f.read()
    write("skyguard.net.xml", re.sub(r"<!--.*?-->\s*", "", text, count=1, flags=re.S))

    pm, ps = C.MAIN_FLOW / 3600.0, C.SIDE_FLOW / 3600.0
    write("skyguard.rou.xml", f"""<routes>
  <vType id="car" accel="2.6" decel="4.5" emergencyDecel="9.0" sigma="0.3"
         length="{C.VEH_LENGTH}" width="{C.VEH_WIDTH}" minGap="2.5"
         speedFactor="normc(1,0.08,0.85,1.15)" color="200,200,200"/>
  <!-- minor-road drivers brake earlier / more gently when they have to yield -->
  <vType id="minor" accel="2.6" decel="2.5" emergencyDecel="9.0" sigma="0.3"
         length="{C.VEH_LENGTH}" width="{C.VEH_WIDTH}" minGap="2.5"
         speedFactor="normc(1,0.08,0.85,1.15)" color="120,200,255"/>
  <!-- injected critical-encounter vehicles: exact speed, no dawdling.
       The violator ignores the 20 km/h blind-junction zone (speedFactor) and keeps 40 km/h. -->
  <vType id="crit_main" accel="2.6" decel="4.5" emergencyDecel="9.0" sigma="0"
         length="{C.VEH_LENGTH}" width="{C.VEH_WIDTH}" minGap="2.5" speedFactor="1" color="230,230,230"/>
  <vType id="crit_viol" accel="2.6" decel="4.5" emergencyDecel="9.0" sigma="0"
         length="{C.VEH_LENGTH}" width="{C.VEH_WIDTH}" minGap="2.5" speedFactor="{C.SIDE_SPEED / C.SLOW_ZONE_SPEED:.3f}" maxSpeed="{C.SIDE_SPEED}" color="255,0,255"/>
  <route id="WE" edges="W2C C2E"/>
  <route id="EW" edges="E2C C2W"/>
  <route id="NS" edges="N2Nm N2C C2S"/>
  <route id="SN" edges="S2Sm S2C C2N"/>
  <flow id="we" route="WE" type="car" begin="0" end="{sim_end}" probability="{pm:.4f}" departSpeed="max" color="230,230,230"/>
  <flow id="ew" route="EW" type="car" begin="0" end="{sim_end}" probability="{pm:.4f}" departSpeed="max" color="230,230,230"/>
  <flow id="ns" route="NS" type="minor" begin="0" end="{sim_end}" probability="{ps:.4f}" departSpeed="max" color="120,200,255"/>
  <flow id="sn" route="SN" type="minor" begin="0" end="{sim_end}" probability="{ps:.4f}" departSpeed="max" color="120,200,255"/>
</routes>
""")

    polys = []
    for i, (x0, y0, x1, y1) in enumerate(C.BUILDINGS):
        shape = f"{x0},{y0} {x1},{y0} {x1},{y1} {x0},{y1} {x0},{y0}"
        polys.append(f'  <poly id="building_{i}" type="building" color="110,110,120" '
                     f'fill="1" layer="-2" shape="{shape}"/>')
    write("skyguard.add.xml", "<additional>\n" + "\n".join(polys) + "\n</additional>\n")

    write("skyguard.sumocfg", """<configuration>
  <input>
    <net-file value="skyguard.net.xml"/>
    <route-files value="skyguard.rou.xml"/>
    <additional-files value="skyguard.add.xml"/>
  </input>
  <time>
    <step-length value="0.1"/>
  </time>
  <processing>
    <collision.action value="warn"/>
    <collision.check-junctions value="false"/>
    <time-to-teleport value="-1"/>
  </processing>
  <report>
    <no-step-log value="true"/>
    <no-warnings value="true"/>
  </report>
</configuration>
""")
    print("Scenario written to", OUT)


if __name__ == "__main__":
    build()
