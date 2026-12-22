"""Settings of the camera-outage experiment (V2)."""
from dataclasses import asdict, dataclass

POLICIES = ["Camera online", "No backup", "Patrol", "Hold 25 m", "Hold 55 m"]
HOLD_ALTITUDE = {3: 25.0, 4: 55.0}      # policy index -> altitude above B


@dataclass(frozen=True)
class OutageConfig:
    """Outage window [fail_s, repair_s). All times must be whole simulation steps."""
    fail_s: float = 12.0
    outage_s: float = 120.0
    end_s: float = 180.0
    dt_s: float = 0.2
    b_x: float = 200.0            # junction B on the x axis, junction A at 0
    roi_m: float = 35.0           # target area around B
    report_ttl_s: float = 0.6     # a report older than this no longer counts
    min_recovery_s: float = 10.0  # simulated time that must remain after the repair

    @property
    def repair_s(self):
        return self.fail_s + self.outage_s

    @property
    def steps(self):
        return round(self.end_s / self.dt_s)

    @property
    def fail_step(self):
        return round(self.fail_s / self.dt_s)

    @property
    def repair_step(self):
        return round(self.repair_s / self.dt_s)

    def time(self, step):
        return round(step * self.dt_s, 3)

    def problems(self):
        out = [f"{n} = {v} s is not a whole number of {self.dt_s} s steps"
               for n, v in (("failure", self.fail_s), ("outage length", self.outage_s), ("end", self.end_s))
               if abs(v / self.dt_s - round(v / self.dt_s)) > 1e-6]
        if self.fail_s < self.dt_s or self.outage_s <= 0:
            out.append("the outage must start after the first step and have a positive length")
        if self.end_s - self.repair_s < self.min_recovery_s:
            out.append(f"only {self.end_s - self.repair_s:g} s remain after the repair at {self.repair_s:g} s, "
                       f"{self.min_recovery_s:g} s are needed to see the drone leave")
        return out

    def to_dict(self):
        return {**asdict(self), "repair_s": self.repair_s}
