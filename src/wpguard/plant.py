"""Time-stepping simulator: charger units with manufacturing spread, warming coils, faults and noisy sensors.

`Plant` advances a batch of units by one second. Training data uses thousands of units at once and the live
demo uses one, so both run exactly the same code.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from wpguard.physics import CHARGERS, Array, Charger, rated_i1, solve

FAULTS = ("normal", "foreign_object", "detuning", "cooling_fault", "meter_fault")
COPPER_TEMPCO = 0.00393  # resistance rise per kelvin
# Range of loss in a metal object, in units of the transmitter coil's own loss.
OBJECT_LOSS = {"pad-15w": (0.3, 8.0), "appliance-2kw": (0.04, 1.0), "ev-11kw": (0.02, 0.6)}
SENSORS = ("v1", "i1", "i2", "p_in", "p_out", "t1", "t2", "t_amb")


@dataclass(frozen=True)
class World:
    """How much real units differ from the nameplate. The shifted world is used only for testing."""

    name: str = "standard"
    tolerance: float = 0.03  # coil resistance spread
    cap_tolerance: float = 0.004
    gain_error: float = 0.002  # fixed calibration error of each electrical sensor
    noise: float = 0.003
    ambient: tuple[float, float] = (10.0, 30.0)
    k_rel: tuple[float, float] = (0.65, 1.0)


STANDARD = World()
SHIFTED = World("shifted", 0.05, 0.006, 0.003, 0.0045, (0.0, 40.0), (0.55, 1.0))


class Plant:
    """A batch of `n` units of one charger class."""

    def __init__(self, charger: Charger, n: int, rng: np.random.Generator, world: World = STANDARD) -> None:
        self.c, self.n, self.rng, self.world = charger, n, rng, world
        self.r1_unit = rng.normal(1, world.tolerance, n)
        self.r2_unit = rng.normal(1, world.tolerance, n)
        self.c1_unit = rng.normal(1, world.cap_tolerance, n)
        self.rth_unit = rng.normal(1, 0.08, n)
        self.gain = {s: rng.normal(1, world.gain_error, n) for s in SENSORS[:5]}
        self.offset = {s: rng.normal(0, 0.7, n) for s in SENSORS[5:]}
        self.t1 = np.full(n, np.nan)
        self.t2 = np.full(n, np.nan)
        self.t_obj = np.full(n, np.nan)
        # Coins, keys, tools and foil: how quickly each heats and how well it sheds heat.
        small = charger.power_w < 100
        self.obj_rth = rng.uniform(36, 84, n) if small else rng.uniform(3, 8, n)
        self.obj_cap = rng.uniform(1.3, 6.7, n) if small else rng.uniform(25, 120, n)

    def step(
        self,
        load: Array,
        k_rel: Array,
        t_amb: Array,
        *,
        object_loss: Array | float = 0.0,
        detune: Array | float = 0.0,
        cooling: Array | float = 1.0,
        meter: Array | float = 1.0,
        powered: Array | float = 1.0,
        dt: float = 1.0,
    ) -> tuple[dict[str, Array], Array]:
        """Advance one step. Returns the sensor readings and the true object temperature (hidden from them)."""
        c = self.c
        fresh = np.isnan(self.t1)
        for name in ("t1", "t2", "t_obj"):
            setattr(self, name, np.where(fresh, t_amb, getattr(self, name)))

        hot1 = 1 + COPPER_TEMPCO * (self.t1 - 25)
        hot2 = 1 + COPPER_TEMPCO * (self.t2 - 25)
        on = np.asarray(powered, dtype=float)
        op = solve(
            c,
            np.maximum(load, 0.02) * c.power_w,
            k_rel * c.k,
            r1_scale=self.r1_unit * hot1,
            r2_scale=self.r2_unit * hot2,
            c1_scale=self.c1_unit * (1 + np.asarray(detune)),
            object_loss=object_loss,
        )
        rth = self.rth_unit * np.asarray(cooling, dtype=float)
        a1 = -np.expm1(-dt / (c.tau_s * np.asarray(cooling, dtype=float)))
        self.t1 = self.t1 + a1 * (t_amb + on * op.p_coil1 * c.r_th1 * rth - self.t1)
        self.t2 = self.t2 + a1 * (t_amb + on * op.p_coil2 * c.r_th2 * rth - self.t2)
        a_obj = -np.expm1(-dt / (self.obj_rth * self.obj_cap))
        self.t_obj = self.t_obj + a_obj * (t_amb + on * op.p_object * self.obj_rth - self.t_obj)

        truth = {
            "v1": on * op.v1,
            "i1": on * op.i1,
            "i2": on * op.i2,
            "p_in": on * op.p_in,
            "p_out": on * op.p_out * np.asarray(meter, dtype=float),
            "t1": self.t1,
            "t2": self.t2,
            "t_amb": np.asarray(t_amb, dtype=float),
        }
        read: dict[str, Array] = {}
        for s in SENSORS[:5]:
            read[s] = truth[s] * self.gain[s] * (1 + self.rng.normal(0, self.world.noise, self.n))
        for s in SENSORS[5:]:
            read[s] = truth[s] + self.offset[s] + self.rng.normal(0, 0.25, self.n)
        return read, self.t_obj.copy()


@dataclass
class Sessions:
    """Simulated charging sessions. Arrays are [session, second]."""

    charger: str
    readings: Array  # [session, second, sensor] in SENSORS order
    fault: Array  # index into FAULTS, one per session
    onset: Array  # second at which the fault starts
    t_obj: Array  # true object temperature if nothing intervenes
    nuisance: Array  # 1 if a harmless mid-session bump changes the alignment


def simulate(
    charger: str, n: int, seed: int, world: World = STANDARD, seconds: int = 900, p_normal: float = 0.4
) -> Sessions:
    """Simulate `n` sessions. Faults other than normal are equally likely, except objects (twice as likely)."""
    rng = np.random.default_rng([seed, sorted(CHARGERS).index(charger)])
    c = CHARGERS[charger]
    plant = Plant(c, n, rng, world)
    rest = (1 - p_normal) / 5
    fault = rng.choice(len(FAULTS), n, p=[p_normal, 2 * rest, rest, rest, rest])
    onset = np.where(rng.random(n) < 0.3, 0, rng.integers(60, 600, n))
    t = np.arange(seconds)[:, None]

    # Load: constant, stepped, or tapering at the end of a battery charge.
    shape = rng.integers(0, 3, n)
    base = rng.uniform(0.5, 1.0, n)
    stepped = np.where(t < rng.integers(100, 700, n), 1.0, rng.uniform(0.45, 1.0, n))
    taper = np.exp(-np.maximum(0, t - rng.integers(200, 700, n)) / rng.uniform(300, 900, n))
    load = base * np.choose(shape, [np.ones_like(taper), stepped, taper])
    load = load * (1 + 0.01 * np.sin(2 * np.pi * t / rng.uniform(40, 200, n)))

    # Alignment: fixed by how the user parked, sometimes bumped part-way. A bump is harmless.
    k0 = rng.uniform(*world.k_rel, n)
    nuisance = (rng.random(n) < 0.35).astype(float)
    bump_to = np.clip(k0 * rng.uniform(0.75, 1.15, n), world.k_rel[0] * 0.9, 1.0)
    k_rel = np.where((t > rng.integers(60, 800, n)) & (nuisance > 0), bump_to, k0)
    amb = rng.uniform(*world.ambient, n) + rng.normal(0, 1.5, n) * t / seconds

    low, high = OBJECT_LOSS[charger]
    obj = np.exp(rng.uniform(math.log(low), math.log(high), n))
    detune = rng.uniform(0.02, 0.06, n) * rng.choice([-1, 1], n)
    cooling = rng.uniform(1.6, 3.5, n)
    meter = 1 - rng.uniform(0.015, 0.06, n)

    out = np.empty((n, seconds, len(SENSORS)), dtype=np.float32)
    t_obj = np.empty((n, seconds), dtype=np.float32)
    for s in range(seconds):
        active = s >= onset
        ramp = np.clip((s - onset) / 120, 0, 1)  # electrical parts drift in over two minutes
        read, hot = plant.step(
            load[s],
            k_rel[s],
            amb[s],
            object_loss=np.where((fault == 1) & active, obj, 0.0),
            detune=np.where(fault == 2, detune * ramp, 0.0),
            cooling=np.where((fault == 3) & active, cooling, 1.0),
            meter=np.where(fault == 4, 1 - (1 - meter) * ramp, 1.0),
        )
        out[:, s] = np.stack([read[name] for name in SENSORS], axis=1)
        t_obj[:, s] = np.where(fault == 1, hot, amb[s])
    return Sessions(charger, out, fault, onset, t_obj, nuisance)


def nominal_scale(c: Charger) -> dict[str, float]:
    """Nameplate values used to make readings unit-free."""
    op = solve(c, np.array([c.power_w]), np.array([c.k]))
    return {"v1": float(op.v1[0]), "i1": rated_i1(c), "i2": float(op.i2[0]), "p": c.power_w}
