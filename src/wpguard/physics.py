"""Steady-state circuit model of a series-series compensated inductive charger.

First-harmonic approximation. The transmitter and receiver coils are coupled by M = k*sqrt(L1*L2) and
each is tuned by a series capacitor. A metal object near the transmitter is a third, shorted coil: it
reflects a resistance into the transmitter (which is the power that heats it) and lowers its inductance.

All quantities are SI and RMS. Functions are vectorised over numpy arrays.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

Array = NDArray[Any]


@dataclass(frozen=True)
class Charger:
    """Nameplate design of one charger class."""

    name: str
    power_w: float  # rated output power
    freq_hz: float
    l1: float
    l2: float
    q1: float  # coil quality factor at the operating frequency
    q2: float
    k: float  # coupling at perfect alignment
    v_out: float  # regulated output voltage
    r_th1: float  # coil-to-ambient thermal resistance, K/W
    r_th2: float
    tau_s: float  # coil thermal time constant


# Three scales, from a phone pad to an EV pad. Values are plausible round numbers, not a product's.
CHARGERS: dict[str, Charger] = {
    "pad-15w": Charger("pad-15w", 15.0, 140e3, 24e-6, 24e-6, 120, 90, 0.45, 15.0, 60.0, 60.0, 240.0),
    "appliance-2kw": Charger("appliance-2kw", 2.0e3, 100e3, 90e-6, 90e-6, 260, 260, 0.30, 320.0, 0.9, 0.9, 420.0),
    "ev-11kw": Charger("ev-11kw", 11.0e3, 85e3, 110e-6, 110e-6, 380, 380, 0.22, 400.0, 0.28, 0.28, 900.0),
}


@dataclass
class Operating:
    """What the charger's own sensors could see, plus the hidden power going into a foreign object."""

    v1: Array
    i1: Array
    i2: Array
    p_in: Array
    p_out: Array
    p_coil1: Array
    p_coil2: Array
    p_object: Array


def solve(
    c: Charger,
    p_target: Array,
    k: Array,
    *,
    r1_scale: Array | float = 1.0,
    r2_scale: Array | float = 1.0,
    c1_scale: Array | float = 1.0,
    object_loss: Array | float = 0.0,
    i1_limit: float = 2.2,
) -> Operating:
    """Solve the circuit with the transmitter voltage controlled to deliver `p_target`.

    `object_loss` is the resistance reflected by a metal object, in units of the healthy coil resistance.
    `i1_limit` caps the transmitter current at a multiple of its rated value, as a real inverter would.
    """
    w = 2 * np.pi * c.freq_hz
    r1 = w * c.l1 / c.q1 * np.asarray(r1_scale, dtype=float)
    r2 = w * c.l2 / c.q2 * np.asarray(r2_scale, dtype=float)
    r_obj = w * c.l1 / c.q1 * np.asarray(object_loss, dtype=float)
    # Eddy currents in the object oppose the field, so the inductance drops a little as the loss grows.
    l1 = c.l1 * (1 - 0.002 * np.asarray(object_loss, dtype=float))
    c1 = 1 / (w**2 * c.l1) * np.asarray(c1_scale, dtype=float)
    m = np.asarray(k, dtype=float) * np.sqrt(c.l1 * c.l2)

    r_load = 8 / np.pi**2 * c.v_out**2 / np.maximum(p_target, 1e-9)
    z2 = r2 + r_load  # the receiver is tuned exactly, so only resistance is left
    z1 = r1 + r_obj + 1j * (w * l1 - 1 / (w * c1)) + (w * m) ** 2 / z2

    # The circuit is linear, so solve for 1 V and scale to the voltage that gives the target power.
    i1_unit = 1 / z1
    i2_unit = np.abs(w * m * i1_unit / z2)
    v1 = np.sqrt(np.asarray(p_target, dtype=float) / (i2_unit**2 * r_load))
    i1 = v1 * np.abs(i1_unit)
    limit = i1_limit * rated_i1(c)
    scale = np.minimum(1.0, limit / np.maximum(i1, 1e-12))
    v1, i1 = v1 * scale, i1 * scale
    i2 = v1 * i2_unit

    return Operating(
        v1=v1,
        i1=i1,
        i2=i2,
        p_in=np.real(v1 * np.conj(v1 * i1_unit)),
        p_out=i2**2 * r_load,
        p_coil1=i1**2 * r1,
        p_coil2=i2**2 * r2,
        p_object=i1**2 * r_obj,
    )


def rated_i1(c: Charger) -> float:
    """Transmitter current at rated power and perfect alignment."""
    w = 2 * np.pi * c.freq_hz
    r_load = 8 / np.pi**2 * c.v_out**2 / c.power_w
    r2 = w * c.l2 / c.q2
    i2 = np.sqrt(c.power_w / r_load)
    return float(i2 * (r2 + r_load) / (w * c.k * np.sqrt(c.l1 * c.l2)))
