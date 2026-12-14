# Wireless Power Guard

A coin or a key left on a wireless charger heats up in the magnetic field and can burn someone. This project watches
a charger's own sensors, spots the metal object, and cuts the power before it gets hot.

It has a physics simulator, a small PyTorch model, a FastAPI service, and a live React dashboard, for three sizes of
charger: a 15 W phone pad, a 2 kW kitchen appliance and an 11 kW EV pad.

> **Everything here is simulated.** No real charger was measured, and this is not a certified safety system.

![Dashboard: a metal object is placed on a 2 kW charger and the power is cut while the object is still at 26 °C](docs/dashboard.jpg)

## Results

Scored once on 6,000 simulated sessions the model had never seen. "Caught in time" means the alarm came before the
object reached 60 °C.

| Detector | Dangerous objects caught in time | Sessions with a false object alarm |
|---|---|---|
| Efficiency alarm | 6% | 0.7% |
| Power balance, using the output meter | 29% | 1.7% |
| Power balance, using the receiver current (best simple rule) | 57% | 1.1% |
| **Neural network (GRU)** | **87%** (814 of 940) | **1.5%** |

The targets were [written down before the test](docs/SPEC.md). Three were met and two were missed:

| Target | Result | |
|---|---|---|
| Catch at least 90% of dangerous objects | 86.6% (95% interval 84.3 to 88.6) | **Missed** |
| At most 2% false alarms | 1.5% | Met |
| Beat the best simple rule by 5 points | 29 points | Met |
| On unfamiliar chargers: catch 80%, at most 5% false alarms | 75.6%, with 11.1% false alarms | **Missed** |
| Under 10 ms per reading (99th percentile) | 1.0 ms | Met |

**By charger size:** it caught 99% on the phone pad, 95% on the appliance and 69% on the EV pad.

### Why it misses

- **Objects already on a big charger.** A coin takes a few watts out of 11,000. That is smaller than the normal
  calibration error of the power sensors. The model does well when it sees the loss *change*, so an object that was
  there from the first second is hard to see. On development data it caught 94% of EV objects that arrived
  mid-session and 22% of those present at the start. Real EV chargers add separate detection coils, partly for this.
- **Chargers unlike the training set.** With wider part tolerances and noisier sensors, false alarms rose from 1.5%
  to 11.1%. Each unit would need its own calibration before this could be trusted on hardware.
- **The other alarms add noise too.** Counting all four fault types, 4.8% of healthy sessions raised some alarm.

## How it works

```mermaid
flowchart LR
    S[Simulated charger] --> I
    H[Real charger over REST] --> I[FastAPI service]
    I --> F[Physics features] --> M[GRU in ONNX Runtime] --> A{Alarm rules}
    A -->|metal object| C[Cut power until a person resets it]
    A -->|other faults| W[Maintenance alert]
    I -->|WebSocket| D[React dashboard]
    A --> E[(SQLite events)]
```

1. **Simulator** (`physics.py`, `plant.py`). Solves the circuit of two tuned coils each second. Units differ in their
   parts, sensors have noise and fixed errors, coils warm up, and loads and parking positions vary.
2. **Features** (`features.py`). Compares the sensors with what the circuit equations predict, for example power that
   the coils cannot account for. Values are relative to the nameplate, so one model serves all three sizes.
3. **Model** (`model.py`, `train.py`). A 48-unit GRU that reads one second at a time and never looks ahead. It also
   recognises tuning drift, blocked cooling and a faulty power meter.
4. **Service** (`server.py`, `fleet.py`). The detector scores every reading, and a power cut stays on until a person
   resets it.

## Run it

```bash
docker build -t wpguard . && docker run -p 8000:8000 wpguard
```

Open <http://localhost:8000>, choose a fault and apply it. API docs are at `/docs`.

To send your own readings, register a device and post one reading per second:

```bash
curl -X POST localhost:8000/api/devices -H "Content-Type: application/json" -d '{"id": "bench-1", "charger": "pad-15w"}'
curl -X POST localhost:8000/api/devices/bench-1/readings -H "Content-Type: application/json" \
  -d '{"v1": 8, "i1": 1.8, "i2": 1.2, "p_in": 14, "p_out": 13, "t1": 30, "t2": 28, "t_amb": 21}'
```

Set `WPGUARD_API_KEY` to require an `X-API-Key` header on every change. The dashboard does not send one, so leave it
unset for the demo. `WPGUARD_DEMO=0` turns the simulated chargers off.

## Develop

```bash
uv sync && uv run pytest                          # Python 3.12
cd web && npm ci && npm run build                 # dashboard
uv run --group train python -m wpguard.train      # retrain: about 35 minutes on a laptop CPU
```

## Limits

- The circuit model is a steady-state approximation, and the charger values are plausible round numbers rather than
  measurements of any product. Real results would differ.
- The model was trained on 15-minute sessions, so the demo starts a new session after 15 minutes.
- Training and test data come from the same simulator. The "unfamiliar chargers" test is the better guide to what
  would happen outside it, and the model missed that target.
