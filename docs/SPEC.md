# Test plan, frozen before the test data was generated

**Job:** notice a metal object on a wireless charger before it gets hot enough to burn someone (60 C), without
stopping healthy charging sessions.

**Everything is simulated.** No real charger was measured. The simulator and its limits are in the README.

## Data

| Split | Seed | World | Sessions per charger |
|---|---|---|---|
| Train | 101 | standard | 4,000 |
| Dev (thresholds, all choices) | 201 | standard | 1,500 |
| Test | 901 | standard | 2,000 |
| Shifted test | 902 | shifted: wider part tolerances, noisier sensors, 0-40 C, worse parking | 2,000 |

Test seeds are used once, by `score.py`, after the model, thresholds and this file are committed.

## Detectors compared

1. **Efficiency alarm:** one threshold on efficiency.
2. **Power balance (meter):** one threshold on power in, minus metered power out, minus the expected coil losses.
   Real chargers commonly use this idea.
3. **Power balance (current):** the same, with power out worked out from the receiver current. **The one to beat.**
4. **GRU:** a small neural network over the same physics features.

Each gets one threshold per charger, set on dev so at most 1% of sessions without an object ever alarm.

## Targets

Scored on sessions pooled over the three chargers.

- **T1** The GRU catches at least 90% of dangerous objects before they reach 60 C (standard test).
- **T2** Its false-alarm rate is at most 2% of sessions without an object (standard test).
- **T3** It catches at least 5 percentage points more dangerous objects than the best simple alarm (standard test).
- **T4** On the shifted test it still catches at least 80%, with at most 5% false alarms.
- **T5** The live service handles a reading (features, model, alarm rules) in under 10 ms at the 99th percentile.

Missed targets are reported as missed.

## Change made after seeing dev results, before any test data existed

Detector 3 was added. On dev, detector 2 caught almost nothing on the two large chargers, because a faulty output
meter looks like a metal object and forces its threshold up. Beating it would have proved little. Detector 3 is the
strongest simple rule I found, and T3 now uses it, which makes T3 harder. Nothing else changed.

On dev the GRU catches 88% of dangerous objects pooled, so T1 (90%) may well be missed. The target stays.
