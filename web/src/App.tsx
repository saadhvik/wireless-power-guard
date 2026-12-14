import { useState } from "react";
import { clock, LineChart } from "./LineChart";
import { type Device, type Fault, FAULT_LABEL } from "./types";
import { post, useFleet } from "./useFleet";

const watts = (w: number) => (w >= 1000 ? `${(w / 1000).toFixed(1)} kW` : `${w.toFixed(1)} W`);
const CHARGER_NAME: Record<string, string> = {
  "pad-15w": "Phone pad, 15 W",
  "appliance-2kw": "Appliance, 2 kW",
  "ev-11kw": "EV charger, 11 kW",
};

function Status({ device }: { device: Device }) {
  const worst = device.power_cut ? "cut" : device.active.length ? "warn" : "ok";
  const text = device.power_cut
    ? "Power cut"
    : device.active.length
      ? device.active.map((f) => FAULT_LABEL[f]).join(", ")
      : "Charging";
  return (
    <span className={`status ${worst}`}>
      <span aria-hidden>{{ cut: "✕", warn: "!", ok: "✓" }[worst]}</span>
      {text}
    </span>
  );
}

export function App() {
  const [picked, setPicked] = useState<string | null>(null);
  const [fault, setFault] = useState<Fault>("foreign_object");
  const [size, setSize] = useState(0.6);
  const [error, setError] = useState<string | null>(null);
  const [first, setFirst] = useState<string | null>(null);
  const selected = picked ?? first;
  const { devices, events, history, online } = useFleet(selected);
  if (!first && devices[0]) setFirst(devices[0].id);
  const device = devices.find((d) => d.id === selected);
  const send = async (path: string, body?: unknown) => setError(await post(`/api/devices/${selected}/${path}`, body));

  return (
    <main>
      <header>
        <div>
          <h1>Wireless Power Guard</h1>
          <p>Simulated chargers, running faster than real time. No hardware is connected.</p>
        </div>
        <span className={online ? "live" : "live off"}>{online ? "Live" : "Reconnecting…"}</span>
      </header>

      <nav aria-label="Chargers">
        {devices.map((d) => (
          <button key={d.id} aria-pressed={d.id === selected} onClick={() => setPicked(d.id)}>
            <strong>{d.id}</strong>
            <Status device={d} />
            <span className="muted">{d.latest ? watts(d.latest.p_out) : "No data"}</span>
          </button>
        ))}
      </nav>

      {device ? (
        <div className="detail">
          <section aria-label="Readings">
            <div className="title">
              <h2>{device.id}</h2>
              <span className="muted">
                {CHARGER_NAME[device.charger]} · session {device.session}
              </span>
              <Status device={device} />
            </div>
            <LineChart
              title="Metal object score"
              unit="0 to 1"
              points={history}
              domain={[0, 1]}
              series={[{ name: "Score", color: "var(--series-1)", value: (p) => p.object_prob }]}
              limit={{ value: device.thresholds.foreign_object ?? 1, label: "cuts power above this" }}
              format={(v) => v.toFixed(2)}
            />
            <LineChart
              title="Temperature"
              unit="°C"
              points={history}
              domain={[15, 70]}
              series={[
                { name: "Coil", color: "var(--series-1)", value: (p) => p.t1 },
                { name: "Object (simulator only)", color: "var(--series-2)", value: (p) => p.object_temp },
              ]}
              limit={{ value: 60, label: "60 °C can burn skin" }}
              format={(v) => v.toFixed(0)}
            />
            <LineChart
              title="Efficiency"
              unit="%"
              points={history}
              domain={[85, 100]}
              series={[
                { name: "Efficiency", color: "var(--series-1)", value: (p) => (p.efficiency === null ? null : p.efficiency * 100) },
              ]}
              format={(v) => v.toFixed(1)}
            />
          </section>

          <aside>
            <section>
              <h3>Try a fault</h3>
              <label>
                Fault
                <select value={fault} onChange={(e) => setFault(e.target.value as Fault)}>
                  {(Object.keys(FAULT_LABEL) as Fault[]).map((f) => (
                    <option key={f} value={f}>
                      {f === "normal" ? "None (remove fault)" : FAULT_LABEL[f]}
                    </option>
                  ))}
                </select>
              </label>
              <label>
                Severity
                <input type="range" min={0} max={1} step={0.05} value={size} onChange={(e) => setSize(+e.target.value)} />
              </label>
              <button className="primary" disabled={device.power_cut} onClick={() => send("fault", { fault, size })}>
                Apply to {device.id}
              </button>
              <button onClick={() => send("reset")}>{device.power_cut ? "Object removed, restart" : "New session"}</button>
              {error && <p role="alert">{error}</p>}
            </section>
            <section>
              <h3>Model view</h3>
              <table>
                <tbody>
                  {(Object.keys(FAULT_LABEL) as Fault[]).map((f) => (
                    <tr key={f}>
                      <th scope="row">{FAULT_LABEL[f]}</th>
                      <td><meter min={0} max={1} value={device.probs[f]} /></td>
                      <td>{(device.probs[f] * 100).toFixed(0)}%</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </section>
            <section>
              <h3>Recent alarms</h3>
              {events.length === 0 && <p className="muted">None yet. Apply a fault to see one.</p>}
              <ul>
                {events.slice(0, 8).map((e) => (
                  <li key={`${e.created}-${e.device_id}-${e.kind}`}>
                    <strong>{e.device_id}</strong> {FAULT_LABEL[e.kind]}
                    <span className="muted">
                      {" "}at {clock(e.second)}
                      {e.object_temp !== null && `, object at ${e.object_temp.toFixed(0)} °C`}
                    </span>
                  </li>
                ))}
              </ul>
            </section>
          </aside>
        </div>
      ) : (
        <p className="muted">Waiting for the first readings…</p>
      )}
    </main>
  );
}
