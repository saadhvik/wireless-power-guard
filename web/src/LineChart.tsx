import { useState } from "react";
import type { Point } from "./types";

export interface Series {
  name: string;
  color: string;
  value: (p: Point) => number | null;
}

interface Props {
  title: string;
  unit: string;
  points: Point[];
  series: Series[];
  domain: [number, number];
  limit?: { value: number; label: string };
  format: (v: number) => string;
}

const W = 640;
const H = 150;
const PAD = { left: 44, right: 12, top: 10, bottom: 22 };

export function clock(s: number): string {
  return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;
}

export function LineChart({ title, unit, points, series, domain, limit, format }: Props) {
  const [hover, setHover] = useState<number | null>(null);
  const values = points.flatMap((p) => series.map((s) => s.value(p))).filter((v): v is number => v !== null);
  const lo = Math.min(domain[0], ...values);
  const hi = Math.max(domain[1], ...values);
  const first = points[0]?.second ?? 0;
  const span = Math.max(120, (points[points.length - 1]?.second ?? 0) - first);
  const x = (s: number) => PAD.left + ((s - first) / span) * (W - PAD.left - PAD.right);
  const y = (v: number) => H - PAD.bottom - ((v - lo) / (hi - lo || 1)) * (H - PAD.top - PAD.bottom);
  const path = (s: Series) => {
    let pen = false;
    return points
      .map((p) => {
        const v = s.value(p);
        if (v === null) {
          pen = false;
          return "";
        }
        const cmd = pen ? "L" : "M";
        pen = true;
        return `${cmd}${x(p.second).toFixed(1)},${y(v).toFixed(1)}`;
      })
      .join("");
  };
  const at = hover === null ? undefined : points[Math.min(hover, points.length - 1)];

  return (
    <figure className="chart">
      <figcaption>
        <span>
          {title} <small>{unit}</small>
        </span>
        <span className="legend">
          {series.map((s) => {
            const v = at ? s.value(at) : null;
            if (series.length === 1 && !at) return null;
            return (
              <span key={s.name}>
                <i style={{ background: s.color }} />
                {s.name}
                {v !== null && <b> {format(v)}</b>}
              </span>
            );
          })}
          {at && <span>at {clock(at.second)}</span>}
        </span>
      </figcaption>
      <svg
        viewBox={`0 0 ${W} ${H}`}
        role="img"
        aria-label={`${title} over this session`}
        onPointerLeave={() => setHover(null)}
        onPointerMove={(e) => {
          const box = e.currentTarget.getBoundingClientRect();
          const s = first + (((e.clientX - box.left) / box.width) * W - PAD.left) / (W - PAD.left - PAD.right) * span;
          setHover(points.length ? Math.max(0, Math.min(points.length - 1, Math.round(s - first))) : null);
        }}
      >
        {[lo, (lo + hi) / 2, hi].map((v) => (
          <g key={v}>
            <line className="grid" x1={PAD.left} x2={W - PAD.right} y1={y(v)} y2={y(v)} />
            <text x={PAD.left - 6} y={y(v) + 4} textAnchor="end">{format(v)}</text>
          </g>
        ))}
        {[0, 0.5, 1].map((f) => (
          <text key={f} x={x(first + f * span)} y={H - 5} textAnchor={f === 0 ? "start" : f === 1 ? "end" : "middle"}>
            {clock(Math.round(first + f * span))}
          </text>
        ))}
        {limit && (
          <>
            <line className="limit" x1={PAD.left} x2={W - PAD.right} y1={y(limit.value)} y2={y(limit.value)} />
            <text className="limit-label" x={PAD.left + 4} y={y(limit.value) + (y(limit.value) < 24 ? 13 : -5)}>
              {limit.label}
            </text>
          </>
        )}
        {series.map((s) => (
          <path key={s.name} d={path(s)} fill="none" stroke={s.color} strokeWidth={2} strokeLinejoin="round" />
        ))}
        {at && <line className="cross" x1={x(at.second)} x2={x(at.second)} y1={PAD.top} y2={H - PAD.bottom} />}
      </svg>
    </figure>
  );
}
