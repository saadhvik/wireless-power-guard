import { useEffect, useRef, useState } from "react";
import type { Device, GuardEvent, Point } from "./types";

type Message = { type: "devices"; devices: Device[] } | { type: "event"; event: GuardEvent };

/** Live fleet state: a WebSocket that reconnects, plus history loaded once per selected device. */
export function useFleet(selected: string | null) {
  const [devices, setDevices] = useState<Device[]>([]);
  const [events, setEvents] = useState<GuardEvent[]>([]);
  const [history, setHistory] = useState<Point[]>([]);
  const [online, setOnline] = useState(false);
  const selectedRef = useRef(selected);
  const sessionRef = useRef<number | null>(null);
  selectedRef.current = selected;

  useEffect(() => {
    let socket: WebSocket;
    let retry: number;
    let closed = false;
    const connect = () => {
      socket = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws`);
      socket.onopen = async () => {
        setOnline(true);
        const r = await fetch("/api/events");
        if (r.ok) setEvents(await r.json());
      };
      socket.onmessage = (m) => {
        const msg = JSON.parse(m.data) as Message;
        if (msg.type === "event") {
          setEvents((old) => [msg.event, ...old].slice(0, 50));
          return;
        }
        setDevices(msg.devices);
        const d = msg.devices.find((x) => x.id === selectedRef.current);
        const point = d?.latest;
        if (!d || !point) return;
        const fresh = sessionRef.current !== null && sessionRef.current !== d.session;
        sessionRef.current = d.session;
        setHistory((old) => {
          if (fresh) return [point];
          const last = old[old.length - 1];
          return last && point.second <= last.second ? old : [...old, point].slice(-900);
        });
      };
      socket.onclose = () => {
        setOnline(false);
        if (!closed) retry = window.setTimeout(connect, 1500);
      };
    };
    connect();
    return () => {
      closed = true;
      clearTimeout(retry);
      socket.close();
    };
  }, []);

  useEffect(() => {
    if (!selected) return;
    let stale = false;
    sessionRef.current = null;
    setHistory([]);
    fetch(`/api/devices/${selected}/history`)
      .then((r) => (r.ok ? r.json() : []))
      .then((h: Point[]) => !stale && setHistory(h));
    return () => {
      stale = true;
    };
  }, [selected]);

  return { devices, events, history, online };
}

export async function post(path: string, body?: unknown): Promise<string | null> {
  const r = await fetch(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: body ? JSON.stringify(body) : undefined,
  });
  if (r.ok) return null;
  const detail = (await r.json().catch(() => null))?.detail;
  return typeof detail === "string" ? detail : `Request failed (${r.status})`;
}
