"""FastAPI service: live readings over WebSocket, REST for devices and events, and the demo fleet."""

from __future__ import annotations

import asyncio
import contextlib
import os
import secrets
import time
from collections import deque
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Annotated, Any, Literal

import aiosqlite
from fastapi import Depends, FastAPI, Header, HTTPException, Request, WebSocket, WebSocketDisconnect, status
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

from wpguard.detector import Model
from wpguard.fleet import Device, Event, SimulatedCharger
from wpguard.physics import CHARGERS

ChargerName = Literal["pad-15w", "appliance-2kw", "ev-11kw"]
FaultName = Literal["normal", "foreign_object", "detuning", "cooling_fault", "meter_fault"]
WEB = Path(__file__).resolve().parents[2] / "web" / "dist"
MAX_DEVICES = 200
SCHEMA = """CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY, created REAL NOT NULL, device_id TEXT NOT NULL, session INTEGER NOT NULL,
    second INTEGER NOT NULL, kind TEXT NOT NULL, message TEXT NOT NULL, object_temp REAL)"""


class NewDevice(BaseModel):
    id: str = Field(pattern=r"^[a-z0-9][a-z0-9-]{0,39}$")
    charger: ChargerName


class Reading(BaseModel):
    """One second of sensor data: RMS volts and amps, watts, and degrees Celsius."""

    model_config = ConfigDict(allow_inf_nan=False, extra="forbid")
    v1: float = Field(ge=0, le=5000)
    i1: float = Field(ge=0, le=1000)
    i2: float = Field(ge=0, le=1000)
    p_in: float = Field(ge=-100, le=100_000)
    p_out: float = Field(ge=-100, le=100_000)
    t1: float = Field(ge=-60, le=400)
    t2: float = Field(ge=-60, le=400)
    t_amb: float = Field(ge=-60, le=100)


class Injection(BaseModel):
    fault: FaultName
    size: float = Field(default=0.5, ge=0, le=1)


class Hub:
    """Everything the running service holds."""

    def __init__(self, db: aiosqlite.Connection) -> None:
        self.db = db
        self.model = Model()
        self.devices: dict[str, Device] = {}
        self.sims: dict[str, SimulatedCharger] = {}
        self.clients: set[asyncio.Queue[dict[str, Any]]] = set()
        self.latency_ms: deque[float] = deque(maxlen=5000)

    def add(self, device_id: str, charger: str) -> Device:
        device = self.devices[device_id] = Device(device_id, charger, self.model)
        return device

    def get(self, device_id: str) -> Device:
        if device_id not in self.devices:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "No such device")
        return self.devices[device_id]

    async def record(self, events: list[Event]) -> None:
        for e in events:
            row = {"created": time.time(), **asdict(e)}
            await self.db.execute(
                "INSERT INTO events (created, device_id, session, second, kind, message, object_temp) "
                "VALUES (:created, :device_id, :session, :second, :kind, :message, :object_temp)",
                row,
            )
            self.publish({"type": "event", "event": row})
        if events:
            await self.db.commit()

    def publish(self, message: dict[str, Any]) -> None:
        for queue in self.clients:
            if queue.full():  # a slow browser loses old frames instead of slowing everyone down
                queue.get_nowait()
            queue.put_nowait(message)

    def publish_devices(self) -> None:
        self.publish({"type": "devices", "devices": [d.snapshot() for d in self.devices.values()]})

    async def run_demo(self, speed: float) -> None:
        while True:
            started = time.perf_counter()
            for sim in list(self.sims.values()):
                t0 = time.perf_counter()
                events = sim.tick()
                self.latency_ms.append((time.perf_counter() - t0) * 1000)
                await self.record(events)
            self.publish_devices()
            await asyncio.sleep(max(0.0, 1 / speed - (time.perf_counter() - started)))


async def get_hub(request: Request) -> Hub:
    hub: Hub = request.app.state.hub
    return hub


HubDep = Annotated[Hub, Depends(get_hub)]


def create_app(
    db_path: str = "wpguard.db", demo: bool = True, speed: float = 5.0, api_key: str | None = None
) -> FastAPI:
    """Build the app. With `api_key` set, every request that changes something must send it as X-API-Key."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        async with aiosqlite.connect(db_path) as db:
            await db.execute(SCHEMA)
            hub = app.state.hub = Hub(db)
            task = None
            if demo:
                for i, name in enumerate(c for c in CHARGERS for _ in range(2)):
                    device = hub.add(f"{name}-{i % 2 + 1}", name)
                    hub.sims[device.id] = SimulatedCharger(device, seed=1000 + i)
                task = asyncio.create_task(hub.run_demo(speed))
            yield
            if task:
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await task

    app = FastAPI(title="Wireless Power Guard", version="0.1.0", lifespan=lifespan)

    async def can_write(x_api_key: Annotated[str | None, Header()] = None) -> None:
        if api_key and not secrets.compare_digest((x_api_key or "").encode(), api_key.encode()):
            raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Missing or wrong X-API-Key")

    write = [Depends(can_write)]

    @app.get("/healthz")
    async def health(hub: HubDep) -> dict[str, Any]:
        ordered = sorted(hub.latency_ms)
        p99 = ordered[int(0.99 * (len(ordered) - 1))] if ordered else None
        return {
            "status": "ok",
            "devices": len(hub.devices),
            "clients": len(hub.clients),
            "reading_p99_ms": p99,
        }

    @app.get("/api/devices")
    async def devices(hub: HubDep) -> list[dict[str, Any]]:
        return [d.snapshot() for d in hub.devices.values()]

    @app.post("/api/devices", status_code=status.HTTP_201_CREATED, dependencies=write)
    async def register(body: NewDevice, hub: HubDep) -> dict[str, Any]:
        if body.id in hub.devices:
            raise HTTPException(status.HTTP_409_CONFLICT, "Device already registered")
        if len(hub.devices) >= MAX_DEVICES:
            raise HTTPException(status.HTTP_429_TOO_MANY_REQUESTS, "Device limit reached")
        return hub.add(body.id, body.charger).snapshot()

    @app.get("/api/devices/{device_id}/history")
    async def history(device_id: str, hub: HubDep) -> list[dict[str, Any]]:
        return list(hub.get(device_id).history)

    @app.post("/api/devices/{device_id}/readings", dependencies=write)
    async def ingest(device_id: str, body: Reading, hub: HubDep) -> dict[str, Any]:
        """Send one reading per second from real hardware. The reply says whether to cut the power."""
        device = hub.get(device_id)
        if device_id in hub.sims:
            raise HTTPException(status.HTTP_409_CONFLICT, "This device is simulated")
        t0 = time.perf_counter()
        events = device.ingest(body.model_dump())
        hub.latency_ms.append((time.perf_counter() - t0) * 1000)
        await hub.record(events)
        hub.publish_devices()
        return {"power_cut": device.power_cut, "active": sorted(device.active), "probs": device.probs}

    @app.post("/api/devices/{device_id}/fault", dependencies=write)
    async def inject(device_id: str, body: Injection, hub: HubDep) -> dict[str, Any]:
        """Demo only: put a fault on a simulated charger."""
        device = hub.get(device_id)
        if device_id not in hub.sims:
            raise HTTPException(status.HTTP_409_CONFLICT, "Faults can only be injected on simulated devices")
        if device.power_cut:
            raise HTTPException(status.HTTP_409_CONFLICT, "Power is cut; start a new session first")
        hub.sims[device_id].inject(body.fault, body.size)
        return device.snapshot()

    @app.post("/api/devices/{device_id}/reset", dependencies=write)
    async def reset(device_id: str, hub: HubDep) -> dict[str, Any]:
        """Start a new session. After a power cut, a person has to do this: power never returns by itself."""
        device = hub.get(device_id)
        device.new_session()
        if device_id in hub.sims:
            hub.sims[device_id].start()
        return device.snapshot()

    @app.get("/api/events")
    async def events(hub: HubDep, limit: int = 50) -> list[dict[str, Any]]:
        hub.db.row_factory = aiosqlite.Row
        async with hub.db.execute(
            "SELECT * FROM events ORDER BY id DESC LIMIT ?", (min(max(limit, 1), 500),)
        ) as cursor:
            return [dict(row) for row in await cursor.fetchall()]

    @app.websocket("/ws")
    async def live(ws: WebSocket) -> None:
        hub: Hub = app.state.hub
        await ws.accept()
        queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=50)
        hub.clients.add(queue)
        try:
            await ws.send_json({"type": "devices", "devices": [d.snapshot() for d in hub.devices.values()]})
            while True:
                await ws.send_json(await queue.get())
        except (WebSocketDisconnect, RuntimeError):
            pass
        finally:
            hub.clients.discard(queue)

    if WEB.exists():
        app.mount("/", StaticFiles(directory=WEB, html=True), name="web")
    return app


def from_env() -> FastAPI:
    """Factory for `uvicorn --factory wpguard.server:from_env`."""
    return create_app(
        db_path=os.environ.get("WPGUARD_DB", "wpguard.db"),
        demo=os.environ.get("WPGUARD_DEMO", "1") == "1",
        speed=float(os.environ.get("WPGUARD_SPEED", "5")),
        api_key=os.environ.get("WPGUARD_API_KEY") or None,
    )
