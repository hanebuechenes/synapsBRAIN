import asyncio
import base64
import hashlib
import json
import os
import signal
import socket
import struct
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import urlparse

from storage import BrainStorage
from worker import BrainEngine
from track_planner import plan_track
from track_telemetry import ingest_telemetry_batch

WS_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"


def _ws_accept_key(sec_key: str) -> str:
    digest = hashlib.sha1((sec_key.strip() + WS_GUID).encode("ascii")).digest()
    return base64.b64encode(digest).decode("ascii")


async def _recv_ws_frame(reader: asyncio.StreamReader) -> tuple[int, bytes] | None:
    hdr = await reader.readexactly(2)
    b1, b2 = hdr[0], hdr[1]
    opcode = b1 & 0x0F
    masked = bool(b2 & 0x80)
    length = b2 & 0x7F

    if length == 126:
        ext = await reader.readexactly(2)
        length = struct.unpack("!H", ext)[0]
    elif length == 127:
        ext = await reader.readexactly(8)
        length = struct.unpack("!Q", ext)[0]

    mask_key = await reader.readexactly(4) if masked else b""
    payload = await reader.readexactly(length) if length > 0 else b""

    if masked:
        payload = bytes(payload[i] ^ mask_key[i % 4] for i in range(length))

    return opcode, payload


def _encode_ws_text(text: str) -> bytes:
    data = text.encode("utf-8")
    n = len(data)
    if n < 126:
        header = bytes([0x81, n])
    elif n < 65536:
        header = bytes([0x81, 126]) + struct.pack("!H", n)
    else:
        header = bytes([0x81, 127]) + struct.pack("!Q", n)
    return header + data


class BrainHub:
    def __init__(self, host: str = "0.0.0.0", port: int = 8765) -> None:
        self.host = host
        self.port = port
        self.storage = BrainStorage("/opt/synapsBrain/data/synaps_brain.db", max_db_mb=2048)
        saved_exp = self.storage.load_engine_experience()
        self.engine = BrainEngine(initial_engine_experience=saved_exp)
        self._last_exp_save_mono: float = 0.0
        self._clients: set[asyncio.StreamWriter] = set()
        self._clients_lock = asyncio.Lock()
        self.last_brain_state: dict[str, Any] = {}
        self.last_compaction: dict[str, Any] = {}
        self._stats_lock = threading.Lock()
        self._stats_refreshing = False
        self._stats_ts = 0.0
        self._cached_storage_stats: dict[str, Any] = {}
        self._stop_event = asyncio.Event()

    def get_cached_storage_stats(self, max_age: float = 5.0) -> dict[str, Any]:
        now = time.monotonic()
        with self._stats_lock:
            has_cache = bool(self._cached_storage_stats)
            fresh = has_cache and ((now - self._stats_ts) < max_age)
            snap = dict(self._cached_storage_stats)
            if fresh or self._stats_refreshing:
                return snap if has_cache else {"status": "warming"}
            self._stats_refreshing = True

        def _worker() -> None:
            try:
                stats = self.storage.stats()
                if isinstance(stats, dict):
                    with self._stats_lock:
                        self._cached_storage_stats = stats
                        self._stats_ts = time.monotonic()
            except Exception as exc:
                with self._stats_lock:
                    if not self._cached_storage_stats:
                        self._cached_storage_stats = {"error": str(exc)}
            finally:
                with self._stats_lock:
                    self._stats_refreshing = False

        t = threading.Thread(target=_worker, daemon=True, name="synaps-brain-stats")
        t.start()
        if has_cache:
            return snap
        t.join(timeout=0.35)
        with self._stats_lock:
            return dict(self._cached_storage_stats) if self._cached_storage_stats else {"status": "warming"}

    async def _send_one_ws(self, writer: asyncio.StreamWriter, raw: bytes) -> asyncio.StreamWriter | None:
        try:
            writer.write(raw)
            await writer.drain()
            return None
        except Exception:
            return writer

    async def broadcast(self, message: dict[str, Any]) -> None:
        async with self._clients_lock:
            if not self._clients:
                return
            clients = list(self._clients)
        raw = _encode_ws_text(json.dumps(message, separators=(",", ":")))
        results = await asyncio.gather(
            *(self._send_one_ws(w, raw) for w in clients),
            return_exceptions=True,
        )
        dead = [
            res for res in results
            if isinstance(res, asyncio.StreamWriter)
        ]
        if dead:
            async with self._clients_lock:
                for d in dead:
                    self._clients.discard(d)
                    try:
                        d.close()
                    except Exception:
                        pass

    async def handle_ws_client(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        peer = writer.get_extra_info("peername")
        try:
            req_line = await reader.readline()
            if not req_line:
                writer.close()
                return
            headers: dict[str, str] = {}
            while True:
                line = await reader.readline()
                if not line or line in {b"\r\n", b"\n"}:
                    break
                decoded = line.decode("utf-8", errors="replace").strip()
                if ":" in decoded:
                    k, v = decoded.split(":", 1)
                    headers[k.strip().lower()] = v.strip()

            sec_key = headers.get("sec-websocket-key")
            if not sec_key:
                writer.write(b"HTTP/1.1 400 Bad Request\r\nContent-Length: 11\r\n\r\nBad Request")
                await writer.drain()
                writer.close()
                return

            accept = _ws_accept_key(sec_key)
            resp = (
                "HTTP/1.1 101 Switching Protocols\r\n"
                "Upgrade: websocket\r\n"
                "Connection: Upgrade\r\n"
                f"Sec-WebSocket-Accept: {accept}\r\n\r\n"
            )
            writer.write(resp.encode("ascii"))
            await writer.drain()

            async with self._clients_lock:
                self._clients.add(writer)

            welcome = {
                "type": "hello",
                "component": "synapsBrain",
                "ts": time.time(),
                "goal_profile": self.engine.goal_profile,
                "mode": self.engine.mode,
            }
            writer.write(_encode_ws_text(json.dumps(welcome)))
            await writer.drain()

            while not self._stop_event.is_set():
                try:
                    frame = await asyncio.wait_for(_recv_ws_frame(reader), timeout=5.0)
                except asyncio.TimeoutError:
                    continue
                if frame is None:
                    break
                opcode, payload = frame
                if opcode == 0x8:  # Close
                    break
                if opcode == 0x9:  # Ping -> Pong
                    writer.write(bytes([0x8A, len(payload)]) + payload)
                    await writer.drain()
                    continue
                if opcode == 0x1:  # Text JSON
                    msg = json.loads(payload.decode("utf-8"))
                    await self._handle_message(msg, writer)

        except (asyncio.IncompleteReadError, ConnectionResetError, BrokenPipeError):
            pass
        except Exception as exc:
            print(f"[synapsBrain] WS-Fehler von {peer}: {exc}", flush=True)
        finally:
            async with self._clients_lock:
                self._clients.discard(writer)
            try:
                writer.close()
                await writer.wait_closed()
            except Exception:
                pass

    async def _handle_message(self, msg: dict[str, Any], sender: asyncio.StreamWriter) -> None:
        mtype = msg.get("type")
        ts = float(msg.get("ts") or time.time())

        if mtype == "telemetry":
            audio_out = msg.get("audio_out") or {}
            wp = msg.get("weights_and_params") or {}
            goal = str(wp.get("goal_profile") or self.engine.goal_profile)
            out = await asyncio.to_thread(self.engine.evaluate_telemetry, msg)
            now_m = time.monotonic()
            if (now_m - self._last_exp_save_mono) >= 5.0:
                self._last_exp_save_mono = now_m
                exp_snap = self.engine.get_engine_experience_snapshot()
                if exp_snap:
                    await asyncio.to_thread(self.storage.save_engine_experience, exp_snap)

            await asyncio.to_thread(
                self.storage.record_telemetry,
                ts,
                audio_out,
                goal,
                out["relevance"],
                msg,
            )
            self.last_brain_state = out["brain_state"]

            if out["control"] is not None:
                await asyncio.to_thread(
                    self.storage.record_decision,
                    ts,
                    goal,
                    out["novelty"],
                    out["stability"],
                    out["reward"],
                    out["control"],
                )
                await self.broadcast(out["control"])

            await self.broadcast(out["brain_state"])

        elif mtype == "control":
            if "goal_profile" in msg:
                self.engine.set_goal(str(msg["goal_profile"]))
            if "mode" in msg:
                self.engine.set_mode(str(msg["mode"]))
            await self.broadcast(msg)

        elif mtype in {"hello", "capabilities"}:
            ack = {"type": "ack", "received_type": mtype, "ts": time.time()}
            sender.write(_encode_ws_text(json.dumps(ack)))
            await sender.drain()

    async def maintenance_loop(self) -> None:
        while not self._stop_event.is_set():
            await asyncio.sleep(30.0)
            try:
                res = await asyncio.to_thread(self.storage.enforce_storage_budget)
                self.last_compaction = res
            except Exception as exc:
                print(f"[synapsBrain] Retention-Fehler: {exc}", flush=True)

    def start_http_admin(self) -> ThreadingHTTPServer:
        hub = self

        class AdminHandler(BaseHTTPRequestHandler):
            def _send_json(self, code: int, data: dict[str, Any]) -> None:
                body = json.dumps(data, indent=2).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                try:
                    self.wfile.write(body)
                except (BrokenPipeError, ConnectionResetError):
                    pass

            def do_GET(self) -> None:
                path = urlparse(self.path).path
                if path == "/api/status":
                    self._send_json(
                        200,
                        {
                            "service": "synapsBrain",
                            "goal_profile": hub.engine.goal_profile,
                            "mode": hub.engine.mode,
                            "workers": hub.engine.workers,
                            "last_brain_state": hub.last_brain_state,
                            "last_compaction": hub.last_compaction,
                            "storage": hub.get_cached_storage_stats(),
                        },
                    )
                else:
                    self._send_json(404, {"error": "not found"})

            def do_POST(self) -> None:
                path = urlparse(self.path).path
                length = int(self.headers.get("Content-Length", "0") or "0")
                raw = self.rfile.read(length) if length > 0 else b"{}"
                data = json.loads(raw.decode("utf-8") or "{}")

                if path == "/api/goal":
                    profile = hub.engine.set_goal(str(data.get("goal_profile", "")))
                    self._send_json(200, {"goal_profile": profile})
                elif path == "/api/mode":
                    mode = hub.engine.set_mode(str(data.get("mode", "")))
                    self._send_json(200, {"mode": mode})
                elif path == "/api/event":
                    ev = hub.engine.trigger_event(
                        str(data.get("type", "shift")),
                        float(data.get("intensity", 0.75) or 0.75),
                    )
                    self._send_json(200, {"last_event": ev})
                elif path == "/v1/telemetry/batch":
                    status_code, out = ingest_telemetry_batch(data)
                    self._send_json(status_code, out)
                elif path == "/api/track/bundle/pin":
                    payload_obj = data if isinstance(data, dict) else {}
                    bid = str(payload_obj.get("bundle_id") or "").strip()
                    reason = str(payload_obj.get("reason") or "accepted_in_synapsTRACK").strip()
                    if not bid or not bid.startswith("bnd_"):
                        self._send_json(400, {"status": "error", "error": "invalid bundle_id"})
                        return
                    now = time.time()
                    db_file = getattr(hub, "db_path", None) or "/opt/synapsBrain/data/synaps_brain.db"
                    import sqlite3 as _sqlite3
                    conn = _sqlite3.connect(str(db_file), timeout=15.0)
                    try:
                        conn.execute(
                            "CREATE TABLE IF NOT EXISTS pinned_bundles ("
                            "bundle_id TEXT PRIMARY KEY, reason TEXT DEFAULT '', pinned_at REAL DEFAULT 0)"
                        )
                        conn.execute(
                            "INSERT OR REPLACE INTO pinned_bundles (bundle_id, reason, pinned_at) VALUES (?, ?, ?)",
                            (bid, reason, now),
                        )
                        try:
                            conn.execute(
                                "INSERT INTO brain_decisions (ts, goal_profile, novelty, stability, reward, control_json) "
                                "VALUES (?, ?, ?, ?, ?, ?)",
                                (
                                    now,
                                    str(payload_obj.get("goal_profile") or "balanced"),
                                    0.0,
                                    1.0,
                                    1.0,
                                    json.dumps({"event": "bundle_accepted", "bundle_id": bid, "reason": reason}),
                                ),
                            )
                        except _sqlite3.Error:
                            pass
                        conn.commit()
                    finally:
                        conn.close()
                    self._send_json(200, {"status": "ok", "pinned": bid, "reason": reason})
                    return
                elif path == "/api/track/plan":
                    status_code, out = plan_track(data, default_goal_profile=hub.engine.goal_profile)
                    if status_code == 200 and out.get("status") == "ok":
                        try:
                            hub.storage.record_decision(
                                ts=time.time(),
                                goal_profile=out.get("brain_meta", {}).get("goal_profile", hub.engine.goal_profile),
                                novelty=0.5,
                                stability=0.7,
                                reward=0.0,
                                control_msg={
                                    "source": "synapsTRACK",
                                    "request_id": out.get("request_id"),
                                    "seed": out.get("seed_used"),
                                    "decision_id": out.get("brain_meta", {}).get("decision_id"),
                                },
                            )
                        except Exception:
                            pass
                    self._send_json(status_code, out)
                else:
                    self._send_json(404, {"error": "not found"})

            def log_message(self, format: str, *args: Any) -> None:
                return

        server = ThreadingHTTPServer((self.host, self.port + 1), AdminHandler)
        t = threading.Thread(target=server.serve_forever, daemon=True, name="synaps-brain-http")
        t.start()
        return server

    async def run(self) -> None:
        http_srv = self.start_http_admin()
        server = await asyncio.start_server(self.handle_ws_client, self.host, self.port)
        maint_task = asyncio.create_task(self.maintenance_loop())
        print(
            f"[synapsBrain] Läuft auf WS {self.host}:{self.port} und HTTP {self.host}:{self.port + 1} "
            f"(Workers: {self.engine.workers})",
            flush=True,
        )
        try:
            await self._stop_event.wait()
        finally:
            maint_task.cancel()
            server.close()
            await server.wait_closed()
            http_srv.shutdown()
            http_srv.server_close()
            self.engine.close()
            self.storage.close()


def main() -> None:
    host = os.environ.get("SYNAPS_BRAIN_HOST", "127.0.0.1")
    port = int(os.environ.get("SYNAPS_BRAIN_PORT", "8765"))
    hub = BrainHub(host=host, port=port)

    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)

    def _shutdown(*_: Any) -> None:
        loop.call_soon_threadsafe(hub._stop_event.set)

    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, _shutdown)

    try:
        loop.run_until_complete(hub.run())
    finally:
        loop.close()


if __name__ == "__main__":
    main()
