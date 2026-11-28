"""
ipc.py — Lightweight Unix domain socket control plane for live CLI actions.

Allows CLI tools (priority, kill, defer, delete, clear-queue, retry) to talk
directly to the running dispatcher without file-polling latency or races.
Falls back cleanly to the file-based requests/ directory when AF_UNIX sockets
are unavailable (for example when SCHEDULER_HOME exceeds the 108-byte sun_path
limit or resides on a filesystem that does not support Unix sockets).
"""

import json
import os
import socket
import time
from pathlib import Path

MAX_REQUEST_BYTES = 64 * 1024
CLIENT_READ_TIMEOUT = 2.0
UNIX_PATH_MAX_SAFE = 98


def send_response(conn: socket.socket | None, payload: dict) -> None:
    """Send a JSON response line to a connected IPC client and close it."""
    if conn is None:
        return
    try:
        data = (json.dumps(payload) + "\n").encode("utf-8")
        conn.setblocking(True)
        conn.settimeout(1.0)
        conn.sendall(data)
    except OSError:
        pass
    finally:
        try:
            conn.close()
        except OSError:
            pass


class IpcServer:
    """Non-blocking Unix domain socket server integrated into select()."""

    def __init__(self, socket_path: Path, log=None):
        self.socket_path = socket_path
        self.log = log
        self.sock: socket.socket | None = None
        self._readers: dict[socket.socket, tuple[bytearray, float]] = {}

    def start(self) -> bool:
        """Bind and listen on *socket_path*. Return False if AF_UNIX is unusable."""
        path_str = str(self.socket_path)
        if len(path_str.encode("utf-8")) >= UNIX_PATH_MAX_SAFE:
            if self.log:
                self.log.debug(
                    "IPC socket path too long (%d bytes); using file requests/ fallback.",
                    len(path_str.encode("utf-8")),
                )
            return False

        self.socket_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            self.socket_path.unlink(missing_ok=True)
        except OSError:
            pass

        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            sock.setblocking(False)
            old_umask = os.umask(0o177)
            try:
                sock.bind(path_str)
            finally:
                os.umask(old_umask)
            try:
                os.chmod(path_str, 0o600)
            except OSError:
                pass
            sock.listen(64)
            self.sock = sock
            return True
        except OSError as exc:
            try:
                sock.close()
            except OSError:
                pass
            if self.log:
                self.log.debug("IPC socket unavailable (%s); using file requests/ fallback.", exc)
            return False

    def select_fds(self) -> list[socket.socket]:
        """Return sockets to watch for readability in select()."""
        fds: list[socket.socket] = []
        if self.sock is not None:
            fds.append(self.sock)
        fds.extend(self._readers.keys())
        return fds

    def poll_requests(self) -> list[tuple[socket.socket, dict]]:
        """Accept new clients and return any complete JSON requests."""
        if self.sock is not None:
            while True:
                try:
                    conn, _ = self.sock.accept()
                except BlockingIOError:
                    break
                except OSError:
                    break
                conn.setblocking(False)
                self._readers[conn] = (bytearray(), time.monotonic() + CLIENT_READ_TIMEOUT)

        ready: list[tuple[socket.socket, dict]] = []
        now = time.monotonic()
        for conn in list(self._readers):
            buf, deadline = self._readers[conn]
            eof = False
            while True:
                try:
                    chunk = conn.recv(4096)
                except BlockingIOError:
                    break
                except OSError:
                    eof = True
                    break
                if not chunk:
                    eof = True
                    break
                buf.extend(chunk)
                if len(buf) > MAX_REQUEST_BYTES or b"\n" in buf:
                    break

            if len(buf) > MAX_REQUEST_BYTES:
                self._readers.pop(conn, None)
                send_response(conn, {"ok": False, "message": "IPC request too large"})
                continue

            if b"\n" in buf or (eof and buf):
                self._readers.pop(conn, None)
                line = bytes(buf).split(b"\n", 1)[0]
                try:
                    req = json.loads(line.decode("utf-8"))
                    if not isinstance(req, dict):
                        raise ValueError("IPC payload must be a JSON object")
                except Exception as exc:
                    send_response(conn, {"ok": False, "message": f"invalid IPC JSON: {exc}"})
                    continue
                ready.append((conn, req))
            elif eof or now >= deadline:
                self._readers.pop(conn, None)
                try:
                    conn.close()
                except OSError:
                    pass

        return ready

    def close(self) -> None:
        for conn in list(self._readers):
            try:
                conn.close()
            except OSError:
                pass
        self._readers.clear()
        if self.sock is not None:
            try:
                self.sock.close()
            except OSError:
                pass
            self.sock = None
        try:
            self.socket_path.unlink(missing_ok=True)
        except OSError:
            pass


def send_ipc_request(
    socket_path: Path,
    payload: dict,
    *,
    timeout: float = 15.0,
) -> tuple[str, dict | None]:
    """Send *payload* to *socket_path*.

    Returns ``(status, response)`` where *status* is one of:
    - ``"ok"``: received a parsed JSON dict from the dispatcher
    - ``"timeout"``: connected and sent, but dispatcher did not reply in time
    - ``"unavailable"``: socket missing or connection refused (caller should fall back)
    """
    path_str = str(socket_path)
    if len(path_str.encode("utf-8")) >= UNIX_PATH_MAX_SAFE or not socket_path.exists():
        return "unavailable", None

    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        sock.settimeout(min(2.0, max(0.1, timeout)))
        try:
            sock.connect(path_str)
        except OSError:
            return "unavailable", None

        sock.settimeout(max(0.1, timeout))
        data = (json.dumps(payload) + "\n").encode("utf-8")
        sock.sendall(data)
        try:
            sock.shutdown(socket.SHUT_WR)
        except OSError:
            pass

        chunks: list[bytes] = []
        while True:
            try:
                chunk = sock.recv(4096)
            except TimeoutError:
                return "timeout", None
            except OSError:
                return "timeout", None
            if not chunk:
                break
            chunks.append(chunk)
            if b"\n" in chunk:
                break

        raw = b"".join(chunks).strip()
        if not raw:
            return "timeout", None
        try:
            parsed = json.loads(raw.decode("utf-8"))
        except Exception:
            return "timeout", None
        return "ok", parsed if isinstance(parsed, dict) else None
    finally:
        try:
            sock.close()
        except OSError:
            pass
