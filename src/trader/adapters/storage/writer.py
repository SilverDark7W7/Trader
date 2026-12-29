"""Escritor único en cola (queue.Queue) sobre SQLite WAL para cero bloqueos en Qt/asyncio."""

from __future__ import annotations

import logging
import queue
import sqlite3
import threading
from collections.abc import Callable
from pathlib import Path

_LOGGER = logging.getLogger("trader.sqlite_writer")

WriteOp = Callable[[sqlite3.Connection], None]


class _FlushMarker:
    __slots__ = ("done", "error")

    def __init__(self) -> None:
        self.done = threading.Event()
        self.error: BaseException | None = None


class _StopMarker:
    __slots__ = ()


_STOP = _StopMarker()


class SqliteWriter:
    """Ejecuta todas las escrituras SQLite en un único hilo dedicado con WAL."""

    def __init__(self, db_path: Path, init_scripts: tuple[str, ...] = ()) -> None:
        self._db_path = db_path
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._queue: queue.Queue[WriteOp | _FlushMarker | _StopMarker] = queue.Queue()
        self._closed = False
        self._ready = threading.Event()
        self._init_error: BaseException | None = None
        self._init_scripts = init_scripts
        self._pending_count = 0
        self._pending_lock = threading.Lock()

        self._thread = threading.Thread(
            target=self._run_worker,
            name="trader-sqlite-writer",
            daemon=True,
        )
        self._thread.start()
        self._ready.wait(timeout=10.0)
        if self._init_error is not None:
            raise self._init_error

    @property
    def pending_writes(self) -> int:
        with self._pending_lock:
            return self._pending_count

    def _run_worker(self) -> None:
        conn: sqlite3.Connection | None = None
        try:
            conn = sqlite3.connect(str(self._db_path), timeout=5.0)
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA synchronous=NORMAL;")
            conn.execute("PRAGMA foreign_keys=ON;")
            conn.execute("PRAGMA busy_timeout=5000;")
            for script in self._init_scripts:
                conn.executescript(script)
            conn.commit()
        except BaseException as exc:  # pragma: no cover - inicialización crítica
            self._init_error = exc
            self._ready.set()
            return

        self._ready.set()
        last_error: BaseException | None = None
        try:
            while True:
                item = self._queue.get()
                if isinstance(item, _StopMarker):
                    break
                if isinstance(item, _FlushMarker):
                    item.error = last_error
                    last_error = None
                    item.done.set()
                    continue
                try:
                    with conn:
                        item(conn)
                except BaseException as exc:
                    last_error = exc
                    _LOGGER.exception("Error ejecutando escritura en SqliteWriter: %s", exc)
                finally:
                    with self._pending_lock:
                        self._pending_count = max(0, self._pending_count - 1)
        finally:
            if conn is not None:
                conn.close()

    def submit(self, op: WriteOp) -> None:
        """Encola una escritura sin bloquear el hilo llamador (Qt o asyncio)."""
        if self._closed:
            raise RuntimeError("SqliteWriter ya fue cerrado.")
        with self._pending_lock:
            self._pending_count += 1
        self._queue.put(op)

    def execute_sync(self, op: WriteOp, *, timeout_s: float = 10.0) -> None:
        """Encola una escritura y espera su confirmación (para inicialización/esquema)."""
        self.submit(op)
        self.flush(timeout_s=timeout_s)

    def flush(self, *, timeout_s: float = 10.0) -> None:
        """Espera a que todas las escrituras encoladas antes de este punto estén confirmadas."""
        if self._closed:
            return
        marker = _FlushMarker()
        self._queue.put(marker)
        if not marker.done.wait(timeout=timeout_s):
            raise TimeoutError("Tiempo agotado esperando flush de SqliteWriter.")
        if marker.error is not None:
            raise marker.error

    def close(self, *, timeout_s: float = 5.0) -> None:
        """Vacía la cola pendiente y detiene limpiamente el hilo escritor."""
        if self._closed:
            return
        try:
            self.flush(timeout_s=timeout_s)
        finally:
            self._closed = True
            self._queue.put(_STOP)
            self._thread.join(timeout=timeout_s)
