"""Registro de jobs de generación en background.

Evita que /api/generate bloquee el hilo de Flask con generaciones costosas
(TPMS de alta resolución, gate FDM con varios reintentos de auto-corrección).
El cliente hace polling a GET /api/jobs/<job_id> hasta status in ("done", "error").
"""
from __future__ import annotations

import threading
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from typing import Callable

# 2 workers: suficiente para no bloquear la UI sin saturar una máquina de 8GB
# de RAM con varias generaciones pesadas (TPMS/lattice) a la vez.
_executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="delta-job")
_lock = threading.Lock()
_MAX_JOBS = 50
_jobs: "OrderedDict[str, dict]" = OrderedDict()


def _set(job_id: str, status: str, result: dict | None = None, error: str | None = None) -> None:
    with _lock:
        _jobs[job_id] = {"status": status, "result": result, "error": error}
        _jobs.move_to_end(job_id)
        while len(_jobs) > _MAX_JOBS:
            _jobs.popitem(last=False)


def submit(job_id: str, fn: Callable[[], dict]) -> None:
    """Encola fn() para ejecutar en background.

    fn debe devolver el payload de respuesta (dict) o lanzar una excepción
    (el mensaje se reporta al cliente vía polling, nunca se pierde en silencio).
    """
    _set(job_id, "pending")

    def _run() -> None:
        _set(job_id, "running")
        try:
            result = fn()
            _set(job_id, "done", result=result)
        except Exception as e:  # noqa: BLE001 - se reporta al cliente vía polling
            _set(job_id, "error", error=str(e))

    _executor.submit(_run)


def get(job_id: str) -> dict | None:
    with _lock:
        job = _jobs.get(job_id)
        return dict(job) if job else None
