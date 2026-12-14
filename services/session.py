"""Cache de mallas por sesión.

Guarda la última malla generada por cada uuid (y su veredicto de imprimibilidad)
para poder exportarla sin regenerar. Limitado en número de entradas por los 8 GB
de RAM. Con lock: la generación corre en workers en background (services/jobs.py)
mientras el hilo principal de Flask puede leer/escribir la misma caché a la vez.
"""
from __future__ import annotations

import threading
from collections import OrderedDict

import trimesh

_MAX_ENTRIES = 8
_lock = threading.Lock()
_cache: "OrderedDict[str, dict]" = OrderedDict()


def put(uuid: str, mesh: trimesh.Trimesh, gate: dict | None = None) -> None:
    with _lock:
        _cache[uuid] = {"mesh": mesh, "gate": gate}
        _cache.move_to_end(uuid)
        while len(_cache) > _MAX_ENTRIES:
            _cache.popitem(last=False)


def get(uuid: str) -> trimesh.Trimesh | None:
    with _lock:
        entry = _cache.get(uuid)
        if entry is None:
            return None
        _cache.move_to_end(uuid)
        return entry["mesh"]


def get_gate(uuid: str) -> dict | None:
    with _lock:
        entry = _cache.get(uuid)
        return entry["gate"] if entry else None
