"""Persistencia de proyectos (spec + miniatura) en SQLite.

Antes de esto, cerrar la pestaña o reiniciar el proceso perdía el diseño:
services/session.py es solo una caché en memoria de la ÚLTIMA malla generada,
no de los diseños del usuario. Aquí se guarda lo que de verdad hace falta
persistir — el spec (base + ops) con nombre y miniatura — no la malla resuelta,
que siempre se puede regenerar a partir del spec.
"""
from __future__ import annotations

import json
import os
import sqlite3
import uuid as uuidlib
from datetime import datetime, timezone

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB_PATH = os.environ.get("DELTA_STUDIO_DB_PATH", os.path.join(BASE_DIR, "projects.db"))


def _connect() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    with _connect() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS projects (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                spec TEXT NOT NULL,
                thumbnail TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
        """)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _row_to_dict(row: sqlite3.Row) -> dict:
    return {
        "id": row["id"],
        "name": row["name"],
        "spec": json.loads(row["spec"]),
        "thumbnail": row["thumbnail"],
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
    }


def create(name: str, spec: dict, thumbnail: str | None = None) -> dict:
    pid = uuidlib.uuid4().hex[:12]
    now = _now()
    with _connect() as conn:
        conn.execute(
            "INSERT INTO projects (id, name, spec, thumbnail, created_at, updated_at) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (pid, name, json.dumps(spec), thumbnail, now, now),
        )
    return {"id": pid, "name": name, "spec": spec, "thumbnail": thumbnail,
             "created_at": now, "updated_at": now}


def update(project_id: str, name: str | None = None, spec: dict | None = None,
           thumbnail: str | None = None) -> dict | None:
    existing = get(project_id)
    if existing is None:
        return None
    name = existing["name"] if name is None else name
    spec = existing["spec"] if spec is None else spec
    thumbnail = existing["thumbnail"] if thumbnail is None else thumbnail
    now = _now()
    with _connect() as conn:
        conn.execute(
            "UPDATE projects SET name=?, spec=?, thumbnail=?, updated_at=? WHERE id=?",
            (name, json.dumps(spec), thumbnail, now, project_id),
        )
    return {"id": project_id, "name": name, "spec": spec, "thumbnail": thumbnail,
             "created_at": existing["created_at"], "updated_at": now}


def get(project_id: str) -> dict | None:
    with _connect() as conn:
        row = conn.execute("SELECT * FROM projects WHERE id=?", (project_id,)).fetchone()
    return _row_to_dict(row) if row is not None else None


def list_all() -> list[dict]:
    with _connect() as conn:
        rows = conn.execute("SELECT * FROM projects ORDER BY updated_at DESC").fetchall()
    return [_row_to_dict(r) for r in rows]


def delete(project_id: str) -> bool:
    with _connect() as conn:
        cur = conn.execute("DELETE FROM projects WHERE id=?", (project_id,))
    return cur.rowcount > 0


init_db()
