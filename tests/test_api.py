"""Tests de las rutas Flask de Delta Studio.

Ejecutar: cd delta_studio && python -m pytest tests/ -v
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import io
import json
import time
import pytest
import trimesh
import numpy as np


@pytest.fixture
def client():
    from app import app
    app.config["TESTING"] = True
    with app.test_client() as c:
        yield c


def _poll_job(client, job_id, timeout=15.0, interval=0.1):
    """/api/generate encola el job en background (services/jobs.py) y devuelve
    job_id al instante; los tests hacen polling a /api/jobs/<id> igual que hará
    el frontend, hasta que el status sea done|error."""
    t0 = time.time()
    while time.time() - t0 < timeout:
        d = client.get(f"/api/jobs/{job_id}").get_json()
        if d.get("status") in ("done", "error"):
            return d
        time.sleep(interval)
    raise TimeoutError(f"Job {job_id} no terminó en {timeout}s")


def _generate(client, spec):
    """Encola /api/generate y espera a que termine. Devuelve el payload final."""
    enq = client.post("/api/generate", json=spec).get_json()
    assert enq["ok"] is True
    assert "job_id" in enq
    return _poll_job(client, enq["job_id"])


# ── Ruta raíz ─────────────────────────────────────────────────────────────────

def test_index_returns_html(client):
    r = client.get("/")
    assert r.status_code == 200
    assert b"Delta Studio" in r.data


# ── /api/generate ─────────────────────────────────────────────────────────────

def test_generate_sphere(client):
    spec = {"base": {"type": "sphere", "params": {"radius": 15}}, "ops": []}
    r = client.post("/api/generate", json=spec)
    assert r.status_code == 202
    enq = r.get_json()
    assert enq["ok"] is True
    assert "job_id" in enq
    d = _poll_job(client, enq["job_id"])
    assert d["ok"] is True
    assert "uuid" in d
    assert len(d["positions"]) > 0
    assert len(d["indices"]) > 0
    assert "faces" in d["stats"]


def test_generate_box_with_tpms(client):
    spec = {
        "base": {"type": "box", "params": {"width": 30, "depth": 30, "height": 30}},
        "ops": [{"type": "tpms", "mode": "infill",
                 "params": {"pattern": "gyroid", "cell_size": 10,
                            "wall_thickness": 1.5, "resolution": 30}}],
    }
    d = _generate(client, spec)
    assert d["ok"] is True


def test_generate_invalid_base(client):
    spec = {"base": {"type": "not_a_shape"}, "ops": []}
    d = _generate(client, spec)
    assert d["ok"] is False


def test_generate_pyramid(client):
    spec = {
        "base": {"type": "pyramid", "params": {"n_sides": 5, "radius_base": 20, "radius_top": 0, "height": 35}},
        "ops": []
    }
    d = _generate(client, spec)
    assert d["ok"] is True
    assert len(d["positions"]) > 0
    assert len(d["indices"]) > 0



def test_preview_part(client):
    r = client.post("/api/preview_part", json={"type": "sphere", "params": {"radius": 15}})
    assert r.status_code == 200
    d = r.get_json()
    assert d["ok"] is True
    assert len(d["positions"]) > 0
    assert len(d["indices"]) > 0


def test_preview_part_invalid_shape(client):
    r = client.post("/api/preview_part", json={"type": "not_a_shape"})
    assert r.status_code == 400
    assert r.get_json()["ok"] is False


def test_generate_assembly_base(client):
    spec = {
        "base": {"type": "assembly", "params": {"parts": [
            {"type": "box", "params": {"width": 30, "depth": 30, "height": 30}},
            {"type": "cylinder", "params": {"radius": 8, "height": 40},
             "mode": "difference"},
        ]}},
        "ops": [],
    }
    d = _generate(client, spec)
    assert d["ok"] is True
    assert len(d["positions"]) > 0


def test_generate_missing_body(client):
    r = client.post("/api/generate", data="not json",
                    content_type="application/json")
    # Flask devuelve 202 o 400 según el caso — lo que importa: no crash
    assert r.status_code in (202, 400)


def test_generate_custom_build_volume_from_spec(client):
    """La UI puede mandar spec['gate']['build_volume'] (p.ej. una cama más
    pequeña que la del Artillery X1 por defecto) y el gate debe respetarla."""
    spec = {
        "base": {"type": "box", "params": {"width": 40, "depth": 40, "height": 40}},
        "ops": [],
        "gate": {"build_volume": {"x_mm": 30, "y_mm": 30, "z_mm": 30}},
    }
    d = _generate(client, spec)
    assert d["gate"]["verdict"] == "FAIL"
    assert d["gate"]["bed_fit"]["fits"] is False
    assert d["gate"]["bed_fit"]["build_volume_mm"] == [30.0, 30.0, 30.0]


def test_job_not_found(client):
    r = client.get("/api/jobs/no_existe")
    assert r.status_code == 404
    assert r.get_json()["ok"] is False


# ── /api/export_stl ───────────────────────────────────────────────────────────

def _generate_and_get_uuid(client):
    spec = {"base": {"type": "sphere", "params": {"radius": 15}}, "ops": []}
    d = _generate(client, spec)
    return d["uuid"]


@pytest.mark.parametrize("quality", ["fast", "balanced", "high"])
def test_export_stl_qualities(client, quality):
    uid = _generate_and_get_uuid(client)
    r = client.post("/api/export_stl", json={"uuid": uid, "quality": quality})
    assert r.status_code == 200
    d = r.get_json()
    assert d["ok"] is True
    assert d["size_kb"] > 0
    assert "/api/download/" in d["download_url"]


def test_export_stl_missing_uuid(client):
    r = client.post("/api/export_stl", json={"uuid": "nonexistent", "quality": "fast"})
    assert r.status_code == 404
    assert r.get_json()["ok"] is False


# ── /api/download ─────────────────────────────────────────────────────────────

def test_download_after_export(client):
    uid = _generate_and_get_uuid(client)
    exp = client.post("/api/export_stl", json={"uuid": uid, "quality": "fast"}).get_json()
    dl_url = exp["download_url"]
    r = client.get(dl_url)
    assert r.status_code == 200
    assert len(r.data) > 0


def test_download_nonexistent(client):
    r = client.get("/api/download/does_not_exist.stl")
    assert r.status_code == 404


# ── /api/upload_stl ───────────────────────────────────────────────────────────

def test_upload_stl(client):
    sphere = trimesh.creation.icosphere(radius=10)
    stl_bytes = sphere.export(file_type="stl")
    data = {"file": (io.BytesIO(stl_bytes), "test.stl")}
    r = client.post("/api/upload_stl", data=data, content_type="multipart/form-data")
    assert r.status_code == 200
    d = r.get_json()
    assert d["ok"] is True
    assert "uuid" in d


def test_upload_invalid_extension(client):
    data = {"file": (io.BytesIO(b"fake"), "model.obj")}
    r = client.post("/api/upload_stl", data=data, content_type="multipart/form-data")
    assert r.status_code == 400
    assert r.get_json()["ok"] is False


def test_upload_stl_persisted_to_disk(client):
    """Un STL subido debe sobrevivir a un reinicio del servidor (dato original
    irremplazable, a diferencia de una malla generada) — ver app._load_upload_mesh."""
    import app as appmod
    sphere = trimesh.creation.icosphere(radius=10)
    data = {"file": (io.BytesIO(sphere.export(file_type="stl")), "test.stl")}
    r = client.post("/api/upload_stl", data=data, content_type="multipart/form-data")
    uid = r.get_json()["uuid"]
    path = os.path.join(appmod.UPLOAD_DIR, f"{uid}.stl")
    try:
        assert os.path.exists(path)
    finally:
        os.remove(path)


def test_generate_from_upload_survives_ram_cache_eviction(client):
    """Si la caché RAM de session.py se vacía (evicción de las 8 entradas
    máximas, o un reinicio del servidor) el ref de un STL subido debe seguir
    resolviendo — cae al .stl persistido en disco, ver app._load_upload_mesh."""
    import app as appmod
    from services import session

    sphere = trimesh.creation.icosphere(radius=10)
    data = {"file": (io.BytesIO(sphere.export(file_type="stl")), "test.stl")}
    r = client.post("/api/upload_stl", data=data, content_type="multipart/form-data")
    uid = r.get_json()["uuid"]
    path = os.path.join(appmod.UPLOAD_DIR, f"{uid}.stl")
    try:
        session._cache.clear()  # simula reinicio del servidor / evicción total

        spec = {"base": {"type": "upload", "ref": uid}, "ops": []}
        r2 = client.post("/api/generate", json=spec)
        job_id = r2.get_json()["job_id"]
        result = _poll_job(client, job_id)
        assert result["ok"] is True
        assert result["stats"]["faces"] > 0
    finally:
        if os.path.exists(path):
            os.remove(path)


# ── /api/gcode ────────────────────────────────────────────────────────────────

def test_gcode_generates_file(client):
    uid = _generate_and_get_uuid(client)
    r = client.post("/api/gcode", json={
        "uuid": uid, "pattern": "facets", "amplitude": 1.5,
        "frequency": 8, "layer_height": 0.6,
    })
    assert r.status_code == 200
    d = r.get_json()
    assert d["ok"] is True
    assert d["lines"] > 10
    assert d["size_kb"] > 0


def test_gcode_missing_uuid(client):
    r = client.post("/api/gcode", json={"uuid": "bad_id"})
    assert r.status_code == 404


# ── /api/send_moonraker ───────────────────────────────────────────────────────

def test_send_moonraker_missing_url(client):
    uid = _generate_and_get_uuid(client)
    r = client.post("/api/send_moonraker", json={"uuid": uid, "moonraker_url": ""})
    assert r.status_code == 400
    assert r.get_json()["ok"] is False


def test_send_moonraker_missing_uuid(client):
    r = client.post("/api/send_moonraker",
                    json={"uuid": "bad_id", "moonraker_url": "http://printer.local:7125"})
    assert r.status_code == 404


# ── Gate FDM: bloqueo de export/gcode/moonraker si no es imprimible ───────────

def _generate_oversized_uuid(client):
    """Pieza que no cabe en la cama por defecto (220x220x250) -> gate FAIL."""
    spec = {"base": {"type": "box", "params": {"width": 300, "depth": 300, "height": 300}},
            "ops": []}
    d = _generate(client, spec)
    assert d["gate"]["verdict"] == "FAIL"
    return d["uuid"]


def test_generate_reports_gate_verdict(client):
    uid = _generate_and_get_uuid(client)
    d = client.post("/api/export_stl", json={"uuid": uid, "quality": "fast"}).get_json()
    assert d["ok"] is True  # esfera sólida pequeña: imprimible, no debe bloquear


def test_export_blocked_when_gate_fails(client):
    uid = _generate_oversized_uuid(client)
    r = client.post("/api/export_stl", json={"uuid": uid, "quality": "fast"})
    assert r.status_code == 409
    d = r.get_json()
    assert d["ok"] is False
    assert d["gate"]["verdict"] == "FAIL"


def test_export_force_bypasses_gate(client):
    uid = _generate_oversized_uuid(client)
    r = client.post("/api/export_stl", json={"uuid": uid, "quality": "fast", "force": True})
    assert r.status_code == 200
    assert r.get_json()["ok"] is True


def test_gcode_blocked_when_gate_fails(client):
    uid = _generate_oversized_uuid(client)
    r = client.post("/api/gcode", json={"uuid": uid})
    assert r.status_code == 409


def test_send_moonraker_blocked_when_gate_fails(client):
    uid = _generate_oversized_uuid(client)
    r = client.post("/api/send_moonraker",
                    json={"uuid": uid, "moonraker_url": "http://printer.local:7125"})
    assert r.status_code == 409


# ── /api/projects ─────────────────────────────────────────────────────────────

def _sample_spec():
    return {"base": {"type": "sphere", "params": {"radius": 15}}, "ops": []}


def test_create_and_get_project(client):
    r = client.post("/api/projects", json={"name": "Mi esfera", "spec": _sample_spec()})
    assert r.status_code == 201
    p = r.get_json()["project"]
    assert p["name"] == "Mi esfera"
    assert "id" in p

    r2 = client.get(f"/api/projects/{p['id']}")
    assert r2.status_code == 200
    d = r2.get_json()
    assert d["ok"] is True
    assert d["project"]["spec"] == _sample_spec()


def test_create_project_missing_spec(client):
    r = client.post("/api/projects", json={"name": "Sin spec"})
    assert r.status_code == 400
    assert r.get_json()["ok"] is False


def test_list_projects_excludes_full_spec(client):
    client.post("/api/projects", json={"name": "A", "spec": _sample_spec()})
    r = client.get("/api/projects")
    assert r.status_code == 200
    items = r.get_json()["projects"]
    assert len(items) >= 1
    assert "spec" not in items[0]
    assert "name" in items[0]


def test_update_project_renames(client):
    p = client.post("/api/projects", json={"name": "Original", "spec": _sample_spec()}).get_json()["project"]
    r = client.put(f"/api/projects/{p['id']}", json={"name": "Renombrado"})
    assert r.status_code == 200
    assert r.get_json()["project"]["name"] == "Renombrado"


def test_delete_project(client):
    p = client.post("/api/projects", json={"name": "Borrar", "spec": _sample_spec()}).get_json()["project"]
    r = client.delete(f"/api/projects/{p['id']}")
    assert r.status_code == 200
    assert client.get(f"/api/projects/{p['id']}").status_code == 404


def test_get_nonexistent_project(client):
    r = client.get("/api/projects/no_existe")
    assert r.status_code == 404


def test_gcode_dynamic_nozzle_width(client):
    uid = _generate_and_get_uuid(client)
    # nozzle_diameter = 0.2, check that it generates without error
    r = client.post("/api/gcode", json={
        "uuid": uid, "pattern": "facets", "amplitude": 1.0,
        "frequency": 8, "layer_height": 0.15, "nozzle_diameter": 0.2
    })
    assert r.status_code == 200
    assert r.get_json()["ok"] is True


def test_gcode_nonplanar_artistic(client):
    uid = _generate_and_get_uuid(client)
    r = client.post("/api/gcode", json={
        "uuid": uid,
        "print_mode": "nonplanar_artistic",
        "pattern": "facets",
        "amplitude": 0.5,
        "frequency": 8,
        "layer_height": 0.15,
        "nozzle_diameter": 0.4,
        "artistic_amplitude": 0.5,
        "artistic_frequency": 4.0,
        "artistic_phase": 45.0
    })
    assert r.status_code == 200
    assert r.get_json()["ok"] is True
    assert r.get_json()["download_url"] is not None


def test_gcode_nonplanar_texture_smooth_pattern_no_false_slope_error(client):
    # pattern="smooth" produces z_off=0 regardless of amplitude (_pattern_z_offset),
    # so validate_gcode_config must not count pattern_amplitude toward the slope
    # check here — default amplitude (1.5) would previously raise a false-positive
    # "inclinación demasiado pronunciada" ValueError.
    uid = _generate_and_get_uuid(client)
    r = client.post("/api/gcode", json={
        "uuid": uid,
        "print_mode": "nonplanar_texture",
        "pattern": "smooth",
        "amplitude": 1.5,
        "frequency": 8,
        "layer_height": 0.15,
        "nozzle_diameter": 0.4,
    })
    assert r.status_code == 200
    assert r.get_json()["ok"] is True

