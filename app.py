"""Delta Studio — app web de diseño 3D paramétrico unificado.

Fase 0+1: motor de pipeline + visor + export STL (3 calidades).
Rutas finas; toda la geometría vive en engine/.
"""
from __future__ import annotations

import io
import os
import uuid as uuidlib

import trimesh
from flask import (Flask, jsonify, render_template, request, send_file,
                   send_from_directory)
from werkzeug.utils import secure_filename

import requests as _requests

from engine import pipeline, printability
from engine.gcode import GcodeConfig, generate_nonplanar_gcode
from engine.meshio import export_stl_bytes, mesh_stats, to_trimesh, validate_and_fix
from services import jobs, projects, session

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
EXPORT_DIR = os.path.join(BASE_DIR, "exports")
UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")
os.makedirs(EXPORT_DIR, exist_ok=True)
os.makedirs(UPLOAD_DIR, exist_ok=True)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 100 * 1024 * 1024  # 100 MB para STL grandes


def _mesh_payload(mesh: trimesh.Trimesh, uid: str, gate: dict | None = None,
                   warnings: list[str] | None = None) -> dict:
    """Serializa la malla para Three.js (posiciones + índices) + stats + gate FDM."""
    return {
        "ok": True,
        "uuid": uid,
        "positions": mesh.vertices.astype("float32").ravel().tolist(),
        "indices": mesh.faces.astype("uint32").ravel().tolist(),
        "stats": mesh_stats(mesh),
        "gate": gate,
        "warnings": warnings or [],
    }


def _gate_config_from_spec(spec: dict) -> printability.GateConfig:
    """Lee spec['gate'] (opcional, desde la UI) para la cama de impresión y
    umbrales del gate FDM. Cae en los valores por defecto (Artillery X1) si
    no viene nada."""
    g = spec.get("gate", {}) or {}
    bv = g.get("build_volume", {}) or {}
    defaults = printability.BuildVolume()
    build_volume = printability.BuildVolume(
        x_mm=float(bv.get("x_mm", defaults.x_mm)),
        y_mm=float(bv.get("y_mm", defaults.y_mm)),
        z_mm=float(bv.get("z_mm", defaults.z_mm)),
    )
    default_cfg = printability.GateConfig()
    return printability.GateConfig(
        vein_min_mm=float(g.get("vein_min_mm", default_cfg.vein_min_mm)),
        bridge_max_mm=float(g.get("bridge_max_mm", default_cfg.bridge_max_mm)),
        build_volume=build_volume,
    )


def _load_upload_mesh(ref: str) -> trimesh.Trimesh | None:
    """Resuelve un ref de STL subido: primero la caché RAM (services/session.py,
    8 entradas, rápida), y si no está (evicción, o el servidor se reinició —
    ya nos ha pasado 2 veces en esta máquina durante desarrollo) cae a leer el
    .stl persistido en UPLOAD_DIR por api_upload_stl(). Repuebla la caché RAM
    al leer de disco para que los accesos siguientes sean rápidos de nuevo."""
    if not ref:
        return None
    mesh = session.get(ref)
    if mesh is not None:
        return mesh
    path = os.path.join(UPLOAD_DIR, f"{ref}.stl")
    if not os.path.exists(path):
        return None
    try:
        loaded = trimesh.load(path, file_type="stl")
        mesh = validate_and_fix(to_trimesh(loaded.vertices, loaded.faces))
    except Exception:  # noqa: BLE001 - archivo corrupto/ilegible, tratar como no encontrado
        return None
    session.put(ref, mesh)
    return mesh


def _blocked_by_gate(uid: str, force: bool) -> tuple[dict, int] | None:
    """Si hay un gate FAIL guardado para uid y no se fuerza, devuelve (payload, 409)."""
    gate_result = session.get_gate(uid)
    if gate_result and gate_result.get("verdict") == "FAIL" and not force:
        return jsonify({
            "ok": False,
            "error": "Gate FDM: FAIL — el modelo no es imprimible tal cual. "
                     "Ajusta los parámetros o reenvía con force=true bajo tu responsabilidad.",
            "gate": gate_result,
        }), 409
    return None


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/generate", methods=["POST"])
def api_generate():
    """Encola la generación en background y devuelve un job_id al instante.

    La resolución del pipeline (booleanas manifold3d + gate FDM con reintentos)
    puede tardar varios segundos; bloquear el hilo de Flask aquí congelaría toda
    la app para cualquier otra petición mientras tanto. El cliente hace polling
    a GET /api/jobs/<job_id> hasta que el status sea "done" o "error".
    """
    spec = request.get_json(silent=True) or {}
    uid = spec.get("uuid") or uuidlib.uuid4().hex[:12]
    base_override = None
    # Si el spec referencia un STL subido, úsalo como base.
    if spec.get("base", {}).get("type") == "upload":
        cached = _load_upload_mesh(spec["base"].get("ref", ""))
        if cached is not None:
            base_override = (cached.vertices, cached.faces)

    def _work() -> dict:
        mesh, gate_result = pipeline.resolve_safe(
            spec, base_override=base_override, gate_config=_gate_config_from_spec(spec))
        if mesh is None or len(mesh.faces) == 0:
            raise ValueError("El resultado no tiene geometría.")
        session.put(uid, mesh, gate_result)
        return _mesh_payload(mesh, uid, gate_result, pipeline.get_last_pattern_warnings())

    jobs.submit(uid, _work)
    return jsonify({"ok": True, "job_id": uid, "uuid": uid, "status": "pending"}), 202


@app.route("/api/jobs/<job_id>")
def api_job_status(job_id):
    job = jobs.get(job_id)
    if job is None:
        return jsonify({"ok": False, "error": "Job no encontrado."}), 404
    if job["status"] == "done":
        payload = dict(job["result"])
        payload["status"] = "done"
        return jsonify(payload)
    if job["status"] == "error":
        return jsonify({"ok": False, "status": "error", "error": job["error"]}), 200
    return jsonify({"ok": True, "status": job["status"]})


@app.route("/api/preview_part", methods=["POST"])
def api_preview_part():
    """Malla de una sola pieza de ensamblaje (sin transform ni combinar) para
    el visor interactivo — el transform se aplica en Three.js, no aquí. Es
    síncrono (no encola job): construir una única forma base es rápido, a
    diferencia de resolver patrones/gate sobre el ensamblaje completo."""
    part = request.get_json(silent=True) or {}
    try:
        mesh = pipeline.preview_part(part)
    except Exception as e:  # noqa: BLE001
        return jsonify({"ok": False, "error": str(e)}), 400
    return jsonify({
        "ok": True,
        "positions": mesh.vertices.astype("float32").ravel().tolist(),
        "indices": mesh.faces.astype("uint32").ravel().tolist(),
    })


@app.route("/api/preview_ops", methods=["POST"])
def api_preview_ops():
    """Vista previa rápida de base+ops con resolución recortada (sin gate FDM
    ni reintentos, ver pipeline.preview_ops). Síncrono: los techos de
    resolución existen precisamente para que esto responda en ~1-2s, a
    diferencia de /api/generate (encolado como job porque puede tardar
    varios segundos con TPMS de alta resolución + reintentos del gate).
    El resultado no se guarda en sesión: no es exportable, solo para iterar
    parámetros antes de pulsar GENERAR."""
    spec = request.get_json(silent=True) or {}
    base_override = None
    if spec.get("base", {}).get("type") == "upload":
        cached = _load_upload_mesh(spec["base"].get("ref", ""))
        if cached is not None:
            base_override = (cached.vertices, cached.faces)
    try:
        mesh = pipeline.preview_ops(spec, base_override=base_override)
    except Exception as e:  # noqa: BLE001
        return jsonify({"ok": False, "error": str(e)}), 400
    return jsonify({
        "ok": True,
        "positions": mesh.vertices.astype("float32").ravel().tolist(),
        "indices": mesh.faces.astype("uint32").ravel().tolist(),
        "stats": mesh_stats(mesh),
    })


@app.route("/api/upload_stl", methods=["POST"])
def api_upload_stl():
    f = request.files.get("file")
    if f is None or not f.filename.lower().endswith(".stl"):
        return jsonify({"ok": False, "error": "Sube un archivo .stl"}), 400
    try:
        loaded = trimesh.load(io.BytesIO(f.read()), file_type="stl")
        mesh = validate_and_fix(to_trimesh(loaded.vertices, loaded.faces))
    except Exception as e:  # noqa: BLE001
        return jsonify({"ok": False, "error": f"STL inválido: {e}"}), 400
    uid = uuidlib.uuid4().hex[:12]
    gate_result = printability.gate(mesh)
    session.put(uid, mesh, gate_result)
    # Persiste en disco (no solo en la caché RAM de 8 entradas de session.py):
    # un STL subido por el usuario es dato original irremplazable si se pierde
    # (a diferencia de una malla generada, que siempre se puede reproducir
    # desde su spec). Sin esto, un reinicio del servidor o simplemente subir
    # más de 8 archivos en la misma sesión rompía silenciosamente cualquier
    # "Generar" o proyecto guardado que referenciara un upload ya evictado.
    with open(os.path.join(UPLOAD_DIR, f"{uid}.stl"), "wb") as fp:
        fp.write(mesh.export(file_type="stl"))
    return jsonify(_mesh_payload(mesh, uid, gate_result))


@app.route("/api/export_stl", methods=["POST"])
def api_export_stl():
    data = request.get_json(silent=True) or {}
    uid = data.get("uuid", "")
    quality = data.get("quality", "high")  # fast | balanced | high
    force = bool(data.get("force", False))
    filename = secure_filename(data.get("filename", "delta_studio")) or "delta_studio"
    mesh = session.get(uid)
    if mesh is None:
        return jsonify({"ok": False, "error": "No hay malla en sesión. Genera primero."}), 404
    blocked = _blocked_by_gate(uid, force)
    if blocked:
        return blocked
    try:
        stl = export_stl_bytes(mesh, quality)
    except Exception as e:  # noqa: BLE001
        return jsonify({"ok": False, "error": str(e)}), 500
    out_name = f"{filename}_{quality}_{uuidlib.uuid4().hex[:6]}.stl"
    with open(os.path.join(EXPORT_DIR, out_name), "wb") as fp:
        fp.write(stl)
    return jsonify({"ok": True, "download_url": f"/api/download/{out_name}",
                    "size_kb": round(len(stl) / 1024, 1)})


@app.route("/api/download/<path:filename>")
def api_download(filename):
    safe = secure_filename(filename)
    path = os.path.join(EXPORT_DIR, safe)
    if not os.path.exists(path):
        return jsonify({"ok": False, "error": "Archivo no encontrado"}), 404
    return send_file(path, as_attachment=True, download_name=safe)


# ── Proyectos: guardar/cargar diseños (spec + miniatura), no la malla ─────────
@app.route("/api/projects", methods=["GET", "POST"])
def api_projects():
    if request.method == "GET":
        # Lista ligera: sin spec completo, con miniatura para la galería.
        items = [{k: v for k, v in p.items() if k != "spec"} for p in projects.list_all()]
        return jsonify({"ok": True, "projects": items})

    data = request.get_json(silent=True) or {}
    name = str(data.get("name", "")).strip() or "Sin título"
    spec = data.get("spec")
    if not isinstance(spec, dict):
        return jsonify({"ok": False, "error": "Falta 'spec' (base + ops)."}), 400
    thumbnail = data.get("thumbnail")  # PNG en base64 (data URL), opcional
    project = projects.create(name, spec, thumbnail)
    return jsonify({"ok": True, "project": project}), 201


@app.route("/api/projects/<project_id>", methods=["GET", "PUT", "DELETE"])
def api_project_detail(project_id):
    if request.method == "GET":
        project = projects.get(project_id)
        if project is None:
            return jsonify({"ok": False, "error": "Proyecto no encontrado."}), 404
        return jsonify({"ok": True, "project": project})

    if request.method == "DELETE":
        if not projects.delete(project_id):
            return jsonify({"ok": False, "error": "Proyecto no encontrado."}), 404
        return jsonify({"ok": True})

    data = request.get_json(silent=True) or {}
    spec = data.get("spec")
    if spec is not None and not isinstance(spec, dict):
        return jsonify({"ok": False, "error": "'spec' debe ser un objeto."}), 400
    project = projects.update(project_id, name=data.get("name"), spec=spec,
                               thumbnail=data.get("thumbnail"))
    if project is None:
        return jsonify({"ok": False, "error": "Proyecto no encontrado."}), 404
    return jsonify({"ok": True, "project": project})


# ── Fase 4: fabricación ───────────────────────────────────────────────────────
@app.route("/api/gcode", methods=["POST"])
def api_gcode():
    data = request.get_json(silent=True) or {}
    uid = data.get("uuid", "")
    force = bool(data.get("force", False))
    mesh = session.get(uid)
    if mesh is None:
        return jsonify({"ok": False, "error": "No hay malla en sesión. Genera primero."}), 404
    blocked = _blocked_by_gate(uid, force)
    if blocked:
        return blocked

    # Derivar dimensiones del bounding box de la malla
    bounds = mesh.bounds  # [[xmin, ymin, zmin], [xmax, ymax, zmax]]
    size_xy = max(bounds[1][0] - bounds[0][0], bounds[1][1] - bounds[0][1]) / 2.0
    height = float(bounds[1][2] - bounds[0][2])

    nozzle_dia = float(data.get("nozzle_diameter", 0.4))
    cfg = GcodeConfig(
        cx=float(data.get("cx", 150)),
        cy=float(data.get("cy", 150)),
        radius_base=float(data.get("radius_base", size_xy)),
        radius_top=float(data.get("radius_top", size_xy)),
        height=float(data.get("height", height)),
        shape=str(data.get("shape", "circle")),
        profile=str(data.get("profile", "cylinder")),
        pattern=str(data.get("pattern", "smooth")),
        pattern_amplitude=float(data.get("amplitude", 1.5)),
        pattern_frequency=float(data.get("frequency", 8.0)),
        pattern_param_2=float(data.get("param2", 6.0)),
        print_speed=int(data.get("print_speed", 30)),
        layer_height=float(data.get("layer_height", 0.3)),
        nozzle_temp=int(data.get("nozzle_temp", 215)),
        bed_temp=int(data.get("bed_temp", 60)),
        wall_count=int(data.get("wall_count", 1)),
        twist=float(data.get("twist", 0.0)),
        print_mode=str(data.get("print_mode", "planar")),
        artistic_amplitude=float(data.get("artistic_amplitude", 0.0)),
        artistic_frequency=float(data.get("artistic_frequency", 4.0)),
        artistic_phase=float(data.get("artistic_phase", 0.0)),
        floor_enable=bool(data.get("floor_enable", True)),
        nozzle_diameter=nozzle_dia,
        nozzle_style=str(data.get("nozzle_style", "standard")),
        line_width=float(data.get("line_width", nozzle_dia * 1.5)),
        wall_spacing=float(data.get("wall_spacing", nozzle_dia * 1.5 + 0.05)),
    )
    try:
        gcode_str = generate_nonplanar_gcode(cfg)
    except ValueError as ve:
        return jsonify({"ok": False, "error": str(ve)}), 400
    except Exception as e:  # noqa: BLE001
        return jsonify({"ok": False, "error": str(e)}), 500

    if bool(data.get("preview", False)):
        points = []
        for line in gcode_str.splitlines():
            line = line.strip()
            if line.startswith("G1 "):
                parts = [p for p in line.split(" ") if p]
                x, y, z = None, None, None
                for p in parts:
                    if p.startswith("X"):
                        try: x = float(p[1:])
                        except: pass
                    elif p.startswith("Y"):
                        try: y = float(p[1:])
                        except: pass
                    elif p.startswith("Z"):
                        try: z = float(p[1:])
                        except: pass
                if x is not None and y is not None and z is not None:
                    points.append([x, y, z])
        return jsonify({"ok": True, "points": points})

    filename = secure_filename(data.get("filename", "delta_studio")) or "delta_studio"
    out_name = f"{filename}_gcode_{uuidlib.uuid4().hex[:6]}.gcode"
    out_path = os.path.join(EXPORT_DIR, out_name)
    with open(out_path, "w") as fp:
        fp.write(gcode_str)

    return jsonify({
        "ok": True,
        "download_url": f"/api/download/{out_name}",
        "size_kb": round(os.path.getsize(out_path) / 1024, 1),
        "lines": gcode_str.count("\n"),
    })


@app.route("/api/send_moonraker", methods=["POST"])
def api_send_moonraker():
    data = request.get_json(silent=True) or {}
    uid = data.get("uuid", "")
    moonraker_url = str(data.get("moonraker_url", "")).strip()
    force = bool(data.get("force", False))
    filename = secure_filename(data.get("filename", "delta_studio")) or "delta_studio"

    if not moonraker_url:
        return jsonify({"ok": False, "error": "Falta moonraker_url"}), 400

    mesh = session.get(uid)
    if mesh is None:
        return jsonify({"ok": False, "error": "No hay malla en sesión. Genera primero."}), 404
    blocked = _blocked_by_gate(uid, force)
    if blocked:
        return blocked

    if not filename.endswith(".stl"):
        filename += ".stl"

    try:
        stl_data = mesh.export(file_type="stl")
        upload_url = f"{moonraker_url.rstrip('/')}/server/files/upload"
        resp = _requests.post(
            upload_url,
            files={"file": (filename, io.BytesIO(stl_data), "application/octet-stream")},
            timeout=10,
        )
        if resp.status_code in (200, 201):
            return jsonify({"ok": True, "message": f"Enviado a {moonraker_url}"})
        return jsonify({"ok": False, "error": resp.text}), resp.status_code
    except Exception as e:  # noqa: BLE001
        return jsonify({"ok": False, "error": str(e)}), 500


def _check_ram() -> None:
    """Avisa si la RAM disponible es menor de 1 GB — riesgo de OOM en meshes grandes."""
    try:
        import psutil
        avail = psutil.virtual_memory().available / (1024 ** 3)
        if avail < 1.0:
            print(f"[AVISO] RAM disponible: {avail:.1f} GB — riesgo de OOM con meshes grandes.")
    except ImportError:
        pass  # psutil opcional


if __name__ == "__main__":
    _check_ram()
    print("[Delta Studio] http://localhost:7870")
    app.run(host="0.0.0.0", port=7870, debug=False, use_reloader=True)
