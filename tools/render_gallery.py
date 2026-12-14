"""Genera las imágenes de docs/img/ con el motor real: resolve_safe() + render offscreen (PyVista).

Uso:  python tools/render_gallery.py            (requiere `pip install pyvista`, opcional: no está en requirements.txt)
"""
import os, sys, time
import numpy as np
import pyvista as pv

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from engine import pipeline  # noqa: E402

OUT = os.path.join(ROOT, "docs", "img")
CASOS = [
    ("gyroid", "Gyroid  ·  esfera con TPMS", {"base": {"type": "sphere", "params": {"radius": 22}},
        "ops": [{"type": "tpms", "mode": "frame_only", "params": {"pattern": "gyroid", "cell_size": 6, "wall_thickness": 1.2, "resolution": 90}}]}),
    ("organico", "Perforación orgánica  ·  cilindro", {"base": {"type": "cylinder", "params": {"radius": 25, "height": 60, "wall_thickness": 2, "hollow": False}},
        "ops": [{"type": "organic", "mode": "shell_open", "params": {"seed": 4242, "density": 160, "inset": 0.9, "rim": 6, "wall": 2}}]}),
    ("bcc", "Lattice BCC  ·  caja", {"base": {"type": "box", "params": {"width": 40, "depth": 40, "height": 40}},
        "ops": [{"type": "lattice", "mode": "frame_only", "params": {"kind": "bcc", "cell_size": 8, "strut_diameter": 1.5}}]}),
]
COLOR = {"PASS": "#3fb950", "WARN": "#d29922", "FAIL": "#f85149"}

for nombre, titulo, spec in CASOS:
    t = time.time()
    mesh, gate = pipeline.resolve_safe(spec)
    veredicto = gate.get("verdict", "?")
    pm = pv.wrap(mesh)
    pl = pv.Plotter(off_screen=True, window_size=(1400, 1000))
    pl.set_background("#0d1117", top="#1c2330")
    pl.add_mesh(pm, color="#e6edf3", smooth_shading=True, specular=0.4, specular_power=20, pbr=False)
    pl.camera_position = "iso"; pl.camera.zoom(1.3 if nombre == "gyroid" else 0.95)
    pl.add_text(titulo, position=(30, 940), font_size=18, color="#e6edf3")
    pl.add_text(f"Gate FDM: {veredicto}   ·   vena {gate.get('vein_mm', 0):.1f} mm   ·   {len(mesh.faces):,} caras",
                position=(30, 20), font_size=13, color=COLOR.get(veredicto, "#e6edf3"))
    pl.screenshot(os.path.join(OUT, f"{nombre}.png")); pl.close()
    print(f"{nombre}: {veredicto}, {len(mesh.faces)} caras, {time.time()-t:.0f}s")
