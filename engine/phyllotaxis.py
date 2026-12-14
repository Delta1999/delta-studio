"""Filotaxis (patrón Fibonacci) para Delta Studio.

Genera perforaciones o relieves distribuidos según el ángulo áureo de Fibonacci
sobre las caras de una malla. Soporta 6 caras individuales, 'sides' (4 laterales)
o 'all' (6 caras), con 3 modos: perforation, relief_out, relief_in.

Extraído de pipeline.py para seguir el patrón de "cada generador en su módulo".
"""
from __future__ import annotations

import numpy as np
import trimesh

from engine import boolean_ops
from engine.meshio import to_trimesh


def _generate_points(n_points: int, c: float) -> list[tuple[float, float]]:
    """Puntos 2D distribuidos según el ángulo áureo de Fibonacci."""
    points = []
    golden_angle = 137.5 * np.pi / 180.0
    for i in range(1, n_points + 1):
        r = c * np.sqrt(i)
        theta = i * golden_angle
        x = r * np.cos(theta)
        y = r * np.sin(theta)
        points.append((x, y))
    return points


def apply_phyllotaxis(mesh: trimesh.Trimesh, params: dict,
                      bbox: dict) -> trimesh.Trimesh:
    """Aplica el patrón filotaxis (perforación/relieve) sobre las caras
    seleccionadas de la malla.

    Params reconocidos:
      n_points       — número de puntos (10–300, default 120)
      spacing        — separación entre puntos, mm (default 4.0)
      radius         — radio de la herramienta, mm (default 2.0)
      mode           — 'perforation' | 'relief_out' | 'relief_in'
      face           — 'front'|'back'|'left'|'right'|'top'|'bottom'|'sides'|'all'
      wall_thickness — grosor de pared de la base, mm (default 2.5)
    """
    n_points = min(300, max(10, int(params.get("n_points", 120))))
    c = float(params.get("spacing", 4.0))
    r_tool = float(params.get("radius", 2.0))
    mode = params.get("mode", "perforation")
    face = params.get("face", "front")
    wall = float(params.get("wall_thickness", 2.5))

    cx = (bbox["xmin"] + bbox["xmax"]) / 2.0
    cy = (bbox["ymin"] + bbox["ymax"]) / 2.0
    cz = (bbox["zmin"] + bbox["zmax"]) / 2.0

    directions: list[tuple[str, list[int], tuple[float, float, float]]] = []
    if face in ("front", "all", "sides"):
        directions.append(("front", [0, 1, 0], (cx, bbox["ymax"], cz)))
    if face in ("back", "all", "sides"):
        directions.append(("back", [0, -1, 0], (cx, bbox["ymin"], cz)))
    if face in ("right", "all", "sides"):
        directions.append(("right", [1, 0, 0], (bbox["xmax"], cy, cz)))
    if face in ("left", "all", "sides"):
        directions.append(("left", [-1, 0, 0], (bbox["xmin"], cy, cz)))
    if face in ("top", "all"):
        directions.append(("top", [0, 0, 1], (cx, cy, bbox["zmax"])))
    if face in ("bottom", "all"):
        directions.append(("bottom", [0, 0, -1], (cx, cy, bbox["zmin"])))

    pts_2d = _generate_points(n_points, c)
    tool_manifolds = []

    for f_name, normal, center in directions:
        for dx, dy in pts_2d:
            px = center[0] + dx
            py = center[1]
            pz = center[2] + dy

            if f_name in ("left", "right"):
                px = center[0]
                py = center[1] + dx
                pz = center[2] + dy
            elif f_name in ("top", "bottom"):
                px = center[0] + dx
                py = center[1] + dy
                pz = center[2]

            if mode == "perforation":
                h_cyl = wall + 4.0
                cyl = trimesh.creation.cylinder(radius=r_tool, height=h_cyl,
                                                sections=12)
                if f_name in ("front", "back"):
                    cyl.apply_transform(
                        trimesh.transformations.rotation_matrix(
                            np.pi / 2, [1, 0, 0]))
                    py += -normal[1] * (h_cyl / 2.0 - 2.0)
                elif f_name in ("left", "right"):
                    cyl.apply_transform(
                        trimesh.transformations.rotation_matrix(
                            np.pi / 2, [0, 1, 0]))
                    px += -normal[0] * (h_cyl / 2.0 - 2.0)
                else:
                    pz += -normal[2] * (h_cyl / 2.0 - 2.0)

                cyl.apply_translation([px, py, pz])
                tool_manifolds.append(
                    boolean_ops.to_manifold(cyl.vertices, cyl.faces,
                                           repair=True))
            else:
                sph = trimesh.creation.icosphere(subdivisions=2,
                                                 radius=r_tool)
                sign = 1.0 if mode == "relief_out" else -1.0
                px += normal[0] * r_tool * sign * 0.3
                py += normal[1] * r_tool * sign * 0.3
                pz += normal[2] * r_tool * sign * 0.3

                sph.apply_translation([px, py, pz])
                tool_manifolds.append(
                    boolean_ops.to_manifold(sph.vertices, sph.faces,
                                           repair=True))

    if not tool_manifolds:
        return mesh

    tools = tool_manifolds[0]
    for t in tool_manifolds[1:]:
        tools = tools + t

    try:
        m_mesh = boolean_ops.to_manifold(mesh.vertices, mesh.faces, repair=True)
        if mode in ("perforation", "relief_in"):
            m_res = m_mesh - tools
        else:
            m_res = m_mesh + tools
        return to_trimesh(*boolean_ops.from_manifold(m_res))
    except Exception as e:
        print(f"Error applying phyllotaxis: {e}")
        return mesh
