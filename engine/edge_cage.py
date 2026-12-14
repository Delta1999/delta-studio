"""Jaula de refuerzo de aristas para Delta Studio.

Genera una estructura de cilindros a lo largo de las aristas vivas (ángulo
diedro grande) de una malla, para reforzar las zonas estructuralmente débiles
tras aplicar patrones como TPMS/lattice/voronoi. El resultado es un manifold3d
que se une a la malla principal en pipeline.resolve().

Extraído de pipeline.py para seguir el patrón de "cada generador en su módulo".
"""
from __future__ import annotations

import numpy as np
import trimesh

from engine import boolean_ops


def _cylinder_between(p1: np.ndarray, p2: np.ndarray,
                      radius: float, sections: int = 12) -> trimesh.Trimesh | None:
    """Cilindro orientado entre dos puntos 3D."""
    d = p2 - p1
    height = np.linalg.norm(d)
    if height < 1e-4:
        return None
    cyl = trimesh.creation.cylinder(radius=radius, height=height, sections=sections)

    mid = p1 + d / 2.0
    z_axis = np.array([0.0, 0.0, 1.0])
    dir_vec = d / height

    v = np.cross(z_axis, dir_vec)
    c = np.dot(z_axis, dir_vec)

    if np.linalg.norm(v) < 1e-5:
        if c < 0:
            cyl.apply_transform(
                trimesh.transformations.rotation_matrix(np.pi, [1, 0, 0]))
    else:
        s = np.linalg.norm(v)
        vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
        r_matrix = np.eye(4)
        r_matrix[:3, :3] = np.eye(3) + vx + (vx @ vx) * ((1 - c) / (s ** 2))
        cyl.apply_transform(r_matrix)

    cyl.apply_translation(mid)
    return cyl


def build_edge_cage(mesh: trimesh.Trimesh, radius: float = 1.8):
    """Construye una jaula de cilindros sobre las aristas vivas de la malla.

    Devuelve un manifold3d.Manifold (para unir con la malla principal) o None
    si la malla no tiene aristas vivas detectables. Limitado a 120 aristas
    para mantener tiempos razonables.
    """
    if len(mesh.faces) == 0:
        return None

    edges = []
    try:
        outline_edges = mesh.outline().edges
        if len(outline_edges) > 0:
            edges.extend(outline_edges)
    except Exception:
        pass

    try:
        adj = mesh.face_adjacency
        normals = mesh.face_normals
        dots = np.sum(normals[adj[:, 0]] * normals[adj[:, 1]], axis=1)
        sharp_mask = dots < 0.9
        if np.any(sharp_mask):
            sharp_edges = mesh.face_adjacency_edges[sharp_mask]
            edges.extend(sharp_edges)
    except Exception:
        pass

    if not edges:
        return None

    unique_edges = []
    seen: set[tuple[int, int]] = set()
    for u, v in edges:
        edge_key = (min(u, v), max(u, v))
        if edge_key not in seen:
            seen.add(edge_key)
            unique_edges.append((u, v))

    manifolds = []
    # Límite de 120 aristas para mantener buena velocidad
    for u, v in unique_edges[:120]:
        p1 = mesh.vertices[u]
        p2 = mesh.vertices[v]
        cyl = _cylinder_between(p1, p2, radius)
        if cyl is not None:
            manifolds.append(
                boolean_ops.to_manifold(cyl.vertices, cyl.faces, repair=True))

    if not manifolds:
        return None

    cage = manifolds[0]
    for m in manifolds[1:]:
        cage = cage + m
    return cage
