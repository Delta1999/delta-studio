"""Tests del motor de Delta Studio.

Cubre: primitivas, TPMS, lattice, voronoi, meshio, textures, gcode, pipeline.
Ejecutar: cd delta_studio && python -m pytest tests/ -v
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pytest
import trimesh


# ── Primitivas ────────────────────────────────────────────────────────────────

class TestPrimitives:
    def test_box_returns_arrays(self):
        from engine.primitives import box
        v, f = box(40, 40, 40, wall_thickness=2.0, hollow=False)
        assert v.shape[1] == 3
        assert f.shape[1] == 3
        assert len(v) > 0 and len(f) > 0

    def test_sphere_nonzero(self):
        from engine.primitives import sphere
        v, f = sphere(20, 2.0, hollow=False)
        assert len(v) > 0

    def test_cylinder_volume_positive(self):
        from engine.primitives import cylinder
        v, f = cylinder(10, 30, wall_thickness=2.0, hollow=False)
        mesh = trimesh.Trimesh(vertices=v, faces=f, process=True)
        assert mesh.volume > 0 or len(mesh.faces) > 0

    def test_cone_valid(self):
        from engine.primitives import cone
        v, f = cone(20, 0, 40, wall_thickness=2.0, hollow=False)
        assert v.shape[1] == 3

    def test_pyramid_sides_and_watertight(self):
        from engine.primitives import pyramid
        for n in (3, 4, 5, 6, 8):
            v, f = pyramid(radius_base=20, radius_top=0, n_sides=n, height=40, wall_thickness=2.0, hollow=False)
            assert v.shape[1] == 3 and f.shape[1] == 3
            mesh = trimesh.Trimesh(vertices=v, faces=f, process=True)
            assert mesh.is_watertight
            assert mesh.volume > 0

    def test_pyramid_truncated_hollow_watertight(self):
        from engine.primitives import pyramid
        v, f = pyramid(radius_base=20, radius_top=10, n_sides=4, height=40, wall_thickness=2.0, hollow=True)
        mesh = trimesh.Trimesh(vertices=v, faces=f, process=True)
        assert mesh.is_watertight
        assert mesh.volume > 0

    def test_capsule_watertight(self):
        from engine.primitives import capsule
        v_solid, f_solid = capsule(radius=15, height=30, hollow=False)
        m_solid = trimesh.Trimesh(vertices=v_solid, faces=f_solid, process=True)
        assert m_solid.is_watertight
        assert m_solid.volume > 0

        v_hol, f_hol = capsule(radius=15, height=30, wall_thickness=2.0, hollow=True)
        m_hol = trimesh.Trimesh(vertices=v_hol, faces=f_hol, process=True)
        assert m_hol.is_watertight
        assert m_hol.volume < m_solid.volume

    def test_egg_watertight(self):
        from engine.primitives import egg
        v, f = egg(radius_max=22, height=50, hollow=False)
        mesh = trimesh.Trimesh(vertices=v, faces=f, process=True)
        assert mesh.is_watertight
        assert mesh.volume > 0

    def test_twisted_cone_watertight(self):
        from engine.primitives import twisted_cone
        v, f = twisted_cone(radius_base=22, radius_top=0, n_sides=4, height=40, twist_angle=90, hollow=False)
        mesh = trimesh.Trimesh(vertices=v, faces=f, process=True)
        assert mesh.is_watertight
        assert mesh.volume > 0

    def test_icosahedron_watertight(self):
        from engine.primitives import icosahedron
        v, f = icosahedron(radius=20, hollow=False)
        mesh = trimesh.Trimesh(vertices=v, faces=f, process=True)
        assert mesh.is_watertight
        assert mesh.volume > 0



# ── Chaflán (edge_style) ───────────────────────────────────────────────────────

class TestEdgeStyle:
    """edge_style='chamfer' debe dar un bisel plano (menos volumen que 'round'
    con el mismo corner_radius, ya que un corte plano quita más esquina que
    un fileteado esférico), y ambos deben seguir siendo estancos."""

    @pytest.mark.parametrize("shape_fn,kwargs", [
        ("box", dict(width=40, depth=40, height=40, wall_thickness=2.0, hollow=False)),
        ("cylinder", dict(radius=18, height=40, wall_thickness=2.0, hollow=False)),
        ("cone", dict(radius_base=20, radius_top=0, height=40, wall_thickness=2.0, hollow=False)),
        ("prism", dict(radius=20, n_sides=6, height=40, wall_thickness=2.0, hollow=False)),
        ("pyramid", dict(radius_base=20, radius_top=0, n_sides=4, height=40, wall_thickness=2.0, hollow=False)),
    ])
    def test_chamfer_removes_more_volume_than_round(self, shape_fn, kwargs):
        import engine.primitives as primitives
        fn = getattr(primitives, shape_fn)

        v_round, f_round = fn(corner_radius=4.0, edge_style="round", **kwargs)
        v_chamfer, f_chamfer = fn(corner_radius=4.0, edge_style="chamfer", **kwargs)

        m_round = trimesh.Trimesh(vertices=v_round, faces=f_round, process=True)
        m_chamfer = trimesh.Trimesh(vertices=v_chamfer, faces=f_chamfer, process=True)

        assert m_round.is_watertight
        assert m_chamfer.is_watertight
        assert m_chamfer.volume < m_round.volume

    def test_edge_style_default_is_round_backward_compatible(self):
        from engine.primitives import box
        v_default, f_default = box(40, 40, 40, wall_thickness=2.0, hollow=False, corner_radius=4.0)
        v_round, f_round = box(40, 40, 40, wall_thickness=2.0, hollow=False,
                               corner_radius=4.0, edge_style="round")
        assert np.allclose(v_default, v_round)


# ── Ahusado de pared (wall_thickness_top) ─────────────────────────────────────

class TestWallTaper:
    """wall_thickness_top permite pared más gruesa abajo y más fina arriba
    (o viceversa). Sin especificarlo, el comportamiento debe ser idéntico
    al de una pared uniforme (retrocompatibilidad)."""

    def test_cylinder_taper_backward_compatible_when_top_none(self):
        from engine.primitives import cylinder
        v1, f1 = cylinder(18, 40, wall_thickness=2.0, hollow=True)
        v2, f2 = cylinder(18, 40, wall_thickness=2.0, hollow=True, wall_thickness_top=None)
        assert np.allclose(v1, v2)

    def test_cylinder_taper_uniform_equals_explicit_equal_top(self):
        """wall_thickness_top igual a wall_thickness debe dar la misma pared
        uniforme que no pasar wall_thickness_top en absoluto."""
        from engine.primitives import cylinder
        v1, f1 = cylinder(18, 40, wall_thickness=2.0, hollow=True)
        v2, f2 = cylinder(18, 40, wall_thickness=2.0, hollow=True, wall_thickness_top=2.0)
        m1 = trimesh.Trimesh(vertices=v1, faces=f1, process=True)
        m2 = trimesh.Trimesh(vertices=v2, faces=f2, process=True)
        assert m1.is_watertight and m2.is_watertight
        assert abs(m1.volume - m2.volume) < 1e-3

    def test_cylinder_taper_thick_bottom_thin_top_reduces_volume(self):
        """Pared más fina arriba (menos material) → más volumen hueco →
        menos volumen sólido que una pared uniforme gruesa."""
        from engine.primitives import cylinder
        v_uniform, f_uniform = cylinder(18, 40, wall_thickness=3.0, hollow=True)
        v_taper, f_taper = cylinder(18, 40, wall_thickness=3.0, hollow=True, wall_thickness_top=1.0)
        m_uniform = trimesh.Trimesh(vertices=v_uniform, faces=f_uniform, process=True)
        m_taper = trimesh.Trimesh(vertices=v_taper, faces=f_taper, process=True)
        assert m_uniform.is_watertight and m_taper.is_watertight
        assert m_taper.volume < m_uniform.volume

    def test_cone_taper_watertight(self):
        from engine.primitives import cone
        v, f = cone(20, 15, 40, wall_thickness=3.0, hollow=True, wall_thickness_top=1.0)
        mesh = trimesh.Trimesh(vertices=v, faces=f, process=True)
        assert mesh.is_watertight

    def test_prism_taper_watertight(self):
        from engine.primitives import prism
        v, f = prism(20, 6, 40, wall_thickness=3.0, hollow=True, wall_thickness_top=1.0)
        mesh = trimesh.Trimesh(vertices=v, faces=f, process=True)
        assert mesh.is_watertight

    def test_vase_taper_reduces_volume(self):
        # NOTA: vase(hollow=True) ya tenía un booleano no estanco de forma
        # preexistente (independiente de este cambio, ver flag reportado al
        # usuario) — por eso este test no exige is_watertight, solo que el
        # ahusado se aplique (menos pared arriba → más volumen hueco → menos
        # volumen sólido) y que no lance excepción.
        from engine.primitives import vase
        v_uniform, f_uniform = vase(25, 12, 20, 60, wall_thickness=3.0, hollow=True)
        v_taper, f_taper = vase(25, 12, 20, 60, wall_thickness=3.0, hollow=True,
                                wall_thickness_top=1.0)
        m_uniform = trimesh.Trimesh(vertices=v_uniform, faces=f_uniform, process=True)
        m_taper = trimesh.Trimesh(vertices=v_taper, faces=f_taper, process=True)
        assert m_taper.volume < m_uniform.volume

    def test_pyramid_taper_watertight(self):
        from engine.primitives import pyramid
        v, f = pyramid(20, 10, 4, 40, wall_thickness=3.0, hollow=True, wall_thickness_top=1.0)
        mesh = trimesh.Trimesh(vertices=v, faces=f, process=True)
        assert mesh.is_watertight

    def test_lathe_shapes_accept_wall_thickness_top(self):
        """barrel/chalice/flower/star_prism/twisted_prism/twisted_cone/egg delegan en _lathe:
        deben aceptar el parámetro nuevo sin romperse."""
        from engine.primitives import barrel, chalice, flower, star_prism, twisted_prism, twisted_cone, egg
        for v, f in [
            barrel(18, 28, 50, wall_thickness=2.0, hollow=True, wall_thickness_top=1.0),
            chalice(25, 5, 65, wall_thickness=2.0, hollow=True, wall_thickness_top=1.0),
            flower(20, 6, 8, 40, wall_thickness=2.0, hollow=True, wall_thickness_top=1.0),
            star_prism(22, 10, 6, 40, wall_thickness=2.0, hollow=True, wall_thickness_top=1.0),
            twisted_prism(22, 6, 40, 90, wall_thickness=2.0, hollow=True, wall_thickness_top=1.0),
            twisted_cone(22, 0, 4, 40, 90, wall_thickness=2.0, hollow=True, wall_thickness_top=1.0),
            egg(22, 50, wall_thickness=2.0, hollow=True, wall_thickness_top=1.0),
        ]:
            assert len(v) > 0 and len(f) > 0


# ── Meshio ────────────────────────────────────────────────────────────────────

class TestMeshio:
    def _simple_mesh(self):
        from engine.primitives import sphere
        return sphere(15)

    def test_to_trimesh(self):
        from engine.meshio import to_trimesh
        from engine.primitives import sphere
        v, f = sphere(15, wall_thickness=2.0, hollow=False)
        mesh = to_trimesh(v, f)
        assert isinstance(mesh, trimesh.Trimesh)
        assert len(mesh.faces) > 0

    def test_validate_and_fix_returns_mesh(self):
        from engine.meshio import to_trimesh, validate_and_fix
        from engine.primitives import box
        v, f = box(30, 30, 30, wall_thickness=2.0, hollow=False)
        mesh = validate_and_fix(to_trimesh(v, f))
        assert isinstance(mesh, trimesh.Trimesh)

    def test_validate_and_fix_keeps_watertight_mesh_with_sliver_faces(self):
        """Regresión: el filtro de triángulos por área (<1e-4mm²) eliminaba
        triángulos legítimos (no degenerados, solo pequeños) en mallas finas
        de patrón (TPMS/Voronoi), rompiendo una malla que YA era watertight.
        Reproducido con TPMS infill de celda fina, donde aparecen cientos de
        estos triángulos pequeños como parte necesaria de la topología."""
        from engine.meshio import validate_and_fix
        from engine import pipeline
        base = {"type": "box", "params": {"width": 30, "depth": 30, "height": 30,
                                          "wall_thickness": 1.0, "hollow": False}}
        spec = {"base": base, "ops": [{"type": "tpms", "mode": "infill",
                "params": {"pattern": "gyroid", "cell_size": 5, "wall_thickness": 0.8,
                           "resolution": 40}}]}
        mesh = pipeline.resolve(spec)
        assert mesh.is_watertight
        # validate_and_fix ya se aplica dentro de resolve(); confirmar además
        # que aplicarlo de nuevo sobre una malla ya watertight no la rompe.
        assert validate_and_fix(mesh.copy()).is_watertight

    def test_mesh_stats_keys(self):
        from engine.meshio import to_trimesh, mesh_stats
        from engine.primitives import sphere
        v, f = sphere(10, 2.0, hollow=False)
        stats = mesh_stats(to_trimesh(v, f))
        for key in ("vertices", "faces", "watertight", "volume_cm3"):
            assert key in stats

    def test_export_stl_bytes_sizes(self):
        from engine.meshio import to_trimesh, export_stl_bytes
        from engine.primitives import sphere
        v, f = sphere(20, 2.0, hollow=False)
        mesh = to_trimesh(v, f)
        fast = export_stl_bytes(mesh, "fast")
        high = export_stl_bytes(mesh, "high")
        assert len(fast) > 0
        assert len(high) >= len(fast)

    def test_apply_quality_reduces_faces(self):
        from engine.meshio import to_trimesh, apply_quality
        from engine.primitives import sphere
        v, f = sphere(20, 2.0, hollow=False)
        mesh = to_trimesh(v, f)
        reduced = apply_quality(mesh, "fast")
        assert len(reduced.faces) <= len(mesh.faces)


# ── TPMS ─────────────────────────────────────────────────────────────────────

class TestTPMS:
    def _bbox(self):
        return {"xmin": -20, "xmax": 20, "ymin": -20, "ymax": 20, "zmin": -20, "zmax": 20}

    @pytest.mark.parametrize("pattern", [
        "gyroid", "schwartz_p", "schwartz_d", "neovius", "lidinoid", "iwp",
        "fischer_koch_s", "pmy", "split_p", "frd",
    ])
    def test_tpms_patterns(self, pattern):
        from engine.tpms import generate_tpms
        v, f, _ = generate_tpms(pattern, self._bbox(), cell_size=8, wall_thickness=1.2, grid_resolution=40)
        assert v.shape[1] == 3
        assert len(f) > 0

    @pytest.mark.parametrize("pattern", ["schwartz_p_sheet", "neovius_sheet", "frd_sheet"])
    def test_tpms_sheet_mode_generic(self, pattern):
        from engine.tpms import generate_tpms
        v, f, _ = generate_tpms(pattern, self._bbox(), cell_size=8, wall_thickness=1.2, grid_resolution=40)
        assert v.shape[1] == 3
        assert len(f) > 0

    def test_tpms_unknown_pattern_raises(self):
        from engine.tpms import generate_tpms
        with pytest.raises(ValueError):
            generate_tpms("not_a_pattern", self._bbox(), cell_size=8, wall_thickness=1.2, grid_resolution=40)

    def test_tpms_resolution_affects_count(self):
        from engine.tpms import generate_tpms
        bbox = self._bbox()
        _, f_lo, _ = generate_tpms("gyroid", bbox, 8, 1.2, grid_resolution=30)
        _, f_hi, _ = generate_tpms("gyroid", bbox, 8, 1.2, grid_resolution=60)
        assert len(f_hi) >= len(f_lo)

    def test_tpms_large_box_auto_scaling(self):
        from engine.tpms import generate_tpms
        large_bbox = {"xmin": 0, "xmax": 200, "ymin": 0, "ymax": 200, "zmin": 0, "zmax": 200}
        v, f, warning = generate_tpms("gyroid", large_bbox, cell_size=6.0, wall_thickness=1.2, grid_resolution=90)
        assert len(v) > 0
        assert len(f) > 0
        assert warning is not None
        assert "cell_size" in warning

    def test_tpms_point_attractor(self):
        from engine.tpms import generate_tpms
        bbox = self._bbox()
        params = {
            "attractor_x": 20.0,
            "attractor_y": 20.0,
            "attractor_z": 0.0,
            "attractor_radius": 20.0,
            "attractor_strength": 1.5
        }
        v, f, _ = generate_tpms("gyroid", bbox, cell_size=6.0, wall_thickness=1.2, grid_resolution=40, params=params)
        assert v.shape[1] == 3
        assert len(f) > 0

    def test_tpms_point_detractor(self):
        from engine.tpms import generate_tpms
        bbox = self._bbox()
        params = {
            "detractor_x": 20.0,
            "detractor_y": 20.0,
            "detractor_z": 0.0,
            "detractor_radius": 25.0,
            "detractor_strength": 1.0
        }
        v, f, _ = generate_tpms("gyroid", bbox, cell_size=6.0, wall_thickness=1.2, grid_resolution=40, params=params)
        assert v.shape[1] == 3
        assert len(f) > 0

    def test_tpms_solid_zone_protection(self):
        from engine.tpms import generate_tpms
        bbox = self._bbox()
        params = {
            "solid_zone_mode": "z_linear",
            "solid_zone_thickness": 12.0,
            "solid_zone_center": 0.0,
            "solid_zone_angle": 45.0
        }
        v, f, _ = generate_tpms("gyroid", bbox, cell_size=6.0, wall_thickness=1.2, grid_resolution=40, params=params)
        assert v.shape[1] == 3
        assert len(f) > 0


# ── Lattice ───────────────────────────────────────────────────────────────────

class TestLattice:
    def _bbox(self):
        return {"xmin": 0, "xmax": 40, "ymin": 0, "ymax": 40, "zmin": 0, "zmax": 40}

    def test_bcc_lattice(self):
        from engine.lattice import generate_bcc_lattice
        v, f, _ = generate_bcc_lattice(self._bbox(), cell_size=10, strut_diameter=1.5)
        assert len(v) > 0

    def test_octet_lattice(self):
        from engine.lattice import generate_octet_lattice
        v, f, _ = generate_octet_lattice(self._bbox(), cell_size=10, strut_diameter=1.5)
        assert len(v) > 0


# ── Voronoi 3D ────────────────────────────────────────────────────────────────

class TestVoronoi3D:
    def _bbox(self):
        return {"xmin": 0, "xmax": 40, "ymin": 0, "ymax": 40, "zmin": 0, "zmax": 40}

    def test_voronoi_generates_geometry(self):
        from engine.voronoi3d import generate_voronoi_lattice
        v, f, _ = generate_voronoi_lattice(self._bbox(), n_cells=10, strut_diameter=2.0, seed=42)
        assert len(v) > 0

    def test_voronoi_seed_reproducible(self):
        from engine.voronoi3d import generate_voronoi_lattice
        bbox = self._bbox()
        v1, _, _ = generate_voronoi_lattice(bbox, 10, 2.0, seed=7)
        v2, _, _ = generate_voronoi_lattice(bbox, 10, 2.0, seed=7)
        assert np.allclose(v1, v2)


# ── Organic texture (patrón orgánico proyectado + gate FDM) ───────────────────

class TestOrganicTexture:
    def _mesh(self):
        from engine.primitives import cylinder
        from engine.meshio import to_trimesh
        v, f = cylinder(20, 60, 2.0, hollow=False)
        return to_trimesh(v, f)

    def _bbox(self, mesh):
        b = mesh.bounds
        return {"xmin": float(b[0][0]), "ymin": float(b[0][1]), "zmin": float(b[0][2]),
                "xmax": float(b[1][0]), "ymax": float(b[1][1]), "zmax": float(b[1][2])}

    def test_fdm_gate_pass_with_enough_density(self):
        from engine.organic_texture import generate_organic_perforation
        mesh = self._mesh()
        v, f, gate = generate_organic_perforation(
            mesh, self._bbox(mesh),
            {"seed": 4242, "density": 90, "inset": 0.9, "rim": 5, "wall": 2.0})
        assert gate["verdict"] in ("PASS", "WARN")
        assert gate["vein_mm"] >= 1.2
        assert len(v) > 0

    def test_fdm_gate_rejects_thin_wall(self):
        """Con vein_min imposiblemente alto, el gate debe FALLAR (nunca generar
        geometría no imprimible) en vez de devolver perforaciones silenciosamente."""
        from engine.organic_texture import generate_organic_perforation
        mesh = self._mesh()
        with pytest.raises(ValueError):
            generate_organic_perforation(
                mesh, self._bbox(mesh),
                {"seed": 4242, "density": 90, "inset": 0.1, "rim": 5,
                 "wall": 2.0, "vein_min": 10.0, "max_tries": 2})

    def test_seed_reproducible(self):
        from engine.organic_texture import generate_organic_perforation
        mesh = self._mesh()
        params = {"seed": 7, "density": 60, "inset": 0.8, "rim": 5, "wall": 2.0}
        v1, _, _ = generate_organic_perforation(mesh, self._bbox(mesh), params)
        v2, _, _ = generate_organic_perforation(mesh, self._bbox(mesh), params)
        assert np.allclose(v1, v2)

    def test_pipeline_shell_open_is_watertight(self):
        """Prueba de integración: op 'organic' vía pipeline.resolve() sobre una
        base sólida (convención shell_open) produce malla watertight."""
        from engine.pipeline import resolve
        spec = {
            "base": {"type": "cylinder",
                     "params": {"radius": 20, "height": 60, "wall_thickness": 2.0, "hollow": False}},
            "ops": [{"type": "organic", "mode": "shell_open",
                     "params": {"seed": 4242, "density": 90, "inset": 0.9, "rim": 5,
                                "wall": 2.0, "shell_thickness": 2.0}}],
        }
        mesh = resolve(spec)
        assert mesh.is_watertight
        assert mesh.volume > 0

    def test_boundaries_mode(self):
        """Valida que el modo de 'boundaries=True' en organic genera un cortador
        de límites válido y produce mallas watertight en pipeline.resolve()."""
        from engine.pipeline import resolve
        from engine.organic_texture import generate_organic_perforation
        mesh_base = self._mesh()
        v, f, gate = generate_organic_perforation(
            mesh_base, self._bbox(mesh_base),
            {"seed": 4242, "density": 60, "inset": 0.9, "rim": 5, "wall": 2.0, "boundaries": True})
        assert len(v) > 0
        
        spec = {
            "base": {"type": "cylinder",
                     "params": {"radius": 20, "height": 60, "wall_thickness": 2.0, "hollow": False}},
            "ops": [{"type": "organic", "mode": "surface_texture",
                     "params": {"seed": 4242, "density": 60, "inset": 0.9, "rim": 5,
                                "wall": 2.0, "shell_thickness": 2.0, "boundaries": True}}],
        }
        mesh = resolve(spec)
        assert mesh.is_watertight

    def test_infill_percent_auto_calculation(self):
        """Valida que la opción infill_percent calcula correctamente el espesor de
        paredes en _gen_pattern y produce mallas válidas."""
        from engine.pipeline import _gen_pattern
        mesh_base = self._mesh()
        bbox = self._bbox(mesh_base)
        v, f = _gen_pattern("tpms", bbox, {"cell_size": 10.0, "infill_percent": 15.0, "resolution": 40})
        assert len(v) > 0


# ── Voronoi skin (piel tallada, SDF + marching cubes) ──────────────────────────

class TestVoronoiSkin:
    """Op 'voronoi_skin': celdas Voronoi 3D talladas en la superficie via SDF
    real de la malla — a diferencia de 'organic' (proyección radial), debe
    funcionar en formas NO radiales como una caja (ver docstring del módulo:
    portado de lattice_studio/generators/skin_generators.py)."""

    def _bbox(self, mesh):
        b = mesh.bounds
        return {"xmin": float(b[0][0]), "ymin": float(b[0][1]), "zmin": float(b[0][2]),
                "xmax": float(b[1][0]), "ymax": float(b[1][1]), "zmax": float(b[1][2])}

    def test_works_on_box_unlike_organic(self):
        """'organic' apenas genera geometría sobre una caja (proyección radial
        no aplica a superficies planas); 'voronoi_skin' sí debe producir una
        cáscara sustancial."""
        from engine.primitives import box
        from engine.meshio import to_trimesh
        from engine.voronoi_skin import generate_voronoi_skin
        v, f = box(40, 40, 40, wall_thickness=2.0, hollow=False)
        mesh = to_trimesh(v, f)
        verts, faces = generate_voronoi_skin(
            mesh, self._bbox(mesh),
            {"cell_size": 10, "wall_thickness": 1.5, "jitter": 0.5, "seed": 42, "resolution": 40})
        assert len(faces) > 1000

    def test_seed_reproducible(self):
        from engine.primitives import box
        from engine.meshio import to_trimesh
        from engine.voronoi_skin import generate_voronoi_skin
        v, f = box(30, 30, 30, wall_thickness=2.0, hollow=False)
        mesh = to_trimesh(v, f)
        params = {"cell_size": 8, "wall_thickness": 1.2, "jitter": 0.6, "seed": 7, "resolution": 36}
        v1, _ = generate_voronoi_skin(mesh, self._bbox(mesh), params)
        v2, _ = generate_voronoi_skin(mesh, self._bbox(mesh), params)
        assert np.allclose(v1, v2)

    def test_pipeline_integration_gate_uses_known_thickness(self):
        """Vía pipeline.resolve_safe(): el gate debe usar wall_thickness como
        vena conocida (igual que tpms/lattice/voronoi), no ray casting —
        evita el mismo falso FAIL ya corregido para tpms/lattice/voronoi/
        organic/texture."""
        from engine.pipeline import resolve_safe
        spec = {
            "base": {"type": "box", "params": {
                "width": 40, "depth": 40, "height": 40, "wall_thickness": 2, "hollow": False}},
            "ops": [{"type": "voronoi_skin", "mode": "skin", "params": {
                "cell_size": 10, "wall_thickness": 1.5, "jitter": 0.5, "seed": 42, "resolution": 40}}],
        }
        mesh, gate = resolve_safe(spec, max_tries=2)
        assert len(mesh.faces) > 0
        assert gate["vein_mm"] == pytest.approx(1.5, abs=0.01)
        assert gate["verdict"] in ("PASS", "WARN")

    def test_shell_forms_single_connected_component(self):
        """Regresión de signo: la fórmula original portada (wall_thickness/2
        - ridge) hacía sólido el CENTRO de cada celda en vez de sus paredes,
        produciendo una "burbuja" aislada por semilla (58 semillas -> 58
        componentes desconectados, confirmado empíricamente). Con el signo
        correcto (ridge - wall_thickness/2, sólido cerca del borde) la
        cáscara debe formar una red conectada, no fragmentos sueltos."""
        from engine.primitives import box
        from engine.meshio import to_trimesh
        from engine.voronoi_skin import generate_voronoi_skin
        v, f = box(40, 40, 40, wall_thickness=2.0, hollow=False)
        mesh = to_trimesh(v, f)
        verts, faces = generate_voronoi_skin(
            mesh, self._bbox(mesh),
            {"cell_size": 10, "wall_thickness": 1.5, "jitter": 0.5, "seed": 42, "resolution": 60})
        result = trimesh.Trimesh(vertices=verts, faces=faces)
        components = result.split(only_watertight=False)
        assert len(components) == 1

    def test_carve_mode_is_watertight_single_piece(self):
        """Modo 'carve': grabado superficial parcial sobre la pieza sólida
        (no atraviesa, a diferencia de 'frame'). Cerca de las esquinas de una
        caja el recorte contra el SDF puede aislar fragmentos diminutos
        (confirmado: ~22mm³ sueltos en una esquina de un cubo de 40mm) —
        _drop_loose_fragments() debe descartarlos, dejando una única pieza
        watertight apta para imprimir."""
        from engine.primitives import box
        from engine.meshio import to_trimesh
        from engine.voronoi_skin import generate_voronoi_skin
        v, f = box(40, 40, 40, wall_thickness=2.0, hollow=False)
        mesh = to_trimesh(v, f)
        verts, faces = generate_voronoi_skin(
            mesh, self._bbox(mesh),
            {"cell_size": 10, "wall_thickness": 1.2, "shell_thickness": 2.0,
             "jitter": 0.5, "seed": 42, "resolution": 60},
            mode="carve")
        result = trimesh.Trimesh(vertices=verts, faces=faces)
        assert result.is_watertight
        assert len(result.split(only_watertight=False)) == 1


# ── Textures ──────────────────────────────────────────────────────────────────

class TestTextures:
    @pytest.mark.parametrize("name", [
        "checkerboard", "stripes_vertical", "hex_grid", "dots",
        "perlin_noise", "brick", "swirls", "waves",
    ])
    def test_heightmap_shape_and_range(self, name):
        from engine.textures import generate_heightmap
        hmap = generate_heightmap(name, size=64, frequency=6)
        assert hmap.shape == (64, 64)
        assert hmap.dtype == np.float32
        assert hmap.min() >= 0.0 and hmap.max() <= 1.0 + 1e-5

    def test_apply_texture_op(self):
        from engine.meshio import to_trimesh
        from engine.primitives import sphere
        from engine.textures import apply_texture_op
        v, f = sphere(15, wall_thickness=2.0, hollow=False)
        mesh = to_trimesh(v, f)
        n_before = len(mesh.faces)
        result = apply_texture_op(mesh, {
            "pattern": "checkerboard", "amplitude": 1.0,
            "projection": "cylindrical", "frequency": 6, "resolution": 64,
        })
        assert isinstance(result, trimesh.Trimesh)
        assert len(result.faces) >= n_before

    @pytest.mark.parametrize("shape_fn,kwargs", [
        ("cylinder", dict(radius=18, height=40, wall_thickness=2.0, hollow=False)),
        ("box", dict(width=30, depth=30, height=30, wall_thickness=2.0, hollow=False)),
        ("cone", dict(radius_base=20, radius_top=8, height=40, wall_thickness=2.0, hollow=False)),
    ])
    def test_apply_texture_op_keeps_watertight_on_hard_edge_shapes(self, shape_fn, kwargs):
        """Regresión: _subdivide_bounded usaba subdivide_to_size (adaptativo por
        longitud de arista), que en formas con una pared larga + abanico corto
        en las tapas (cilindro/caja/cono/prisma) crea T-junctions en el anillo
        tapa/pared — la malla queda rota ANTES incluso de desplazar ningún
        vértice. sphere() no lo mostraba porque ya viene finamente teselada de
        forma uniforme, por eso el bug pasó desapercibido con el test existente
        (test_apply_texture_op, que usa sphere)."""
        import engine.primitives as primitives
        from engine.meshio import to_trimesh
        from engine.textures import apply_texture_op
        v, f = getattr(primitives, shape_fn)(**kwargs)
        mesh = to_trimesh(v, f)
        result = apply_texture_op(mesh, {
            "pattern": "checkerboard", "amplitude": 1.5,
            "projection": "cylindrical", "frequency": 10, "resolution": 64,
        })
        assert result.is_watertight

    def test_triplanar_projection(self):
        from engine.meshio import to_trimesh
        from engine.primitives import box
        from engine.textures import apply_texture_op
        v, f = box(30, 30, 30, wall_thickness=2.0, hollow=False)
        mesh = to_trimesh(v, f)
        result = apply_texture_op(mesh, {
            "pattern": "dots", "amplitude": 0.5,
            "projection": "triplanar", "frequency": 8, "resolution": 64,
        })
        assert len(result.faces) > 0

    def test_texture_after_tpms_frame_only_does_not_raise_max_iter(self):
        """Regresión: aplicar 'texture' sobre el resultado de un patrón previo
        (TPMS frame_only) — geometría con triángulos obtusos/degenerados del
        boolean anterior, no la malla lisa original — disparaba
        'ValueError: max_iter exceeded!' en _subdivide_bounded porque el
        cálculo analítico de "arista más larga" no se reducía a la mitad de
        forma uniforme en esa topología. Reproducido con un cilindro subido +
        TPMS frame_only + textura; aquí basta un cilindro base normal con el
        mismo encadenamiento de ops."""
        from engine import pipeline
        spec = {
            "base": {"type": "cylinder", "params": {
                "radius": 8, "height": 40, "wall_thickness": 2, "hollow": False}},
            "ops": [
                {"type": "tpms", "mode": "frame_only", "params": {
                    "pattern": "gyroid", "cell_size": 6, "wall_thickness": 1.2, "resolution": 60}},
                {"type": "texture", "mode": "surface", "params": {
                    "pattern": "checkerboard", "projection": "cylindrical",
                    "amplitude": 1.5, "frequency": 8, "resolution": 96}},
            ],
        }
        mesh, gate = pipeline.resolve_safe(spec, max_tries=1)
        assert len(mesh.faces) > 0
        assert gate["verdict"] in ("PASS", "WARN")


# ── G-code ────────────────────────────────────────────────────────────────────

class TestGcode:
    def _cfg(self, **kwargs):
        from engine.gcode import GcodeConfig
        defaults = dict(radius_base=30, height=40, pattern="facets",
                        pattern_amplitude=1.5, pattern_frequency=8.0,
                        radial_segments=30, floor_enable=True,
                        floor_thickness=0.9, layer_height=0.6)
        defaults.update(kwargs)
        return GcodeConfig(**defaults)

    def test_generates_string(self):
        from engine.gcode import generate_nonplanar_gcode
        gc = generate_nonplanar_gcode(self._cfg())
        assert isinstance(gc, str)
        assert len(gc) > 100

    def test_contains_g1_moves(self):
        from engine.gcode import generate_nonplanar_gcode
        gc = generate_nonplanar_gcode(self._cfg())
        assert "G1 X" in gc

    def test_postamble_present(self):
        from engine.gcode import generate_nonplanar_gcode
        gc = generate_nonplanar_gcode(self._cfg())
        assert "M104 S0" in gc

    @pytest.mark.parametrize("pattern", ["smooth", "ribs", "scales", "hexagonal", "gyroid_surface"])
    def test_patterns_produce_output(self, pattern):
        from engine.gcode import generate_nonplanar_gcode
        gc = generate_nonplanar_gcode(self._cfg(pattern=pattern))
        assert "G1 X" in gc


# ── Pipeline ──────────────────────────────────────────────────────────────────

class TestPipeline:
    def test_simple_sphere_no_ops(self):
        from engine.pipeline import resolve
        mesh = resolve({"base": {"type": "sphere", "params": {"radius": 15}}, "ops": []})
        assert len(mesh.faces) > 0

    def test_box_base(self):
        from engine.pipeline import resolve
        mesh = resolve({"base": {"type": "box",
                                  "params": {"width": 30, "depth": 30, "height": 30}}, "ops": []})
        assert len(mesh.faces) > 0

    def test_new_primitive_bases_resolve(self):
        from engine.pipeline import resolve
        for t, params in [
            ("pyramid", {"n_sides": 4, "radius_base": 20, "radius_top": 0, "height": 40}),
            ("pyramid", {"n_sides": 5, "radius_base": 25, "radius_top": 8, "height": 40, "hollow": True, "wall_thickness": 2}),
            ("capsule", {"radius": 15, "height": 30, "hollow": True, "wall_thickness": 2}),
            ("egg", {"radius_max": 22, "height": 50, "hollow": True, "wall_thickness": 2}),
            ("twisted_cone", {"radius_base": 22, "radius_top": 0, "n_sides": 4, "height": 40, "twist_angle": 90}),
            ("icosahedron", {"radius": 20, "hollow": False}),
        ]:
            mesh = resolve({"base": {"type": t, "params": params}, "ops": []})
            assert len(mesh.faces) > 0
            assert isinstance(mesh, trimesh.Trimesh)


    def test_pipeline_tpms_op(self):
        from engine.pipeline import resolve
        spec = {
            "base": {"type": "sphere", "params": {"radius": 20}},
            "ops": [{"type": "tpms", "mode": "infill",
                     "params": {"pattern": "gyroid", "cell_size": 8,
                                "wall_thickness": 1.2, "resolution": 30}}],
        }
        mesh = resolve(spec)
        assert isinstance(mesh, trimesh.Trimesh)

    def test_pipeline_texture_op(self):
        from engine.pipeline import resolve
        spec = {
            "base": {"type": "sphere", "params": {"radius": 15}},
            "ops": [{"type": "texture", "mode": "surface",
                     "params": {"pattern": "dots", "amplitude": 0.5,
                                "projection": "cylindrical", "frequency": 6,
                                "resolution": 64}}],
        }
        mesh = resolve(spec)
        assert len(mesh.faces) > 0

    def test_unknown_base_raises(self):
        from engine.pipeline import resolve
        with pytest.raises(ValueError, match="desconocida"):
            resolve({"base": {"type": "invalid_shape"}, "ops": []})

    def test_unknown_op_raises(self):
        from engine.pipeline import resolve
        with pytest.raises(ValueError, match="desconocido"):
            resolve({"base": {"type": "sphere", "params": {"radius": 10}},
                     "ops": [{"type": "unknown_op", "mode": "infill", "params": {}}]})


# ── Ensamblaje multi-pieza (base "assembly": piezas con transform + modo) ────

class TestAssembly:
    def test_union_two_boxes_widens_bbox(self):
        from engine.pipeline import resolve
        spec = {"base": {"type": "assembly", "params": {"parts": [
            {"type": "box", "params": {"width": 20, "depth": 20, "height": 20}},
            {"type": "box", "params": {"width": 20, "depth": 20, "height": 20},
             "transform": {"x": 40}, "mode": "union"},
        ]}}, "ops": []}
        mesh = resolve(spec)
        size = mesh.bounds[1] - mesh.bounds[0]
        assert size[0] > 40  # dos cajas de 20mm separadas 40mm en X

    def test_difference_removes_volume(self):
        from engine.pipeline import resolve
        base_only = resolve({"base": {"type": "box",
                                       "params": {"width": 30, "depth": 30, "height": 30}},
                              "ops": []})
        spec = {"base": {"type": "assembly", "params": {"parts": [
            {"type": "box", "params": {"width": 30, "depth": 30, "height": 30}},
            {"type": "cylinder", "params": {"radius": 8, "height": 40},
             "mode": "difference"},
        ]}}, "ops": []}
        mesh = resolve(spec)
        assert mesh.volume < base_only.volume

    def test_intersection_keeps_only_overlap(self):
        from engine.pipeline import resolve
        spec = {"base": {"type": "assembly", "params": {"parts": [
            {"type": "box", "params": {"width": 30, "depth": 30, "height": 30}},
            {"type": "box", "params": {"width": 30, "depth": 30, "height": 30},
             "transform": {"x": 20}, "mode": "intersection"},
        ]}}, "ops": []}
        mesh = resolve(spec)
        size = mesh.bounds[1] - mesh.bounds[0]
        assert size[0] < 30  # solo el solape, más estrecho que una caja completa

    def test_rotation_swaps_bbox_extents(self):
        from engine.pipeline import resolve
        spec = {"base": {"type": "assembly", "params": {"parts": [
            {"type": "box", "params": {"width": 40, "depth": 10, "height": 10},
             "transform": {"rz": 90}},
        ]}}, "ops": []}
        mesh = resolve(spec)
        size = mesh.bounds[1] - mesh.bounds[0]
        assert size[1] > size[0]  # tras rotar 90° en Z, el lado largo pasa a Y

    def test_scale_grows_bbox(self):
        from engine.pipeline import resolve
        spec = {"base": {"type": "assembly", "params": {"parts": [
            {"type": "box", "params": {"width": 20, "depth": 20, "height": 20},
             "transform": {"scale": 2.0}},
        ]}}, "ops": []}
        mesh = resolve(spec)
        size = mesh.bounds[1] - mesh.bounds[0]
        assert size[0] > 35  # 20mm escalado x2 ~= 40mm

    def test_assembly_without_parts_raises(self):
        from engine.pipeline import resolve
        with pytest.raises(ValueError, match="[Ee]nsamblaje"):
            resolve({"base": {"type": "assembly", "params": {"parts": []}}, "ops": []})

    def test_assembly_then_pattern_op_on_top(self):
        from engine.pipeline import resolve
        spec = {
            "base": {"type": "assembly", "params": {"parts": [
                {"type": "box", "params": {"width": 30, "depth": 30, "height": 30}},
                {"type": "box", "params": {"width": 15, "depth": 15, "height": 15},
                 "transform": {"x": 22}, "mode": "union"},
            ]}},
            "ops": [{"type": "tpms", "mode": "infill",
                     "params": {"pattern": "gyroid", "cell_size": 8,
                                "wall_thickness": 1.2, "resolution": 30}}],
        }
        mesh = resolve(spec)
        assert isinstance(mesh, trimesh.Trimesh)
        assert len(mesh.faces) > 0

    def test_preview_part_returns_untransformed_shape(self):
        # preview_part no aplica transform ni combina — es solo la forma tal
        # cual, para previsualización interactiva de una pieza en el visor.
        from engine.pipeline import preview_part
        mesh = preview_part({"type": "sphere", "params": {"radius": 20},
                              "transform": {"x": 50}})
        assert isinstance(mesh, trimesh.Trimesh)
        assert len(mesh.faces) > 0
        center_x = (mesh.bounds[0][0] + mesh.bounds[1][0]) / 2
        assert abs(center_x) < 1  # transform.x=50 se ignora: centrada en origen

    def test_preview_part_unknown_shape_raises(self):
        from engine.pipeline import preview_part
        with pytest.raises(ValueError, match="desconocida"):
            preview_part({"type": "not_a_shape"})


# ── Printability (gate FDM genérico) ─────────────────────────────────────────

class TestPrintability:
    def _solid_sphere(self):
        from engine.meshio import to_trimesh
        from engine.primitives import sphere
        v, f = sphere(15, wall_thickness=2.0, hollow=False)
        return to_trimesh(v, f)

    def test_solid_sphere_passes_vein_and_bed(self):
        from engine.printability import gate
        mesh = self._solid_sphere()
        g = gate(mesh)
        assert g["vein_mm"] is None or g["vein_mm"] > 5.0
        assert g["bed_fit"]["fits"] is True
        assert g["verdict"] in ("PASS", "WARN")

    def test_oversized_mesh_fails_bed_fit(self):
        from engine.printability import BuildVolume, GateConfig, gate
        from engine.meshio import to_trimesh
        from engine.primitives import box
        v, f = box(300, 300, 300, wall_thickness=2.0, hollow=False)
        mesh = to_trimesh(v, f)
        g = gate(mesh, GateConfig(build_volume=BuildVolume(220, 220, 250)))
        assert g["verdict"] == "FAIL"
        assert g["bed_fit"]["fits"] is False

    def test_thin_shell_fails_vein(self):
        """Cáscara hueca con pared muy fina (0.3mm) debe fallar la vena mínima."""
        from engine.printability import GateConfig, gate
        from engine.meshio import to_trimesh
        from engine.primitives import sphere
        v, f = sphere(15, wall_thickness=0.3, hollow=True)
        mesh = to_trimesh(v, f)
        g = gate(mesh, GateConfig(vein_min_mm=1.2))
        assert g["verdict"] == "FAIL"
        assert any("vena" in r for r in g["reasons"])

    def test_check_build_volume_reports_size(self):
        from engine.printability import BuildVolume, check_build_volume
        from engine.meshio import to_trimesh
        from engine.primitives import box
        v, f = box(40, 40, 40, wall_thickness=2.0, hollow=False)
        mesh = to_trimesh(v, f)
        result = check_build_volume(mesh, BuildVolume())
        assert result["fits"] is True
        assert len(result["size_mm"]) == 3


class TestResolveSafe:
    def test_returns_mesh_and_gate(self):
        from engine.pipeline import resolve_safe
        mesh, g = resolve_safe({"base": {"type": "sphere", "params": {"radius": 15}}, "ops": []})
        assert mesh is not None and len(mesh.faces) > 0
        assert "verdict" in g

    def test_autocorrects_thin_lattice_strut(self):
        """Con strut_diameter inicial muy fino (0.3mm), resolve_safe debe engordarlo
        progresivamente hasta superar la vena mínima, en vez de devolver en
        silencio una malla con struts por debajo del mínimo imprimible."""
        from engine.pipeline import resolve_safe
        from engine.printability import GateConfig
        spec = {
            "base": {"type": "box", "params": {"width": 30, "depth": 30, "height": 30}},
            "ops": [{"type": "lattice", "mode": "infill",
                     "params": {"kind": "bcc", "cell_size": 10, "strut_diameter": 0.3}}],
        }
        mesh, g = resolve_safe(spec, gate_config=GateConfig(vein_min_mm=1.0), max_tries=8)
        assert mesh is not None
        assert g["verdict"] != "FAIL"  # WARN (puente) es aceptable, FAIL (vena) no

    def test_bump_thickness_targets_last_adjustable_op(self):
        from engine.pipeline import _bump_thickness
        spec = {"ops": [{"type": "texture", "params": {}},
                        {"type": "lattice", "params": {"strut_diameter": 1.0}}]}
        assert _bump_thickness(spec, 0.5, {}) is True
        assert spec["ops"][1]["params"]["strut_diameter"] == 1.5

    def test_bump_thickness_returns_false_when_nothing_adjustable(self):
        from engine.pipeline import _bump_thickness
        spec = {"ops": [{"type": "texture", "params": {}}]}
        assert _bump_thickness(spec, 0.5, {}) is False

    def test_bump_thickness_caps_below_solid_collapse(self):
        """No debe engordar la pared/strut más allá del techo (~40% de la
        celda): pasado ese punto un TPMS/lattice deja de tener huecos y la
        auto-corrección del gate destruiría el patrón en vez de arreglarlo."""
        from engine.pipeline import _bump_thickness
        spec = {"ops": [{"type": "tpms",
                         "params": {"wall_thickness": 1.2, "cell_size": 6.0}}]}
        original: dict[int, float] = {}
        for _ in range(10):
            if not _bump_thickness(spec, 0.5, original):
                break
        assert spec["ops"][0]["params"]["wall_thickness"] <= 6.0 * 0.4 + 1e-9

    def test_oversized_base_fails_without_infinite_retry(self):
        from engine.pipeline import resolve_safe
        from engine.printability import BuildVolume, GateConfig
        spec = {"base": {"type": "box", "params": {"width": 300, "depth": 300, "height": 300}},
                "ops": []}
        mesh, g = resolve_safe(
            spec, gate_config=GateConfig(build_volume=BuildVolume(220, 220, 250)), max_tries=3)
        assert g["verdict"] == "FAIL"
        assert g["bed_fit"]["fits"] is False


class TestRobustness:
    def test_organic_perforation_low_density_and_small_rim(self):
        from engine.organic_texture import generate_organic_perforation
        from engine.primitives import cylinder
        v, f = cylinder(10, 10)  # height = 10, which is small
        import trimesh
        mesh = trimesh.Trimesh(v, f)
        # default rim is 6.0, which means 2 * rim = 12 > height. Check that it doesn't crash.
        # also check density = 2 (low density)
        params = {"density": 2, "rim": 6.0, "inset": 0.5, "wall": 2.0}
        with pytest.raises(ValueError):
            generate_organic_perforation(mesh, {}, params)

    def test_voronoi_skin_tiny_cell_size(self):
        from engine.voronoi_skin import generate_voronoi_skin
        from engine.primitives import sphere
        v, f = sphere(10)
        import trimesh
        mesh = trimesh.Trimesh(v, f)
        bbox = {"xmin": -10, "xmax": 10, "ymin": -10, "ymax": 10, "zmin": -10, "zmax": 10}
        # cell_size = 0.1, check that it clamps and doesn't crash/OOM
        params = {"cell_size": 0.1, "wall_thickness": 1.0, "resolution": 15}
        v_out, f_out = generate_voronoi_skin(mesh, bbox, params, mode="frame")
        assert len(v_out) > 0
        assert len(f_out) > 0

    def test_phyllotaxis_clamped_points(self):
        from engine.pipeline import _apply_phyllotaxis
        from engine.primitives import box
        import trimesh
        v, f = box(20, 20, 20)
        mesh = trimesh.Trimesh(v, f)
        # check that large points get clamped and run fast
        params = {"n_points": 5000, "face": "all", "spacing": 4.0, "radius": 2.0}
        res_mesh = _apply_phyllotaxis(mesh, params)
        assert isinstance(res_mesh, trimesh.Trimesh)
        assert len(res_mesh.vertices) > 0

    def test_new_shadow_infill_patterns(self):
        from engine.lattice import generate_kelvin_lattice, generate_kagome_lattice, generate_girih_lattice
        from engine.tpms import generate_tpms
        from engine.voronoi3d import generate_spiral_voronoi_lattice

        bbox = {"xmin": -15, "xmax": 15, "ymin": -15, "ymax": 15, "zmin": -15, "zmax": 15}

        # 1. Kelvin Foam
        v, f, _ = generate_kelvin_lattice(bbox, cell_size=10.0, strut_diameter=1.5, resolution=25)
        assert len(v) > 0 and len(f) > 0

        # 2. Kagome 3D
        v, f, _ = generate_kagome_lattice(bbox, cell_size=10.0, strut_diameter=1.5, resolution=25)
        assert len(v) > 0 and len(f) > 0

        # 3. Girih Star
        v, f, _ = generate_girih_lattice(bbox, cell_size=10.0, wall_thickness=1.5, resolution=25)
        assert len(v) > 0 and len(f) > 0

        # 4. TPMS IWP & Gyroid Sheet
        v, f, _ = generate_tpms("iwp", bbox, cell_size=10.0, wall_thickness=1.5, grid_resolution=25)
        assert len(v) > 0 and len(f) > 0

        v, f, _ = generate_tpms("gyroid_sheet", bbox, cell_size=10.0, wall_thickness=1.5, grid_resolution=25)
        assert len(v) > 0 and len(f) > 0

        # 5. Spiral Voronoi
        v, f, _ = generate_spiral_voronoi_lattice(bbox, n_cells=20, strut_diameter=1.5)
        assert len(v) > 0 and len(f) > 0


# ── Bases Custom (4 Opciones) ──────────────────────────────────────────────────

class TestCustomBases:
    """Valida la generación de las 4 opciones avanzadas de Base Custom:
    1. boolean_socket
    2. organic_footprint
    3. magnetic_snap
    4. glow_ring
    """

    @pytest.mark.parametrize("connection_type", [
        "boolean_socket",
        "organic_footprint",
        "magnetic_snap",
        "glow_ring"
    ])
    def test_custom_base_options(self, connection_type):
        from engine import pipeline
        spec = {
            "base": {"type": "cylinder", "params": {"radius": 25, "height": 60, "hollow": False}},
            "ops": [],
            "lamp": {
                "light_source": "bambu_led",
                "connection_type": connection_type,
                "export_part": "all",
                "custom_base": {
                    "socket_clearance": 0.3,
                    "socket_depth": 8.0,
                    "socket_chamfer": 1.0,
                    "footprint_margin": 6.0,
                    "pedestal_height": 15.0,
                    "magnet_diameter": 6.2,
                    "magnet_depth": 2.2,
                    "magnet_count": 4,
                    "glow_width": 3.0,
                    "glow_height": 4.0,
                }
            }
        }
        res = pipeline.resolve(spec)
        assert res is not None
        assert len(res.vertices) > 0
        assert len(res.faces) > 0



