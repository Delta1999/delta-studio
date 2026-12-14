import numpy as np
import trimesh
import manifold3d

def repair_trimesh(tmesh):
    """
    Apply common trimesh repair tools to clean geometry.
    """
    trimesh.repair.fix_normals(tmesh)
    trimesh.repair.fill_holes(tmesh)
    tmesh.update_faces(tmesh.nondegenerate_faces())
    tmesh.update_faces(tmesh.unique_faces())
    tmesh.remove_unreferenced_vertices()
    return tmesh

def to_manifold(vertices, faces, repair=False):
    """
    Convert a mesh (vertices and faces) to a watertight manifold3d.Manifold.
    """
    tmesh = trimesh.Trimesh(vertices=np.array(vertices), faces=np.array(faces))
    if repair:
        tmesh = repair_trimesh(tmesh)
    
    v = np.ascontiguousarray(tmesh.vertices, dtype=np.float32)
    f = np.ascontiguousarray(tmesh.faces, dtype=np.uint32)
    mesh = manifold3d.Mesh(vert_properties=v, tri_verts=f)
    return manifold3d.Manifold(mesh)

def from_manifold(mani):
    """
    Convert a manifold3d.Manifold back to numpy arrays (vertices, faces).
    """
    m = mani.to_mesh()
    verts = np.array(m.vert_properties[:, :3], dtype=np.float32)
    faces = np.array(m.tri_verts, dtype=np.int32)
    return verts, faces

def apply_mode(base_mesh, pattern_mesh, mode, shell_thickness=2.0, pattern_thickness=0.0,
               inner_mesh=None, core_mesh=None, tex_mesh=None, boundaries=False, return_positive=False):
    """
    Apply a boolean operation mode combining a base mesh and a pattern mesh.
    
    Modes:
    - frame_only: pattern ^ base_inner (only pattern inside, outer skin removed)
    - infill: shell + (pattern ^ interior)
    - shell_open: shell - pattern
    - surface_texture: base - (pattern ^ shallow_shell)
    - shell_negative: explicit hollow shell of wall_thickness - pattern (perforations)
    """
    # Extract vertices/faces from dict or tuple
    if isinstance(base_mesh, dict):
        base_v = base_mesh['vertices']
        base_f = base_mesh['faces']
    else:
        base_v, base_f = base_mesh
        
    if isinstance(pattern_mesh, dict):
        pat_v = pattern_mesh['vertices']
        pat_f = pattern_mesh['faces']
    else:
        pat_v, pat_f = pattern_mesh
        
    # Convert pattern mesh to manifold (repair if necessary)
    try:
        mani_pattern = to_manifold(pat_v, pat_f, repair=False)
    except Exception:
        mani_pattern = to_manifold(pat_v, pat_f, repair=True)
        
    # Load base mesh into trimesh for erosion operation
    base_tmesh = trimesh.Trimesh(vertices=np.array(base_v), faces=np.array(base_f))
    
    # Erode base mesh to get inner mesh
    if inner_mesh is not None:
        inner_v, inner_f = inner_mesh
        inner_tmesh = trimesh.Trimesh(vertices=np.array(inner_v), faces=np.array(inner_f))
    else:
        eroded_verts = base_tmesh.vertices - base_tmesh.vertex_normals * float(shell_thickness)
        inner_tmesh = trimesh.Trimesh(vertices=eroded_verts, faces=base_tmesh.faces)
    
    # Erode inner mesh further to get core boundary (if pattern_thickness > 0)
    core_tmesh = None
    if pattern_thickness > 0:
        if core_mesh is not None:
            core_v, core_f = core_mesh
            core_tmesh = trimesh.Trimesh(vertices=np.array(core_v), faces=np.array(core_f))
        else:
            if inner_mesh is not None:
                core_verts = inner_tmesh.vertices - inner_tmesh.vertex_normals * float(pattern_thickness)
            else:
                core_verts = eroded_verts - base_tmesh.vertex_normals * float(pattern_thickness)
            core_tmesh = trimesh.Trimesh(vertices=core_verts, faces=base_tmesh.faces)
        
    # Prepare a shallow inner mesh for surface_texture (e.g. 1.5mm max penetration)
    if mode == 'surface_texture':
        if tex_mesh is not None:
            tex_v, tex_f = tex_mesh
            tex_tmesh = trimesh.Trimesh(vertices=np.array(tex_v), faces=np.array(tex_f))
        else:
            tex_thickness = max(0.5, min(1.5, float(shell_thickness)))
            tex_verts = base_tmesh.vertices - base_tmesh.vertex_normals * tex_thickness
            tex_tmesh = trimesh.Trimesh(vertices=tex_verts, faces=base_tmesh.faces)
    else:
        tex_tmesh = None
    
    def run_booleans(repair_inputs=False):
        m_outer = to_manifold(base_tmesh.vertices, base_tmesh.faces, repair=repair_inputs)
        
        if mode == 'frame_only':
            # Clip 0.3 mm inward so the outer surface of the base never bleeds
            # into the result as a visible shell (common artifact when TPMS/lattice
            # iso-surface touches the bounding mesh).
            SKIN = 0.3
            inner_skin_verts = base_tmesh.vertices - base_tmesh.vertex_normals * SKIN
            m_clip = to_manifold(inner_skin_verts, base_tmesh.faces, repair=repair_inputs)
            if pattern_thickness > 0 and core_tmesh is not None:
                m_core = to_manifold(core_tmesh.vertices, core_tmesh.faces, repair=repair_inputs)
                pattern_region = m_clip - m_core
                return pattern_region ^ mani_pattern
            return m_clip ^ mani_pattern
            
        elif mode == 'infill':
            m_inner = to_manifold(inner_tmesh.vertices, inner_tmesh.faces, repair=repair_inputs)
            shell = m_outer - m_inner
            if pattern_thickness > 0 and core_tmesh is not None:
                m_core = to_manifold(core_tmesh.vertices, core_tmesh.faces, repair=repair_inputs)
                pattern_region = m_inner - m_core
                return shell + (mani_pattern ^ pattern_region)
            return shell + (mani_pattern ^ m_inner)
            
        elif mode == 'shell_open':
            m_inner = to_manifold(inner_tmesh.vertices, inner_tmesh.faces, repair=repair_inputs)
            shell = m_outer - m_inner
            if return_positive:
                return shell ^ mani_pattern
            if boundaries:
                return shell ^ mani_pattern
            return shell - mani_pattern
            
        elif mode == 'surface_texture':
            m_tex_inner = to_manifold(tex_tmesh.vertices, tex_tmesh.faces, repair=repair_inputs)
            shallow_shell = m_outer - m_tex_inner
            if return_positive:
                return mani_pattern ^ shallow_shell
            if boundaries:
                return m_outer - (shallow_shell - mani_pattern)
            # Engrave: subtract the pattern that overlaps with the shallow outer shell
            engraving = mani_pattern ^ shallow_shell
            return m_outer - engraving
            
        elif mode == 'shell_negative':
            # Hollow shell with EXPLICIT wall thickness (from shell_thickness param,
            # independent of pattern params) — pattern cuts through as perforations.
            m_inner_neg = to_manifold(inner_tmesh.vertices, inner_tmesh.faces, repair=repair_inputs)
            shell_neg = m_outer - m_inner_neg
            if return_positive:
                return shell_neg ^ mani_pattern
            return shell_neg - mani_pattern

        else:
            raise ValueError(f"Unknown mode: {mode}")
            
    # Try running the boolean operations
    try:
        result_mani = run_booleans(repair_inputs=False)
    except Exception as e:
        print(f"Boolean operation failed: {e}. Retrying with repaired meshes...")
        try:
            result_mani = run_booleans(repair_inputs=True)
        except Exception as e2:
            raise RuntimeError(f"Boolean operation failed even after repairing: {e2}")

    return from_manifold(result_mani)


def combine_parts(base_v, base_f, other_v, other_f, mode='union'):
    """
    Combina dos piezas de un ensamblaje con una operación booleana directa
    (sin erosión de pared: a diferencia de apply_mode, aquí ambas piezas son
    geometría "real" del ensamblaje, no un patrón perforando una carcasa).

    Modes: 'union' (pegar), 'difference' (recortar other de base),
    'intersection' (quedarse solo con el solape).
    """
    def _combine(m_base, m_other):
        if mode == 'union':
            return m_base + m_other
        if mode == 'difference':
            return m_base - m_other
        if mode == 'intersection':
            return m_base ^ m_other
        raise ValueError(f"Modo de ensamblaje desconocido: {mode}")

    try:
        result = _combine(to_manifold(base_v, base_f, repair=False),
                           to_manifold(other_v, other_f, repair=False))
    except Exception as e:
        print(f"Assembly boolean failed: {e}. Retrying with repaired meshes...")
        try:
            result = _combine(to_manifold(base_v, base_f, repair=True),
                               to_manifold(other_v, other_f, repair=True))
        except Exception as e2:
            raise RuntimeError(f"Assembly boolean failed even after repairing: {e2}")

    return from_manifold(result)
