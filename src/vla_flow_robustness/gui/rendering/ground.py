"""Putting MuJoCo's real floor back into the 3D viewport.

``mjviser`` replaces every plane geom with an infinite grey grid. In ``libero_object`` there is no table, so that
plane is the surface every object sits on and its wood texture is most of what the policy's cameras see. Each textured
plane is drawn again as a textured quad at the viser node name mjviser used, which replaces the grid by name.

MuJoCo repeats a ``texuniform`` plane's texture ``texrepeat / 2`` times per metre (sizes are half-extents): a
top-down render of LIBERO's floor measured a period of 0.668 m against 0.667 m predicted.
"""

from __future__ import annotations

import mujoco
import numpy as np
import trimesh
import trimesh.visual.material
import viser.transforms as vtf
from mjviser.conversions import _extract_texture_image, _get_texture_id, get_body_name

#: mjviser's extent for an infinite plane (``geom_size`` 0), matched so the ground keeps its size.
INFINITE_EXTENT = 20.0


def textured_plane_geoms(model) -> list[int]:
    """Plane geoms carrying a 2D texture (a cube map has no single image to lay down)."""
    role = int(mujoco.mjtTextureRole.mjTEXROLE_RGB)
    out = []
    for geom in range(model.ngeom):
        if model.geom_type[geom] != mujoco.mjtGeom.mjGEOM_PLANE:
            continue
        matid = int(model.geom_matid[geom])
        if matid < 0:
            continue
        texid = int(model.mat_texid[matid, role])
        if texid < 0:
            texid = int(model.mat_texid[matid, int(mujoco.mjtTextureRole.mjTEXROLE_RGBA)])
        # tex_type 0 is mjTEXTURE_2D
        if texid < 0 or int(model.tex_type[texid]) != 0:
            continue
        out.append(geom)
    return out


def plane_repeats(model, geom: int) -> tuple[float, float]:
    """How many times the texture tiles across the plane: per unit length if ``texuniform``, else per object."""
    matid = int(model.geom_matid[geom])
    repeat = np.asarray(model.mat_texrepeat[matid], dtype=float)
    if not bool(model.mat_texuniform[matid]):
        return float(repeat[0]), float(repeat[1])
    size = np.asarray(model.geom_size[geom][:2], dtype=float)
    size = np.where(size > 0, size, INFINITE_EXTENT / 2.0)
    return float(repeat[0] * size[0]), float(repeat[1] * size[1])


def plane_mesh(model, geom: int):
    """A textured quad matching one MuJoCo plane geom, in the geom's own frame."""
    matid = int(model.geom_matid[geom])
    image = _extract_texture_image(model, _get_texture_id(model, matid))
    if image is None:
        return None

    size = np.asarray(model.geom_size[geom][:2], dtype=float)
    hx, hy = np.where(size > 0, size, INFINITE_EXTENT / 2.0)
    vertices = np.array([[-hx, -hy, 0.0], [hx, -hy, 0.0], [hx, hy, 0.0], [-hx, hy, 0.0]])
    faces = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int64)  # counter-clockwise from +z, so the face points up
    uv = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]) * plane_repeats(model, geom)

    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    mesh.visual = trimesh.visual.TextureVisuals(
        uv=uv,
        material=trimesh.visual.material.PBRMaterial(
            baseColorFactor=np.asarray(model.mat_rgba[matid], dtype=float),
            baseColorTexture=image,
            metallicFactor=float(model.mat_metallic[matid])
            if model.mat_metallic[matid] >= 0 else 0.0,
            roughnessFactor=float(model.mat_roughness[matid]),
        ),
    )
    return mesh


def node_name(model, geom: int) -> str:
    """The viser path mjviser gave this plane's grid, so ours replaces it."""
    body = get_body_name(model, int(model.geom_bodyid[geom]))
    name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom)
    return f"/fixed_bodies/{body}/{name}"


def draw_textured_planes(server, model, data) -> list:
    """Replace every textured plane's mjviser grid with the real surface.

    Posed from the world-frame ``geom_xpos`` / ``geom_xmat``, not the body-local ``geom_pos`` mjviser's grid uses.
    """
    handles = []
    for geom in textured_plane_geoms(model):
        mesh = plane_mesh(model, geom)
        if mesh is None:
            continue
        rotation = np.asarray(data.geom_xmat[geom], dtype=float).reshape(3, 3)
        handles.append(server.scene.add_mesh_trimesh(
            node_name(model, geom),
            mesh,
            position=tuple(np.asarray(data.geom_xpos[geom], dtype=float)),
            wxyz=tuple(vtf.SO3.from_matrix(rotation).wxyz),
            cast_shadow=False,
            receive_shadow=0.2,
        ))
    return handles
