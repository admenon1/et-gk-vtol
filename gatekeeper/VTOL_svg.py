"""Export the complete Babyshark MuJoCo visual model as an editable SVG."""

from pathlib import Path
import os

CACHE_DIRECTORY = Path("recorded/.matplotlib")
CACHE_DIRECTORY.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(CACHE_DIRECTORY.resolve()))

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import mujoco
import numpy as np
import trimesh


MODEL_PATH = Path("crazyflow/drones/babyshark.xml")
OUTPUT_PATH = Path("recorded/babyshark.svg")

# SVG camera controls.
ELEVATION = 24.0
AZIMUTH = -58.0
ROLL = 0.0

BACKGROUND_TRANSPARENT = True

# Optional rotor orientations in radians.
ROTOR_ANGLES = {
    "rotor0": 0.25,
    "rotor1": -0.35,
    "rotor2": 0.75,
    "rotor3": -0.65,
    "rotor4": 0.45,
}

# Optional control-surface deflections in radians.
SURFACE_ANGLES = {
    "elevator": 0.0,
    "aileron_left": 0.0,
    "aileron_right": 0.0,
    "rudder": 0.0,
}


def set_joint_positions(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    positions: dict[str, float],
) -> None:
    for name, value in positions.items():
        joint_id = mujoco.mj_name2id(
            model,
            mujoco.mjtObj.mjOBJ_JOINT,
            name,
        )
        if joint_id >= 0:
            data.qpos[model.jnt_qposadr[joint_id]] = value


def rgba_for_geom(
    model: mujoco.MjModel,
    geom_id: int,
) -> np.ndarray:
    material_id = model.geom_matid[geom_id]

    if material_id >= 0:
        rgba = model.mat_rgba[material_id]
    else:
        rgba = model.geom_rgba[geom_id]

    return np.asarray(rgba, dtype=float)


def mesh_geometry(
    model: mujoco.MjModel,
    geom_id: int,
) -> tuple[np.ndarray, np.ndarray]:
    mesh_id = model.geom_dataid[geom_id]

    vertex_start = model.mesh_vertadr[mesh_id]
    vertex_count = model.mesh_vertnum[mesh_id]
    face_start = model.mesh_faceadr[mesh_id]
    face_count = model.mesh_facenum[mesh_id]

    vertices = np.asarray(
        model.mesh_vert[
            vertex_start:vertex_start + vertex_count
        ],
        dtype=float,
    )
    faces = np.asarray(
        model.mesh_face[
            face_start:face_start + face_count
        ],
        dtype=int,
    )

    return vertices, faces


def primitive_geometry(
    geom_type: int,
    size: np.ndarray,
) -> tuple[np.ndarray, np.ndarray] | None:
    if geom_type == mujoco.mjtGeom.mjGEOM_BOX:
        mesh = trimesh.creation.box(
            extents=2.0 * size,
        )
    elif geom_type == mujoco.mjtGeom.mjGEOM_SPHERE:
        mesh = trimesh.creation.icosphere(
            subdivisions=2,
            radius=size[0],
        )
    elif geom_type == mujoco.mjtGeom.mjGEOM_ELLIPSOID:
        mesh = trimesh.creation.icosphere(
            subdivisions=2,
            radius=1.0,
        )
        mesh.vertices *= size
    elif geom_type == mujoco.mjtGeom.mjGEOM_CYLINDER:
        mesh = trimesh.creation.cylinder(
            radius=size[0],
            height=2.0 * size[1],
            sections=32,
        )
    else:
        return None

    return (
        np.asarray(mesh.vertices, dtype=float),
        np.asarray(mesh.faces, dtype=int),
    )


def shade_triangles(
    triangles: np.ndarray,
    rgba: np.ndarray,
) -> np.ndarray:
    """Apply simple vector-compatible directional lighting."""
    edge_a = triangles[:, 1] - triangles[:, 0]
    edge_b = triangles[:, 2] - triangles[:, 0]
    normals = np.cross(edge_a, edge_b)
    normals /= np.maximum(
        np.linalg.norm(normals, axis=1, keepdims=True),
        1e-12,
    )

    light_direction = np.array(
        [0.35, -0.45, 0.82],
        dtype=float,
    )
    light_direction /= np.linalg.norm(light_direction)

    intensity = 0.42 + 0.58 * np.clip(
        normals @ light_direction,
        0.0,
        1.0,
    )

    colors = np.empty(
        (len(triangles), 4),
        dtype=float,
    )
    colors[:, :3] = np.clip(
        rgba[:3] * intensity[:, None],
        0.0,
        1.0,
    )
    colors[:, 3] = rgba[3]

    return colors


def export_babyshark_svg() -> None:
    model = mujoco.MjModel.from_xml_path(
        str(MODEL_PATH.resolve())
    )
    data = mujoco.MjData(model)

    set_joint_positions(model, data, ROTOR_ANGLES)
    set_joint_positions(model, data, SURFACE_ANGLES)
    mujoco.mj_forward(model, data)

    geometries: list[
        tuple[np.ndarray, np.ndarray]
    ] = []

    for geom_id in range(model.ngeom):
        # Visual geoms use group 2. Collision boxes use group 3.
        if model.geom_group[geom_id] != 2:
            continue

        body_name = (
            mujoco.mj_id2name(
                model,
                mujoco.mjtObj.mjOBJ_BODY,
                model.geom_bodyid[geom_id],
            )
            or ""
        )

        # The XML includes a duplicate fused airframe for MJX.
        if body_name.endswith("_fused"):
            continue

        geom_type = model.geom_type[geom_id]

        if geom_type == mujoco.mjtGeom.mjGEOM_MESH:
            local_geometry = mesh_geometry(
                model,
                geom_id,
            )
        else:
            local_geometry = primitive_geometry(
                geom_type,
                np.asarray(
                    model.geom_size[geom_id],
                    dtype=float,
                ),
            )

        if local_geometry is None:
            continue

        vertices, faces = local_geometry

        rotation = np.asarray(
            data.geom_xmat[geom_id],
            dtype=float,
        ).reshape(3, 3)
        translation = np.asarray(
            data.geom_xpos[geom_id],
            dtype=float,
        )

        world_vertices = (
            vertices @ rotation.T + translation
        )
        triangles = world_vertices[faces]

        geometries.append(
            (
                triangles,
                rgba_for_geom(model, geom_id),
            )
        )

    all_points = np.concatenate(
        [
            triangles.reshape(-1, 3)
            for triangles, _ in geometries
        ]
    )

    minimum = all_points.min(axis=0)
    maximum = all_points.max(axis=0)
    center = 0.5 * (minimum + maximum)
    radius = 0.55 * np.max(maximum - minimum)

    figure = plt.figure(figsize=(10, 7))
    axis = figure.add_subplot(
        111,
        projection="3d",
    )

    for triangles, rgba in geometries:
        axis.add_collection3d(
            Poly3DCollection(
                triangles,
                facecolors=shade_triangles(
                    triangles,
                    rgba,
                ),
                edgecolor="none",
                linewidth=0.0,
                rasterized=False,
            )
        )

    axis.set_xlim(
        center[0] - radius,
        center[0] + radius,
    )
    axis.set_ylim(
        center[1] - radius,
        center[1] + radius,
    )
    axis.set_zlim(
        center[2] - radius,
        center[2] + radius,
    )
    axis.set_box_aspect((1, 1, 1))
    axis.set_proj_type("ortho")
    axis.view_init(
        elev=ELEVATION,
        azim=AZIMUTH,
        roll=ROLL,
    )
    axis.set_axis_off()

    figure.patch.set_alpha(
        0.0 if BACKGROUND_TRANSPARENT else 1.0
    )

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )
    figure.savefig(
        OUTPUT_PATH,
        format="svg",
        transparent=BACKGROUND_TRANSPARENT,
        bbox_inches="tight",
        pad_inches=0,
    )
    plt.close(figure)

    print(f"Saved complete VTOL SVG: {OUTPUT_PATH}")


if __name__ == "__main__":
    export_babyshark_svg()