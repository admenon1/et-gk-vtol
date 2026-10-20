"""Generate an original schematic lift-plus-cruise airframe from simple primitives.

This illustration is independently authored geometry, not a transformation or
copy of the upstream mesh. Dimensions match the simulator's documented span and
body coordinate system. Aerodynamic and collision models remain separate.
"""

import struct
from pathlib import Path

import numpy as np


def write_mesh(path: Path) -> None:
    """Write a deterministic binary STL under the repository's MIT license."""
    triangles = []

    def quad(points: list) -> None:
        a, b, c, d = np.asarray(points, dtype=float)
        triangles.extend(((a, b, c), (a, c, d)))

    def box(low: tuple, high: tuple) -> None:
        a, b, c = low
        x, y, z = high
        vertices = [
            (a, b, c),
            (x, b, c),
            (x, y, c),
            (a, y, c),
            (a, b, z),
            (x, b, z),
            (x, y, z),
            (a, y, z),
        ]
        for face in (
            (0, 3, 2, 1),
            (4, 5, 6, 7),
            (0, 1, 5, 4),
            (1, 2, 6, 5),
            (2, 3, 7, 6),
            (3, 0, 4, 7),
        ):
            quad([vertices[i] for i in face])

    # Ellipsoidal fuselage, with a rounded nose along +X.
    for i in range(20):
        for j in range(32):
            corners = []
            for u, v in ((i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)):
                theta, phi = np.pi * u / 20, 2 * np.pi * v / 32
                corners.append(
                    (
                        0.02 + 0.47 * np.cos(theta),
                        0.075 * np.sin(theta) * np.cos(phi),
                        0.01 + 0.09 * np.sin(theta) * np.sin(phi),
                    )
                )
            quad(corners)
    box((-0.23, -1.25, -0.015), (0.02, 1.25, 0.015))
    for y in (-0.4, 0.4):
        box((-0.90, y - 0.015, 0.0), (0.37, y + 0.015, 0.03))
        box((-0.91, y - 0.012, 0), (-0.79, y + 0.012, 0.31))
    box((-0.95, -0.44, 0.23), (-0.78, 0.44, 0.25))
    data = bytearray(b"Original schematic VTOL geometry; MIT licensed".ljust(80, b" "))
    data.extend(struct.pack("<I", len(triangles)))
    for vertices in triangles:
        a, b, c = np.asarray(vertices)
        normal = np.cross(b - a, c - a)
        length = np.linalg.norm(normal)
        if length:
            normal /= length
        data.extend(struct.pack("<12fH", *normal, *a, *b, *c, 0))
    path.write_bytes(data)


if __name__ == "__main__":
    write_mesh(Path(__file__).parent / "assets/babyshark/babyshark.stl")
