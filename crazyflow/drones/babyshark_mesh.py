"""Generate the Babyshark 260 visual meshes used by MuJoCo.

The geometry is an independently authored, reference-driven illustration rather
than manufacturer CAD. Coordinates use Crazyflow's forward-left-up body frame
in metres and keep the simulator's existing rotor and control-surface locations.
The aerodynamic and collision models remain independent of these visual meshes.
"""

from __future__ import annotations

import struct
from pathlib import Path
from typing import Iterable

import numpy as np


# Span stations for one half of the swept main wing. Values are
# (absolute y, leading x, trailing x, centre z, maximum half-thickness).
WING_SECTIONS = np.array(
    [
        [0.00, 0.190, -0.215, 0.025, 0.046],
        [0.22, 0.165, -0.205, 0.027, 0.043],
        [0.62, 0.075, -0.215, 0.035, 0.032],
        [0.98, -0.020, -0.238, 0.047, 0.022],
        [1.17, -0.095, -0.255, 0.057, 0.014],
        [1.25, -0.180, -0.202, 0.062, 0.006],
    ],
    dtype=float,
)


class Mesh:
    """Small deterministic triangle-mesh builder with no optional dependencies."""

    def __init__(self) -> None:
        self.triangles: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []

    def triangle(self, a: Iterable[float], b: Iterable[float], c: Iterable[float]) -> None:
        self.triangles.append(tuple(np.asarray(point, dtype=float) for point in (a, b, c)))

    def quad(
        self,
        a: Iterable[float],
        b: Iterable[float],
        c: Iterable[float],
        d: Iterable[float],
    ) -> None:
        self.triangle(a, b, c)
        self.triangle(a, c, d)

    def write_stl(self, path: Path, description: str) -> None:
        data = bytearray(description.encode("ascii")[:80].ljust(80, b" "))
        data.extend(struct.pack("<I", len(self.triangles)))
        for vertices in self.triangles:
            a, b, c = vertices
            normal = np.cross(b - a, c - a)
            length = np.linalg.norm(normal)
            if length > 1e-12:
                normal /= length
            else:
                normal[:] = 0.0
            data.extend(struct.pack("<12fH", *normal, *a, *b, *c, 0))
        path.write_bytes(data)


def _add_elliptical_loft(mesh: Mesh, sections: Iterable[Iterable[float]], sides: int = 32) -> None:
    """Add a body whose cross-sections are ``x, centre_y, centre_z, radius_y, radius_z``."""
    section_array = np.asarray(tuple(sections), dtype=float)
    rings: list[np.ndarray] = []
    angles = np.linspace(0.0, 2.0 * np.pi, sides, endpoint=False)
    for x, centre_y, centre_z, radius_y, radius_z in section_array:
        rings.append(
            np.column_stack(
                (
                    np.full(sides, x),
                    centre_y + radius_y * np.cos(angles),
                    centre_z + radius_z * np.sin(angles),
                )
            )
        )

    for first, second in zip(rings[:-1], rings[1:], strict=True):
        for index in range(sides):
            following = (index + 1) % sides
            mesh.quad(first[index], second[index], second[following], first[following])

    # The end sections use zero radii; close the small numerical rings explicitly.
    for ring, reverse in ((rings[0], True), (rings[-1], False)):
        centre = ring.mean(axis=0)
        for index in range(sides):
            following = (index + 1) % sides
            if reverse:
                mesh.triangle(centre, ring[following], ring[index])
            else:
                mesh.triangle(centre, ring[index], ring[following])


def _wing_profile(section: np.ndarray, chord_samples: int = 10) -> tuple[np.ndarray, np.ndarray]:
    y, leading, trailing, centre_z, half_thickness = section
    fraction = np.linspace(0.0, 1.0, chord_samples)
    x = trailing + fraction * (leading - trailing)
    # A small finite edge thickness avoids flickering coincident faces in the viewer.
    thickness = half_thickness * (0.14 + 0.86 * np.sin(np.pi * fraction))
    camber = 0.006 * np.sin(np.pi * fraction)
    common = np.column_stack((x, np.full_like(x, y)))
    upper = np.column_stack((common, centre_z + camber + thickness))
    lower = np.column_stack((common, centre_z + camber - thickness))
    return upper, lower


def _add_half_wing(mesh: Mesh, side: float) -> None:
    profiles = []
    for section in WING_SECTIONS:
        signed_section = section.copy()
        signed_section[0] *= side
        profiles.append(_wing_profile(signed_section))

    for (upper_a, lower_a), (upper_b, lower_b) in zip(profiles[:-1], profiles[1:], strict=True):
        for index in range(len(upper_a) - 1):
            mesh.quad(upper_a[index], upper_a[index + 1], upper_b[index + 1], upper_b[index])
            mesh.quad(lower_a[index], lower_b[index], lower_b[index + 1], lower_a[index + 1])
        mesh.quad(upper_a[0], upper_b[0], lower_b[0], lower_a[0])
        mesh.quad(upper_a[-1], lower_a[-1], lower_b[-1], upper_b[-1])

    for upper, lower in (profiles[0], profiles[-1]):
        for index in range(len(upper) - 1):
            mesh.quad(upper[index], lower[index], lower[index + 1], upper[index + 1])


def _add_tube(mesh: Mesh, start: Iterable[float], end: Iterable[float], radius: float) -> None:
    """Add a capped circular tube between arbitrary points."""
    start_array, end_array = np.asarray(start, dtype=float), np.asarray(end, dtype=float)
    direction = end_array - start_array
    direction /= np.linalg.norm(direction)
    reference = np.eye(3)[np.argmin(np.abs(direction))]
    basis_a = np.cross(direction, reference)
    basis_a /= np.linalg.norm(basis_a)
    basis_b = np.cross(direction, basis_a)
    angles = np.linspace(0.0, 2.0 * np.pi, 12, endpoint=False)
    ring_start = np.array(
        [start_array + radius * (np.cos(a) * basis_a + np.sin(a) * basis_b) for a in angles]
    )
    ring_end = np.array(
        [end_array + radius * (np.cos(a) * basis_a + np.sin(a) * basis_b) for a in angles]
    )
    for index in range(len(angles)):
        following = (index + 1) % len(angles)
        mesh.quad(ring_start[index], ring_end[index], ring_end[following], ring_start[following])
        mesh.triangle(start_array, ring_start[following], ring_start[index])
        mesh.triangle(end_array, ring_end[index], ring_end[following])


def _add_fin(
    mesh: Mesh,
    root: Iterable[float],
    tip: Iterable[float],
    root_chord: tuple[float, float],
    tip_chord: tuple[float, float],
    half_thickness: float,
) -> None:
    """Add a tapered tail surface; chord pairs are ``(leading_x, trailing_x)``."""
    root_array, tip_array = np.asarray(root, dtype=float), np.asarray(tip, dtype=float)
    span = tip_array - root_array
    normal = np.cross(np.array([1.0, 0.0, 0.0]), span)
    normal /= np.linalg.norm(normal)
    offset = half_thickness * normal
    centre = np.array(
        [
            (root_chord[0], root_array[1], root_array[2]),
            (root_chord[1], root_array[1], root_array[2]),
            (tip_chord[1], tip_array[1], tip_array[2]),
            (tip_chord[0], tip_array[1], tip_array[2]),
        ]
    )
    positive, negative = centre + offset, centre - offset
    mesh.quad(*positive)
    mesh.quad(*negative[::-1])
    for index in range(4):
        following = (index + 1) % 4
        mesh.quad(positive[index], negative[index], negative[following], positive[following])


def _add_airframe(mesh: Mesh) -> None:
    # Blended, tapered fuselage with a round nose at +X and a pusher fairing at -X.
    _add_elliptical_loft(
        mesh,
        [
            (0.535, 0.0, 0.010, 0.000, 0.000),
            (0.485, 0.0, 0.015, 0.052, 0.052),
            (0.330, 0.0, 0.020, 0.105, 0.085),
            (0.080, 0.0, 0.018, 0.145, 0.115),
            (-0.180, 0.0, 0.025, 0.125, 0.100),
            (-0.380, 0.0, 0.032, 0.085, 0.075),
            (-0.505, 0.0, 0.040, 0.030, 0.035),
            (-0.525, 0.0, 0.040, 0.000, 0.000),
        ],
    )

    _add_half_wing(mesh, 1.0)
    _add_half_wing(mesh, -1.0)

    # Slender lift-motor booms with tapered ends, centred on the existing rotors.
    for side in (-1.0, 1.0):
        _add_elliptical_loft(
            mesh,
            [
                (0.455, side * 0.400, 0.061, 0.000, 0.000),
                (0.415, side * 0.400, 0.061, 0.024, 0.022),
                (-0.650, side * 0.400, 0.066, 0.024, 0.022),
                (-0.710, side * 0.400, 0.070, 0.000, 0.000),
            ],
            sides=20,
        )

        # Small aerodynamic pods beneath all four animated motor hubs.
        for x in (0.353, -0.447):
            _add_elliptical_loft(
                mesh,
                [
                    (x + 0.045, side * 0.400, 0.062, 0.000, 0.000),
                    (x + 0.022, side * 0.400, 0.062, 0.036, 0.026),
                    (x - 0.022, side * 0.400, 0.062, 0.036, 0.026),
                    (x - 0.045, side * 0.400, 0.062, 0.000, 0.000),
                ],
                sides=16,
            )

    # Raised arch tail: two swept diagonal stabilizers and a narrow top bridge.
    _add_fin(
        mesh,
        root=(-0.80, 0.405, 0.075),
        tip=(-0.82, 0.135, 0.365),
        root_chord=(-0.690, -0.910),
        tip_chord=(-0.720, -0.950),
        half_thickness=0.012,
    )
    _add_fin(
        mesh,
        root=(-0.80, -0.405, 0.075),
        tip=(-0.82, -0.135, 0.365),
        root_chord=(-0.690, -0.910),
        tip_chord=(-0.720, -0.950),
        half_thickness=0.012,
    )
    _add_fin(
        mesh,
        root=(-0.82, -0.145, 0.365),
        tip=(-0.82, 0.145, 0.365),
        root_chord=(-0.720, -0.950),
        tip_chord=(-0.720, -0.950),
        half_thickness=0.010,
    )

    # Four light, swept landing legs and short feet, as in the reference photograph.
    for side in (-1.0, 1.0):
        for upper_x, lower_x in ((0.245, 0.155), (-0.215, -0.325)):
            upper = np.array((upper_x, side * 0.095, -0.055))
            lower = np.array((lower_x, side * 0.205, -0.285))
            _add_tube(mesh, upper, lower, 0.010)
            _add_tube(
                mesh,
                lower + np.array((-0.030, 0.0, 0.0)),
                lower + np.array((0.060, 0.0, 0.0)),
                0.009,
            )


def write_mesh(path: Path) -> None:
    """Write the deterministic binary airframe STL."""
    airframe = Mesh()
    _add_airframe(airframe)
    airframe.write_stl(path, "Original Babyshark 260 reference-style airframe; MIT licensed")


if __name__ == "__main__":
    write_mesh(Path(__file__).parent / "assets/babyshark/babyshark.stl")
