"""Solve homogeneous slabs with EdgeFEM: python edgefem_slabs.py slabs-edgefem.json."""

import itertools
import json
import os
import sys
import tempfile
from pathlib import Path

import gmsh
import numpy as np
import pyedgefem as em

WIDTH, AIR, THICKNESS = 4.0, 6.0, 3.0  # mm
MESH = 1.0
FREQUENCY = np.linspace(4, 10, 13)  # GHz
MATERIALS = [
    (4, 1),
    (4 - 0.4j, 1),
    (1, 4),
    (2, 2),
    (3 - 0.3j, 1.5 - 0.15j),
    (-2 - 0.1j, 1),
    (-2 - 0.1j, -1.5 - 0.1j),
]


def build(path):
    """Air, slab, air in a square box. Ports 1 and 2, conducting walls 5, slab 101."""
    occ, model = gmsh.model.occ, gmsh.model
    z = np.cumsum([0, AIR, THICKNESS, AIR])
    boxes = [occ.addBox(0, 0, a, WIDTH, WIDTH, b - a) for a, b in itertools.pairwise(z)]
    occ.fragment([(3, boxes[0])], [(3, b) for b in boxes[1:]])
    occ.synchronize()
    for i, (_, v) in enumerate(
        sorted(model.getEntities(3), key=lambda e: occ.getCenterOfMass(*e)[2])
    ):
        model.addPhysicalGroup(3, [v], 100 + i)
    faces = {1: [], 2: [], 5: []}
    for _, face in model.getEntities(2):
        x, _, at = occ.getCenterOfMass(2, face)
        if abs(at) < 1e-6 or abs(at - z[-1]) < 1e-6:
            faces[1 if at < 1 else 2].append(face)
        elif min(abs(x), abs(x - WIDTH)) < 1e-6:
            faces[5].append(face)
    for tag, members in faces.items():
        model.addPhysicalGroup(2, members, tag)
    for option, value in (("MeshSizeMin", MESH), ("MeshSizeMax", MESH), ("ScalingFactor", 1e-3)):
        gmsh.option.setNumber(f"Mesh.{option}", value)
    gmsh.option.setNumber("Mesh.MshFileVersion", 2.2)
    model.mesh.generate(3)
    gmsh.write(path)


def main(out):
    """Mesh once, solve every material at every frequency."""
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    handle, path = tempfile.mkstemp(suffix=".msh")
    os.close(handle)
    build(path)
    elements = len(gmsh.model.mesh.getElementsByType(4)[0])
    gmsh.finalize()
    mesh = em.load_gmsh(path)
    Path(path).unlink()
    walls = em.build_edge_pec(mesh, 5)
    ports = [em.build_tem_port(mesh, tag, np.array([1.0, 0, 0])) for tag in (1, 2)]
    options = em.SolveOptions()
    options.use_direct = True
    cases = []
    for eps, mu in MATERIALS:
        s = []
        for f in FREQUENCY:
            p = em.MaxwellParams()
            p.omega = 2e9 * np.pi * f
            p.eps_r_regions, p.mu_r_regions = {101: complex(eps)}, {101: complex(mu)}
            s.append(em.calculate_sparams_eigenmode(mesh, p, walls, ports, options))
        s = np.round(np.array(s), 9)
        parts = {"re": s.real.tolist(), "im": s.imag.tolist()}
        eps, mu = complex(eps), complex(mu)
        cases.append({"epsilon": [eps.real, eps.imag], "mu": [mu.real, mu.imag], "s": parts})
    data = {
        "solver": "EdgeFEM, branch feat/tem-and-floquet-ports, first-order edge elements",
        "mesh": f"{elements} tetrahedra, {MESH:g} mm",
        "thickness_mm": THICKNESS,
        "air_mm": [AIR, AIR],
        "frequency_ghz": FREQUENCY.tolist(),
        "cases": cases,
    }
    Path(out).write_text(json.dumps(data) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1])
