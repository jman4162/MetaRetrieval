"""Solve the loop and wire cell with EdgeFEM: python edgefem_loop.py continuous|cut out.json.

About 41 s and 7 GB per frequency on the mesh used. The error comes from the metal edges, in
proportion to the size of the elements there, and from how fast the elements grow away from them.
"""

import json
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import gmsh
import loop_geometry as cell
import numpy as np
import pyedgefem as em

AIR = 6.0  # mm between each port and the slab
EDGE, GROWTH, LARGEST = 0.02, 0.4, 0.7  # element size at metal edges, its slope, its limit
WORKERS = 2
FREQUENCY = np.concatenate(  # GHz, dense around the resonance
    [
        np.linspace(3, 5, 5),
        [5.4, 5.7],
        np.linspace(5.85, 6.65, 9),
        np.linspace(6.8, 7.4, 4),
        [8, 9],
    ]
)


def build(path, wire, edge=EDGE, growth=GROWTH, largest=LARGEST):
    """Mesh the cell. Ports 1 and 2, conducting walls 5, metal 9, slab 101."""
    occ, model = gmsh.model.occ, gmsh.model
    height, depth, side = cell.HEIGHT, cell.DEPTH, cell.SIDE
    width, near, far = cell.SLAB + 2 * side, side, side + cell.SLAB
    volumes = [
        occ.addBox(0, 0, 0, height, width, AIR),
        occ.addBox(0, near, AIR, height, cell.SLAB, depth),
        occ.addBox(0, 0, AIR + depth, height, width, AIR),
        occ.addBox(0, 0, AIR, height, side, depth),
        occ.addBox(0, far, AIR, height, side, depth),
    ]

    def sheet(rectangle, y):
        x0, z0, x1, z1 = rectangle
        tag = occ.addRectangle(x0, z0 + AIR + depth / 2, 0, x1 - x0, z1 - z0)
        occ.rotate([(2, tag)], 0, 0, 0, 1, 0, 0, np.pi / 2)
        occ.translate([(2, tag)], 0, y, 0)
        return 2, tag

    parts = [sheet(r, near) for r in cell.loop()]
    metal = occ.fuse(parts[:1], parts[1:])[0] + [sheet(r, far) for r in cell.wire(wire)]
    _, pieces = occ.fragment([(3, v) for v in volumes], metal)
    occ.synchronize()
    slab = [tag for dim, tag in pieces[1] if dim == 3]
    air = [tag for _, tag in model.getEntities(3) if tag not in slab]
    model.addPhysicalGroup(3, slab, 101)
    model.addPhysicalGroup(3, air, 100)
    sheets = sorted({t for p in pieces[len(volumes) :] for dim, t in p if dim == 2})
    faces = {1: [], 2: [], 5: [], 9: sheets}
    for _, face in model.getEntities(2):
        x, _, z = occ.getCenterOfMass(2, face)
        if min(z, abs(z - 2 * AIR - depth)) < 1e-6:
            faces[1 if z < AIR else 2].append(face)
        elif min(abs(x), abs(x - height)) < 1e-6:
            faces[5].append(face)
    for tag, members in faces.items():
        model.addPhysicalGroup(2, members, tag)

    rims = model.getBoundary([(2, s) for s in sheets], combined=True, oriented=False)
    field = model.mesh.field
    distance, size = field.add("Distance"), field.add("MathEval")
    field.setNumbers(distance, "CurvesList", sorted({abs(tag) for _, tag in rims}))
    field.setNumber(distance, "Sampling", 120)
    field.setString(size, "F", f"{edge}+{growth}*F{distance}")
    field.setAsBackgroundMesh(size)
    for source in ("ExtendFromBoundary", "FromPoints", "FromCurvature"):
        gmsh.option.setNumber(f"Mesh.MeshSize{source}", 0)
    gmsh.option.setNumber("Mesh.MeshSizeMax", largest)
    gmsh.option.setNumber("Mesh.MshFileVersion", 2.2)
    gmsh.option.setNumber("Mesh.ScalingFactor", 1e-3)
    model.mesh.generate(3)
    gmsh.write(path)
    return len(model.mesh.getElementsByType(4)[0])


def solve(job):
    """S-matrix at one frequency in GHz, at the ports."""
    path, f = job
    mesh = em.load_gmsh(path)
    walls = em.build_edge_pec(mesh, 5)
    for edge in em.build_edge_pec(mesh, 9).dirichlet_edges:
        walls.add_pec_edge(edge)
    p = em.MaxwellParams()
    p.omega = 2e9 * np.pi * f
    p.eps_r_regions = {101: cell.EPS_R * (1 - 1j * cell.TAN_D)}
    options = em.SolveOptions()
    options.use_direct = True
    ports = [em.build_tem_port(mesh, tag, np.array([1.0, 0, 0])) for tag in (1, 2)]
    return np.array(em.calculate_sparams_eigenmode(mesh, p, walls, ports, options))


def write(out, f, s, elements):
    """Move the planes to the faces of the slab and store the curve."""
    s = s * np.exp(2j * 2e9 * np.pi * f / 299792458.0 * AIR * 1e-3)[:, None, None]
    s = np.round(s, 7)
    mesh = f"{elements} tetrahedra, {EDGE} mm at metal edges, growing by {GROWTH} per mm"
    data = {
        "solver": "EdgeFEM, branch feat/tem-and-floquet-ports, first-order edge elements",
        "mesh": mesh,
        "frequency_ghz": np.round(f, 6).tolist(),
        "s": {"re": s.real.tolist(), "im": s.imag.tolist()},
    }
    Path(out).write_text(json.dumps(data) + "\n", encoding="utf-8")


def main(wire, out):
    """Mesh once and solve every frequency."""
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    with tempfile.TemporaryDirectory() as folder:
        path = f"{folder}/cell.msh"
        elements = build(path, wire)
        gmsh.finalize()
        with ProcessPoolExecutor(WORKERS) as pool:
            s = np.array(list(pool.map(solve, [(path, f) for f in FREQUENCY])))
    write(out, FREQUENCY, s, elements)


if __name__ == "__main__":
    main(*sys.argv[1:])
