"""The loop and wire cell in millimetres, shared by both solvers.

x is vertical, along E and between conducting walls; y is across the slab, between magnetic
walls; z is the direction of travel. The slab is centred on y = 0 and z = 0.
"""

HEIGHT, SLAB, DEPTH = 2.8, 1.3, 5.4
SIDE = 2.05  # air between the slab and each magnetic wall
EPS_R, TAN_D = 4.4, 0.02
TRACE, GAP = 0.5, 1.0
LOW, HIGH = 0.15, 2.65  # of the loop, in x
HALF = 2.5  # half the length of the loop
CUT = 0.1  # between the cut wire and each wall


def loop() -> list[tuple[float, float, float, float]]:
    """Rectangles (x0, z0, x1, z1) of the loop, on the face y = -SLAB/2."""
    out = [(HIGH - TRACE, -HALF, HIGH, HALF)]
    for side in (-1, 1):

        def between(a: float, b: float, side: int = side) -> tuple[float, float]:
            return min(side * a, side * b), max(side * a, side * b)

        z0, z1 = between(HALF - TRACE, HALF)  # leg
        out.append((LOW, z0, HIGH, z1))
        z0, z1 = between(GAP / 2, HALF)  # open bar
        out.append((LOW, z0, LOW + TRACE, z1))
        z0, z1 = between(GAP / 2, GAP / 2 + TRACE)  # stub
        out.append((LOW, z0, HIGH - 2 * TRACE, z1))
    return out


def wire(kind: str) -> list[tuple[float, float, float, float]]:
    """Rectangle of the wire, on the face y = +SLAB/2: "continuous", "cut" or "none"."""
    if kind == "none":
        return []
    end = {"continuous": 0.0, "cut": CUT}[kind]
    return [(end, -TRACE / 2, HEIGHT - end, TRACE / 2)]
