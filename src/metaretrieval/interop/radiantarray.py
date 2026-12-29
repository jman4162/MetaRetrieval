"""Layers for radiantarray's stacks."""

from __future__ import annotations

from collections.abc import Collection
from typing import TYPE_CHECKING

from metaretrieval.interop.dielectric import DielectricLayer, as_dielectric
from metaretrieval.result import RetrievalResult

if TYPE_CHECKING:
    from radiantarray.stack import Layer


def layer(
    source: RetrievalResult | DielectricLayer,
    *,
    band: tuple[float, float] | None = None,
    force: Collection[str] = (),
) -> Layer:
    """Return ``radiantarray.stack.Layer``.

    That class has no field for a comment. To keep the origin of the numbers, and anything
    forced, save the ``DielectricLayer`` from ``as_dielectric`` and pass it here.
    """
    from radiantarray.stack import Layer

    plain = (
        source
        if isinstance(source, DielectricLayer)
        else as_dielectric(source, band=band, force=force)
    )
    if plain.forced and not isinstance(source, DielectricLayer):
        raise ValueError(
            "radiantarray's layer cannot record what was forced. Call as_dielectric() with force, "
            "save it, and pass that object."
        )
    return Layer(plain.thickness, plain.eps_r, plain.loss_tangent)
