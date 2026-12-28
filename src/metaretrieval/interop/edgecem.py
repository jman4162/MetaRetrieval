"""Layers for EdgeCEM's radomes and dielectric walls."""

from __future__ import annotations

from collections.abc import Collection
from typing import TYPE_CHECKING

from metaretrieval.interop.dielectric import DielectricLayer, as_dielectric
from metaretrieval.result import RetrievalResult

if TYPE_CHECKING:
    from edgecem.layers import Layer


def layer(
    source: RetrievalResult | DielectricLayer,
    *,
    band: tuple[float, float] | None = None,
    force: Collection[str] = (),
) -> Layer:
    """Return ``edgecem.layers.Layer``. Its name carries the origin and anything forced.

    See ``as_dielectric`` for what is refused.
    """
    from edgecem.layers import Layer

    plain = (
        source
        if isinstance(source, DielectricLayer)
        else as_dielectric(source, band=band, force=force)
    )
    return Layer(plain.thickness, plain.eps_r, plain.loss_tangent, plain.label)
