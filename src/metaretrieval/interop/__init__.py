"""Hand results to other packages, and refuse what they cannot hold.

``interop.edgecem`` and ``interop.radiantarray`` export a plain dielectric layer.
``interop.edgefem`` sets the material of a mesh region and reads S-parameters back. The other
packages are imported when a function needs them, not before.
"""

from metaretrieval.interop.dielectric import DielectricLayer, ExportRefused, as_dielectric

__all__ = ["DielectricLayer", "ExportRefused", "as_dielectric"]
