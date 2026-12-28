"""Write the thinned files from the original archive: ``python make.py <unpacked folder>``."""

import re
import sys
from pathlib import Path

from metaretrieval import RectangularWaveguide, read_touchstone, write_touchstone

BANDS = {"WR248": "WR-284", "WR187": "WR-187", "WR137": "WR-137", "WR90": "WR-90", "WR62": "WR-62"}

for path in sorted(Path(sys.argv[1]).rglob("*PTFE*.s2p")):
    band = BANDS[re.search(r"WR\d+", path.name).group()]
    data = read_touchstone(path, RectangularWaveguide.standard(band)).select(every=40)
    note = f"every 40th point of {path.name}\nCC BY 4.0, doi:10.5281/zenodo.15357037, see README.md"
    out = Path(__file__).parent / f"{band.lower().replace('-', '')}.s2p"
    print(write_touchstone(out, data, comment=note))
