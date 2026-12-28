# PTFE plates measured in five waveguide bands

3 mm PTFE, two-port S-parameters. The files here keep every 40th point of the
originals and are otherwise unchanged; `make.py` writes them.

Source: Tomáš Zálabský, Drahomír Čadek, Fatima Hassouna, Jiří Tuček, Tomáš Lapka
and Dušan Kopecký, *Dataset for article Measurement and Simulation of Broadband
Radar Absorption Properties of Polypyrrole Nanotubes and Their Carbonaceous
Analogues*, Zenodo, 2025, <https://doi.org/10.5281/zenodo.15357037>,
`2024_06_26_CIDET_VO2_SPARAM_PTFE.zip`. License:
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

Two things to know before using them:

- The original named WR248 covers 2.6 to 3.95 GHz, the band of WR-284, and only
  that width gives a permittivity near 2. It is called `wr284` here.
- S11 and S22 are recorded with the opposite sign from the usual one, in which a
  short circuit reads -1. `metaretrieval` reports this.
