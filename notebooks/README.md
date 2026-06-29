# Notebook notes

The original project was notebook-heavy during exploration. This cleaned repository moves reusable logic into `src/tweezerforge/` and keeps notebooks as optional exploration artifacts.

Recommended notebook topics to keep here:

- `bayesianopt.ipynb`: Zernike-space metric optimization using camera feedback.
- `surfacecode.ipynb`: interleaved data/ancilla layout experiments for neutral-atom trap geometries.
- `bottle_beams.ipynb`: radial bottle-beam targets, line scans, and 3D plots.
- `uniformity_feedback.ipynb`: per-site Gaussian fitting and feedback convergence.

When a notebook becomes stable, move the reusable code into `src/tweezerforge/` and keep the notebook as a short reproducible demo.
