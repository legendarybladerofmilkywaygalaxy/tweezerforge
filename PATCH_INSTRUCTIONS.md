# Patch instructions

Use this folder as a **new cleaned package repository** named something like `tweezerforge`. Do not overwrite the raw experimentally tested repository unless you intentionally want to merge the two.

The existing raw workflow can stay here:

```text
https://github.com/legendarybladerofmilkywaygalaxy/holography
```

## Recommended: create a new GitHub repository

Create a new empty GitHub repo named:

```text
tweezerforge
```

Then from the parent directory of this package:

```bash
cd tweezerforge_package
python -m pip install -e ".[dev]"
pytest

git init
git add .
git commit -m "Initial TweezerForge package"
git branch -M main
git remote add origin git@github.com:legendarybladerofmilkywaygalaxy/tweezerforge.git
git push -u origin main
```

If you use HTTPS instead of SSH:

```bash
git remote add origin https://github.com/legendarybladerofmilkywaygalaxy/tweezerforge.git
```

## Alternative: copy into an existing repo

If you later choose to integrate this into another repository, copy these paths into that repo root:

```text
README.md
pyproject.toml
src/
examples/
tests/
docs/
reports/
.github/workflows/ci.yml
.gitignore
```

Then run:

```bash
python -m pip install -e ".[dev]"
pytest
git status
```

## Suggested GitHub repo description

```text
SLM computational holography for optical tweezer arrays, bottle beams, interleaved neutral-atom trap layouts, and Zernike aberration correction.
```

## Suggested topics

```text
computer-generated-holography, spatial-light-modulator, optical-tweezers, bottle-beams, neutral-atoms, quantum-computing, pytorch, fourier-optics, zernike, phase-retrieval
```

## Relationship to the raw experimental repo

The README status section links to the raw experimentally tested code. Keep that link if you want readers to see both layers:

- `tweezerforge`: cleaned, installable, documented package.
- `holography`: raw experimental workflow and notebooks.

## Final preview checklist

Before pushing, preview `README.md` locally in VS Code or on GitHub and check that these figures load:

- `docs/assets/bottle_beam_report_figure.png`
- `docs/assets/interleaved_target_experiment.png`
- `docs/assets/fast_readout_traps_report.png`
- `docs/assets/zernike_bayes_report_results.png`
- `docs/assets/additional_bottle_experiments_report.png`

The full report is included at:

```text
reports/slm_computational_holography_full_report.pdf
```
