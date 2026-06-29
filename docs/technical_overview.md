# Technical overview

This document expands the README into a compact implementation map for TweezerForge.

## Optical model

The phase-only SLM controls the near-field phase of an incident beam:

```text
U_nf(x, y) = A_nf(x, y) exp(i phi_nf(x, y))
```

For an ideal lens in the Fourier plane, the far-field field is approximated by a Fourier transform of `U_nf`. In a real system, the camera view is modified by magnification, rotation, affine shifts, aberrations, SLM nonidealities, and camera response. The package keeps these concerns separated:

- `propagation.py`: ideal centered FFT propagation;
- `algorithms.py`: CPU/NumPy GS and weighted GS reference implementation;
- `torch_algorithms.py`: optional PyTorch/GPU phase retrieval;
- `targets.py`: bright spots, bottle beams, and composite targets;
- `metrics.py`: image fitting and trap-quality metrics;
- `layouts.py`: interleaved and surface-code-inspired coordinate generators;
- `zernike.py` and `calibration.py`: compact aberration-correction basis and optimization loops;
- `hardware.py`: optional lazy connection to SLM/camera hardware.

<p align="center">
  <img src="assets/holography_overview.png" alt="TweezerForge overview" width="900">
</p>

## Phase retrieval

The phase retrieval task is to choose an SLM phase mask such that the far-field amplitude matches the target. The cleaned package includes a reference Gerchberg-Saxton implementation and a weighted GS loop that reweights individual trap sites using measured or simulated spot intensities.

The PyTorch module mirrors the same idea using `torch.fft`, so large arrays can be moved to CUDA and future loss functions can use autograd.

The full report also documents gradient-based phase retrieval, 2D/3D CG experiments, and neural-holography directions. Those are kept as research directions rather than presented as production APIs in the cleaned package.

## Trap metrics

For optical tweezer arrays, visual similarity is not enough. Each site is fit to a 2D Gaussian model and summarized by amplitude, waist, center position, RMSE, and R². Site-to-site variation is then converted into uniformity scores.

<p align="center">
  <img src="assets/trap_analysis_fit_composite.png" alt="Trap analysis composite" width="900">
</p>

## Bottle beams

For bottle beams, the radial model is

```text
I(r) = B + A r^4 exp(-r^2 / w^2)
```

This gives a compact way to track dark-center quality, ring radius, barrier shape, and fit residuals.

<p align="center">
  <img src="assets/bottle_beam_report_figure.png" alt="Bottle beam report diagnostics" width="900">
</p>

The report also explores modulated bottle beams using analytic phase-mask constructions and random-mask superposition ideas.

<p align="center">
  <img src="assets/modulated_bottle_beams_report.png" alt="Modulated bottle beams" width="900">
</p>

## Interleaved layouts and fast-readout traps

Neutral-atom layouts often require multiple trap families: data/ancilla, bright/dark, or species-selective locations. The `layouts.py` module provides simple coordinate generators for rectangular interleaving and surface-code-inspired patches. These are geometry utilities, not a decoder or a full architecture simulator.

<p align="center">
  <img src="assets/bb_g.png" alt="Experimental interleaved bottles and tweezers" width="520">
</p>

<p align="center">
  <img src="assets/fast_readout_traps_report.png" alt="Fast readout traps" width="900">
</p>

<p align="center">
  <img src="assets/surface_code_interleaved_traps.png" alt="Surface-code-inspired interleaved traps" width="900">
</p>

## Bayesian optimisation in Zernike space

Zernike modes are useful because many optical aberrations live in a low-dimensional space. The calibration helper functions keep the expensive part external: the user supplies an objective function that writes a phase, captures an image, fits metrics, and returns a scalar quality score. The helper then scans or performs Bayesian optimisation over Zernike coefficients.

This mirrors a practical lab loop:

1. apply base hologram plus candidate Zernike correction;
2. capture camera image;
3. fit trap sites or bottle-beam profiles;
4. compute quality metric;
5. update correction coefficients.

<p align="center">
  <img src="assets/zernike_bayes_report_results.png" alt="Bayesian optimisation in Zernike space" width="900">
</p>

<p align="center">
  <img src="assets/zernike_fit_line_scans_report.png" alt="Zernike-corrected bottle-beam fits" width="900">
</p>

## Other report experiments

The full report includes exploratory simulations that are intentionally documented but not over-promoted as finished APIs: optimal-transport 2D bottle beams, quadratic bottle-beam tradeoffs, π-mask cutoff sweeps, superpixel wavefront calibration, and comparisons between iterative Zernike perturbation and superpixel correction.

<p align="center">
  <img src="assets/additional_bottle_experiments_report.png" alt="Additional bottle-beam experiments" width="900">
</p>

## What is intentionally not included

The portable package does not include private calibration files, vendor camera drivers, raw lab datasets, or hard-coded assumptions about a specific machine. Those belong in a separate lab-private layer or in the raw experimental workflow.
