# Related work and positioning

TweezerForge sits between mature SLM-control packages, general differentiable-optics libraries, and small lab scripts. The comparison below is meant to clarify scope, not to claim that this project replaces established tools.

| Project | Main strength | Relationship to TweezerForge |
|---|---|---|
| [slmsuite](https://github.com/holodyne/slmsuite) | Mature SLM control, camera feedback, Fourier calibration, weighted GS variants, MRAF-style algorithms, Zernike holography, and aberration-aware workflows. | TweezerForge is lighter and more pedagogical. It focuses on neutral-atom examples: bright tweezers, bottle beams, interleaved layouts, trap fitting, PyTorch-friendly routines, and compact Zernike optimization helpers. |
| [pySLM2](https://github.com/QITI/pySLM2) | Full-stack SLM beam shaping package with generation, simulation, and hardware-control emphasis. | TweezerForge is narrower but more trap-specific: optical tweezer metrics, bottle-beam fitting, and neutral-atom layout generation. |
| [HoloGradPy](https://hologradpy.readthedocs.io/) | PyTorch-based holographic generation of arbitrary light potentials, with gradient/conjugate-gradient style optimization and SLM calibration ideas. | TweezerForge emphasizes GS/WGS-style trap-array generation, mixed bright/dark patterns, surface-code-inspired layouts, report-derived experimental figures, and compact calibration workflows. |
| [TorchOptics](https://torchoptics.readthedocs.io/) / Holotorch-style frameworks | General differentiable Fourier optics, GPU acceleration, automatic differentiation, and optical-system modeling. | TweezerForge is less general but closer to a specific AMO/neutral-atom workflow: SLM trap generation, camera-image metrics, bottle beams, interleaving, and Zernike correction. |
| Conjugate-gradient SLM codes such as [slm-cg](https://github.com/tiffanyharte/slm-cg) | High-fidelity phase and amplitude control using cost-function minimization. | The gradient-optimization direction is complementary. TweezerForge keeps GS/WGS, optional PyTorch, bottle beams, and calibration examples together in one small package. |
| Optimal-transport holography codes | High-fidelity beam shaping with transport maps and phase diversity. | TweezerForge includes exploratory OT bottle-beam experiments in the report, but keeps the packaged API focused on lightweight trap-generation, fitting, and calibration utilities. |

## Implemented-method lineage

The package is intentionally built around techniques that recur in SLM trap-generation work:

- **GS / WGS phase retrieval**: Gerchberg-Saxton phase retrieval traces to Gerchberg and Saxton's 1972 algorithm; WGS for trap arrays is strongly associated with Di Leonardo et al.'s optical-trap-array work. The report also discusses fixed-phase improvements for atom rearrangement and MRAF-style methods.
- **Trap uniformity and site-level fitting**: the trap-analysis section follows the logic of camera-feedback and precision-holography papers, where intensity, shape, and position errors are measured per site rather than judged visually.
- **Bottle beams**: the dark-center profile and diagnostics are motivated by blue-detuned bottle traps, circular π-phase holograms on SLMs, random-mask phase constructions, and efficient optical bottle-beam design work.
- **Modulated bottle beams**: the report explores analytic phase masks for lobed bottle beams by combining bottle-beam and angular phase terms.
- **Interleaved layouts**: the layout utilities and figures are motivated by interleaved dual-species arrays, fast-readout ideas, and surface-code-style data/ancilla geometries in neutral-atom architectures.
- **Zernike correction**: the calibration utilities follow the standard optical idea of representing aberrations in a low-dimensional Zernike basis. The report contains both iterative Zernike perturbation and Bayesian optimisation over Zernike coefficients.
- **Quadratic bottle-beam analysis**: the report studies why bottle beams naturally have quartic radial intensity near the center and explores ways to introduce a quadratic component while controlling center intensity and escape barriers.

## Representative references

- R. W. Gerchberg and W. O. Saxton, “A practical algorithm for the determination of phase from image and diffraction plane pictures,” *Optik* 35, 237-246 (1972).
- R. Di Leonardo et al., “Computer generation of optimal holograms for optical trap arrays,” *Optics Express* 15, 1913-1922 (2007).
- H. Kim et al., “Gerchberg-Saxton algorithm for fast and efficient atom rearrangement in optical tweezer traps,” *Optics Express* 27, 2184-2196 (2019).
- M. Pasienski and B. DeMarco, “A high-accuracy algorithm for designing arbitrary holographic atom traps,” *Optics Express* 16, 2176-2190 (2008).
- T. Harte et al., “Conjugate gradient minimisation approach to generating holographic traps for ultracold atoms,” *Optics Express* 22, 26548-26558 (2014).
- Y. Peng et al., “Neural Holography with Camera-in-the-loop Training,” *ACM Transactions on Graphics* 39 (2020).
- Y. T. Chew et al., “Ultraprecise holographic optical tweezer array,” *Physical Review A* 110, 053518 (2024).
- P. Xu et al., “Trapping a single atom in a blue detuned optical bottle beam trap,” *Optics Letters* 35, 2164-2166 (2010).
- Y. Xiao et al., “Efficient generation of optical bottle beams,” *Nanophotonics* 10, 2893-2901 (2021).
- J. A. Davis and D. M. Cottrell, “Random mask encoding of multiplexed phase-only and binary phase-only filters,” *Optics Letters* 19, 496-498 (1994).
- D. Petrosyan et al., “Fast measurements and multiqubit gates in dual-species atomic arrays,” *Physical Review A* 110, 042404 (2024).
- C. Fang et al., “Interleaved dual-species arrays of single atoms using a passive optical element and one trapping laser,” arXiv:2412.20261 / *Science Advances* version.
- S. Anand et al., “A dual-species Rydberg array,” arXiv:2401.10325 (2024).
- M. Saffman, “Quantum computing with atomic qubits and Rydberg interactions: progress and challenges,” *Journal of Physics B* 49, 202001 (2016).
- K. D. Wulff et al., “Aberration correction in holographic optical tweezers,” *Optics Express* 14, 4169-4174 (2006).
- I. Christen et al., “Full-volume aberration-space holography,” arXiv:2505.08777 (2025).
- Z.-H. Qian et al., “Bayesian Optimization for Wavefront Sensing and Error Correction,” *Chinese Physics Letters* 38, 064202 (2021).
- H. Swan et al., “High-fidelity holographic beam shaping with optimal transport and phase diversity,” *Optics Express* 33, 6290-6303 (2025).
- P. Huft et al., “Simple, passive design for large optical trap arrays for single atoms,” *Physical Review A* 105, 063111 (2022).
- D. Barredo et al., “Three-Dimensional Trapping of Individual Rydberg Atoms in Ponderomotive Bottle Beam Traps,” *Physical Review Letters* 124, 023201 (2020).

## Fair summary

Mature SLM libraries are broader and more production-ready. TweezerForge is compact, readable, and specialized around neutral-atom SLM trap design and analysis. Its value is the combination of phase retrieval, PyTorch-friendly implementation, bottle-beam targets, interleaved trap layouts, quantitative trap fitting, experimental report figures, and Zernike-space calibration in one self-contained codebase.
