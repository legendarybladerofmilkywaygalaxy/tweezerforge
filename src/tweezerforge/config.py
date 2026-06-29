from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class HolographyConfig:
    """Project paths and optical parameters.

    The original lab setup used a phase-only SLM at 1064 nm. Paths are intentionally
    project-relative so the package is portable across lab computers, laptops, and CI.
    """

    project_root: Path = Path.cwd()
    wavelength_um: float = 1.064
    slm_shape: tuple[int, int] = (1024, 1280)
    camera_shape: tuple[int, int] = (1080, 1440)

    @property
    def calibration_dir(self) -> Path:
        return self.project_root / "calibrations"

    @property
    def figure_dir(self) -> Path:
        return self.project_root / "figures"

    @property
    def data_dir(self) -> Path:
        return self.project_root / "data"
