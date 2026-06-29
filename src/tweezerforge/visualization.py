from __future__ import annotations

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt


def save_phase_image(phase: np.ndarray, path: str | Path) -> None:
    """Save a phase mask as an image in ``[-pi, pi]``."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(5, 4))
    plt.imshow(np.angle(np.exp(1j * phase)))
    plt.axis("off")
    plt.tight_layout(pad=0)
    plt.savefig(path, dpi=180, bbox_inches="tight", pad_inches=0)
    plt.close()


def save_intensity_image(intensity: np.ndarray, path: str | Path, title: str | None = None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(5, 4))
    plt.imshow(intensity)
    if title:
        plt.title(title)
    plt.axis("off")
    plt.tight_layout(pad=0)
    plt.savefig(path, dpi=180, bbox_inches="tight", pad_inches=0)
    plt.close()
