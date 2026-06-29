"""Create an interleaved bright/dark trap-layout target.

Usage:
    python examples/interleaved_bottle_tweezer_layout.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from tweezerforge.layouts import interleaved_rectangular_lattices, surface_code_patch
from tweezerforge.targets import spot_array_target, bottle_beam_target, normalize_amplitude


def main() -> None:
    shape = (256, 256)
    layout = interleaved_rectangular_lattices(rows=4, cols=4, pitch=38, center=(110, 110))
    bright = spot_array_target(shape, layout.bright, sigma=1.6, normalize=False)

    dark = np.zeros(shape, dtype=float)
    for center in layout.dark:
        dark += bottle_beam_target(shape, center=tuple(center), radius=13, normalize=False)

    patch = surface_code_patch(distance=5, pitch=28, center=(128, 128))
    combined = normalize_amplitude(bright + 0.35 * dark)

    out = Path("docs/assets/interleaved_layout_demo.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.2))
    axes[0].imshow(bright); axes[0].set_title("Bright tweezers")
    axes[1].imshow(dark); axes[1].set_title("Bottle beams")
    axes[2].imshow(combined); axes[2].set_title("Interleaved target")
    for ax in axes:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(out, dpi=180, bbox_inches="tight")
    print(f"wrote {out}")
    print({key: value.shape for key, value in patch.items()})


if __name__ == "__main__":
    main()
