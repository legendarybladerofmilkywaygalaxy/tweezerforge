from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

from .targets import rectangular_lattice, spot_array_target, bottle_beam_target
from .algorithms import GerchbergSaxton
from .propagation import farfield_amplitude


def demo(output: Path) -> None:
    shape = (256, 256)
    centers = rectangular_lattice(4, 4, pitch=34, center=(128, 128))
    target = spot_array_target(shape, centers, sigma=1.8)
    phase, loss = GerchbergSaxton(target, seed=7).solve(n_iter=80)
    recon = farfield_amplitude(phase)
    bottle = bottle_beam_target(shape, radius=34, order=4, normalize=False)

    output.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.2))
    axes[0].imshow(target); axes[0].set_title("Tweezer target")
    axes[1].imshow(np.angle(np.exp(1j * phase))); axes[1].set_title("Phase mask")
    axes[2].imshow(recon); axes[2].set_title("GS reconstruction")
    axes[3].imshow(bottle); axes[3].set_title("Bottle target")
    for ax in axes:
        ax.axis("off")
    plt.tight_layout()
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="TweezerForge SLM trap-generation utilities")
    sub = parser.add_subparsers(dest="command", required=True)
    d = sub.add_parser("demo", help="Generate a simulation demo figure")
    d.add_argument("--output", type=Path, default=Path("docs/assets/simulation_demo.png"))
    args = parser.parse_args()
    if args.command == "demo":
        demo(args.output)


if __name__ == "__main__":
    main()
