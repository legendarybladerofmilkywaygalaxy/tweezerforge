"""Generate a phase-only hologram for a 4x4 optical tweezer array."""

from pathlib import Path
import matplotlib.pyplot as plt

from tweezerforge.targets import rectangular_lattice, spot_array_target, bottle_beam_target
from tweezerforge.algorithms import GerchbergSaxton
from tweezerforge.propagation import farfield_amplitude

shape = (256, 256)
centers = rectangular_lattice(rows=4, cols=4, pitch=34, center=(128, 128))
target = spot_array_target(shape, centers, sigma=1.8)
phase, loss = GerchbergSaxton(target, seed=42).solve(n_iter=100)
reconstruction = farfield_amplitude(phase)
bottle = bottle_beam_target(shape, radius=34, normalize=False)

out = Path("outputs")
out.mkdir(exist_ok=True)

fig, axes = plt.subplots(1, 4, figsize=(13, 3.2))
for ax, image, title in zip(
    axes,
    [target, phase, reconstruction, bottle],
    ["Tweezer target", "SLM phase", "Reconstruction", "Bottle beam target"],
):
    ax.imshow(image)
    ax.set_title(title)
    ax.axis("off")
plt.tight_layout()
fig.savefig(out / "quickstart_simulation.png", dpi=180)
print(f"Saved {out / 'quickstart_simulation.png'}")
