from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass
class SLMSuiteSession:
    """Lazy wrapper around slmsuite hardware objects.

    This keeps the package importable on machines without SLM/camera hardware.
    Actual lab control is activated only when ``connect`` is called.
    """

    wavelength_um: float = 1.064
    thorcam_serial: str | None = None
    display_number: int = 0
    settle_time_s: float = 4.0

    fs: object | None = None

    def connect(self):
        try:
            from slmsuite.hardware.cameraslms import FourierSLM
            from slmsuite.hardware.slms.screenmirrored import ScreenMirrored
            from slmsuite.hardware.cameras.thorlabs import ThorCam
        except ImportError as exc:
            raise ImportError("Install slmsuite and vendor camera dependencies to use hardware control") from exc

        slm = ScreenMirrored(display_number=self.display_number, wav_um=self.wavelength_um, settle_time_s=self.settle_time_s)
        cam_kwargs = {} if self.thorcam_serial is None else {"serial": self.thorcam_serial}
        cam = ThorCam(**cam_kwargs)
        cam.setup("free")
        self.fs = FourierSLM(cam, slm)
        return self.fs

    def write_phase(self, phase: np.ndarray) -> None:
        if self.fs is None:
            raise RuntimeError("Call connect() before write_phase().")
        self.fs.slm.write(np.asarray(phase), settle=True)

    def get_image(self, exposure_ms: float | None = None) -> np.ndarray:
        if self.fs is None:
            raise RuntimeError("Call connect() before get_image().")
        if exposure_ms is not None:
            self.fs.cam.set_exposure(exposure_ms * 1e-3)
        return self.fs.cam.get_image()
