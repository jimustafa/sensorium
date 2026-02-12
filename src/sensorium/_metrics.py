import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, PositiveFloat

# isort: off
from ._scene import EmissiveScene
from ._detector import Detector
from ._optics import OpticalSystem
from ._readout import Readout


class NEC(BaseModel):
    source: PositiveFloat
    detector: PositiveFloat
    readout: PositiveFloat
    adc: PositiveFloat

    @property
    def total(self):
        return np.sqrt(self.source**2 + self.detector**2 + self.readout**2 + self.adc**2)


class MetricsSummary(BaseModel):
    well_fill: PositiveFloat


class Metrics(BaseModel):
    nec: NEC
    summary: MetricsSummary


def compute_metrics(
    *,
    scene: EmissiveScene,
    optical_system: OpticalSystem,
    detector: Detector,
    readout: Readout,
    xlambda: NDArray[np.float64],
    t_int: float,
) -> Metrics:
    fnumber = optical_system.lens.fnumber

    detector_irradiance = (
        scene.Lq(xlambda) * np.pi / (4 * fnumber**2 + 1) * optical_system.Tcoeff(xlambda)
    )

    Ndark = detector.Ndark(t_int=t_int)
    Nphoto = detector.Nphoto(detector_irradiance, xlambda, t_int=t_int)

    tau_eff = np.trapezoid(
        scene.Lq(xlambda) * optical_system.Tcoeff(xlambda), xlambda
    ) / np.trapezoid(scene.Lq(xlambda), xlambda)

    QE_eff = np.trapezoid(detector_irradiance * detector.QE(xlambda), xlambda) / np.trapezoid(
        detector_irradiance, xlambda
    )

    nec = NEC(
        source=np.sqrt(Nphoto),
        detector=np.sqrt(Ndark),
        readout=readout.read_noise,
        adc=readout.ADC_noise,
    )

    NEI_detector = nec.total / (detector.Adet_cm2 * t_int * QE_eff)
    NEI_scene = NEI_detector / (tau_eff * np.pi / (4 * fnumber**2 + 1))

    NETD = nec.total / (
        detector.Adet_cm2
        * t_int
        * np.pi
        / (4 * fnumber**2 + 1)
        * np.trapezoid(
            scene.dLq_dT(xlambda) * optical_system.Tcoeff(xlambda) * detector.QE(xlambda),
            xlambda,
        )
    )

    print(f"{Ndark=:g}")
    print(f"{Nphoto=:g}")
    print(f"{QE_eff=:g}")
    print(f"{tau_eff=:g}")
    print(f"{nec.total=:g}")
    print(f"{NEI_detector=:g}")
    print(f"{NEI_scene=:g}")
    print(f"{NETD=:g}")

    metrics = Metrics(
        nec=nec,
        summary=MetricsSummary(
            well_fill=(Nphoto + Ndark) / readout.well_capacity,
        ),
    )

    return metrics
