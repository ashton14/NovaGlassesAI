"""Name -> factory registries. To add a model, write a class implementing the protocol in base.py
and register a factory here (or with the decorators from your own module)."""

from __future__ import annotations

from collections.abc import Callable

from app.config import Settings
from app.models.base import DepthEstimator, Detector

DepthFactory = Callable[[Settings], DepthEstimator]
DetectorFactory = Callable[[Settings], Detector]

DEPTH_BACKENDS: dict[str, DepthFactory] = {}
DETECTORS: dict[str, DetectorFactory] = {}


def register_depth(name: str) -> Callable[[DepthFactory], DepthFactory]:
    def deco(factory: DepthFactory) -> DepthFactory:
        DEPTH_BACKENDS[name] = factory
        return factory

    return deco


def register_detector(name: str) -> Callable[[DetectorFactory], DetectorFactory]:
    def deco(factory: DetectorFactory) -> DetectorFactory:
        DETECTORS[name] = factory
        return factory

    return deco


# Imports are inside factories so heavy deps (torch, model packages) load only when selected.


@register_depth("da3")
def _da3(settings: Settings) -> DepthEstimator:
    from app.models.depth_da3 import DA3DepthEstimator

    return DA3DepthEstimator(settings.depth_model_id, settings.device, settings.process_res)


@register_depth("mock")
def _mock(settings: Settings) -> DepthEstimator:
    from app.models.depth_mock import MockDepthEstimator

    return MockDepthEstimator(settings.mock_distance_m)


# Example for later:
# @register_detector("grounding_dino")
# def _gdino(settings: Settings) -> Detector:
#     from app.models.detector_gdino import GroundingDinoDetector
#     return GroundingDinoDetector(device=settings.device)


def build_depth(settings: Settings) -> DepthEstimator:
    try:
        factory = DEPTH_BACKENDS[settings.depth_backend]
    except KeyError:
        raise ValueError(
            f"Unknown depth backend {settings.depth_backend!r}; available: {sorted(DEPTH_BACKENDS)}"
        ) from None
    return factory(settings)


def build_detectors(settings: Settings) -> list[Detector]:
    unknown = [n for n in settings.detector_names if n not in DETECTORS]
    if unknown:
        raise ValueError(f"Unknown detector(s) {unknown}; available: {sorted(DETECTORS)}")
    return [DETECTORS[n](settings) for n in settings.detector_names]
