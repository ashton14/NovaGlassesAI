"""Name -> factory registries. To add a model, write a class implementing the protocol in base.py
and register a factory here (or with the decorators from your own module)."""

from __future__ import annotations

from collections.abc import Callable

from app.config import Settings
from app.models.base import DepthEstimator, Detector, QueryParser, Segmenter

DepthFactory = Callable[[Settings], DepthEstimator]
DetectorFactory = Callable[[Settings], Detector]
SegmenterFactory = Callable[[Settings], Segmenter]
ParserFactory = Callable[[Settings], QueryParser]

DEPTH_BACKENDS: dict[str, DepthFactory] = {}
DETECTORS: dict[str, DetectorFactory] = {}
SEGMENTERS: dict[str, SegmenterFactory] = {}
PARSERS: dict[str, ParserFactory] = {}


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


def register_segmenter(name: str) -> Callable[[SegmenterFactory], SegmenterFactory]:
    def deco(factory: SegmenterFactory) -> SegmenterFactory:
        SEGMENTERS[name] = factory
        return factory

    return deco


def register_parser(name: str) -> Callable[[ParserFactory], ParserFactory]:
    def deco(factory: ParserFactory) -> ParserFactory:
        PARSERS[name] = factory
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


@register_detector("grounding_dino")
def _gdino(settings: Settings) -> Detector:
    from app.models.detector_gdino import GroundingDinoDetector

    return GroundingDinoDetector(settings.detector_model_id, settings.device, settings.detector_min_score)


@register_segmenter("sam2")
def _sam2(settings: Settings) -> Segmenter:
    from app.models.segmenter_sam2 import Sam2Segmenter

    return Sam2Segmenter(settings.segmenter_model_id, settings.device)


@register_parser("rules")
def _rules(settings: Settings) -> QueryParser:
    from app.services.query import RuleQueryParser

    return RuleQueryParser()


@register_parser("llm")
def _llm(settings: Settings) -> QueryParser:
    from app.models.parser_llm import LlmQueryParser

    return LlmQueryParser(settings.query_parser_model_id, settings.device)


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


def build_segmenter(settings: Settings) -> Segmenter | None:
    if not settings.segmenter:
        return None
    try:
        factory = SEGMENTERS[settings.segmenter]
    except KeyError:
        raise ValueError(f"Unknown segmenter {settings.segmenter!r}; available: {sorted(SEGMENTERS)}") from None
    return factory(settings)


def build_parser(settings: Settings) -> QueryParser:
    try:
        factory = PARSERS[settings.query_parser]
    except KeyError:
        raise ValueError(f"Unknown query parser {settings.query_parser!r}; available: {sorted(PARSERS)}") from None
    return factory(settings)
