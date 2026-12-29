"""Application settings, read from environment variables prefixed with ``NOVA_`` (or a .env file)."""

from __future__ import annotations

from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

DEFAULT_PROMPT = "Estimate distance and size of what is in the center of my view."


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="NOVA_", env_file=".env", extra="ignore")

    # --- Depth model -------------------------------------------------------
    depth_backend: str = Field("da3", description="Key in models.registry.DEPTH_BACKENDS ('da3' or 'mock').")
    depth_model_id: str = "depth-anything/DA3METRIC-LARGE"
    device: str = Field("auto", description="'auto', 'cuda', 'cuda:0', 'mps' or 'cpu'.")
    process_res: int = Field(504, description="Resolution DA3 processes the image at.")
    mock_distance_m: float = Field(2.0, description="Constant depth returned by the mock backend.")

    # --- Detectors / segmenters (optional registry keys) -------------------
    detectors: str = Field("", description="Comma-separated detector keys, e.g. 'grounding_dino'.")
    detector_model_id: str = "IDEA-Research/grounding-dino-base"
    detector_min_score: float = 0.25
    segmenter: str = Field("", description="Segmenter key, e.g. 'sam2'. Refines boxes into object masks.")
    segmenter_model_id: str = "facebook/sam2.1-hiera-small"
    query_parser: str = Field("rules", description="'rules' (word rules) or 'llm' (small local LLM).")
    query_parser_model_id: str = "Qwen/Qwen2.5-1.5B-Instruct"
    max_objects: int = Field(4, ge=1, description="Most objects measured in one question.")
    reference_scaling: bool = Field(
        True, description="Correct the depth scale from objects of a standard size (doors, stop signs) in view."
    )
    plausibility_check: bool = Field(
        True, description="Flag sizes that are far outside what the named object can be (table, else the LLM)."
    )
    max_center_mask_fraction: float = Field(
        0.5, description="A center-point mask larger than this share of the image is treated as background."
    )

    max_image_side: int = Field(1600, description="Shrink larger photos to this long side before analysis; 0 = off.")

    # --- Geometry ----------------------------------------------------------
    default_hfov_deg: float = Field(
        72.0,
        description="FOV assumed when the client sends none, measured across the photo's SHORT side (the "
        "horizontal FOV of a portrait photo). Landscape photos get the matching wider horizontal FOV. 72 deg is "
        "calibrated for Ray-Ban Meta (Gen 2) photos with calibrate.py; recalibrate for another camera.",
    )
    center_fraction: float = Field(0.1, gt=0, le=1, description="Size of the default center box, per axis.")
    high_spread_ratio: float = Field(0.5, description="(p90-p10)/median above which the region is flagged as mixed.")

    # --- HTTP --------------------------------------------------------------
    api_key: str = Field("", description="If set, /analyze requires 'Authorization: Bearer <key>' or 'X-API-Key'.")
    max_upload_mb: float = 15.0
    cors_origins: str = "*"
    fail_on_model_error: bool = Field(False, description="Crash at startup instead of serving 503s if a model fails.")
    log_level: str = "INFO"

    @property
    def detector_names(self) -> list[str]:
        return [d.strip() for d in self.detectors.split(",") if d.strip()]

    @property
    def max_upload_bytes(self) -> int:
        return int(self.max_upload_mb * 1024 * 1024)

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()
