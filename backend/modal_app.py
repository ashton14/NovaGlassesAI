"""Deploy the NovaGlassesAI server on Modal (serverless GPU, scales to zero when idle).

    cd backend
    modal setup                                                  # once: log in
    modal secret create nova-api-key NOVA_API_KEY=<long-random-string>
    modal run modal_app.py::download_model                       # optional: pre-cache weights
    modal deploy modal_app.py                                    # prints your https URL

Tunables (environment variables read at deploy time):
    NOVA_MODAL_GPU        GPU types in preference order, default "L4,A10G,T4"
    NOVA_MODAL_IDLE_SECS  seconds a container stays warm after the last request, default 300
"""

from __future__ import annotations

import os

import modal

# Comma-separated, in order of preference; Modal falls back down the list when a type has no capacity.
GPU = [g.strip() for g in os.environ.get("NOVA_MODAL_GPU", "L4,A10G,T4").split(",") if g.strip()]
IDLE_SECS = int(os.environ.get("NOVA_MODAL_IDLE_SECS", "300"))
CACHE_DIR = "/cache"

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "libgl1", "libglib2.0-0")
    .pip_install("torch==2.5.1", "torchvision==0.20.1")
    .pip_install_from_requirements("requirements.txt")
    .pip_install("depth-anything-3 @ git+https://github.com/ByteDance-Seed/Depth-Anything-3")
    .env(
        {
            "HF_HOME": f"{CACHE_DIR}/huggingface",
            "TORCH_HOME": f"{CACHE_DIR}/torch",
            "NOVA_DEPTH_BACKEND": "da3",
            "NOVA_DEVICE": "cuda",
            "NOVA_FAIL_ON_MODEL_ERROR": "true",  # fail loudly instead of serving 503s from a broken container
        }
    )
    .add_local_python_source("app")
)

# Model weights persist here, so they're downloaded once rather than on every cold start.
model_cache = modal.Volume.from_name("nova-model-cache", create_if_missing=True)

app = modal.App("nova-glasses-server")


@app.function(
    image=image,
    gpu=GPU,
    volumes={CACHE_DIR: model_cache},
    secrets=[modal.Secret.from_name("nova-api-key")],
    scaledown_window=IDLE_SECS,
    timeout=180,
)
@modal.concurrent(max_inputs=8)  # inference itself is serialized by a lock; this lets uploads overlap
@modal.asgi_app()
def fastapi_app():
    from app.main import create_app

    return create_app()


@app.function(image=image, gpu=GPU, volumes={CACHE_DIR: model_cache}, timeout=1800)
def download_model():
    """Load the model once so its weights land in the volume (makes the first real cold start faster)."""
    from app.config import Settings
    from app.models.registry import build_depth

    depth = build_depth(Settings(_env_file=None))
    model_cache.commit()
    print(f"Cached {depth.model_id} on {depth.device}")
