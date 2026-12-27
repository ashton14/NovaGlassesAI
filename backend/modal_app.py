"""Deploy the NovaGlassesAI server on Modal (serverless GPU, scales to zero when idle).

    cd backend
    modal setup                                                  # once: log in
    modal secret create nova-api-key NOVA_API_KEY=<long-random-string>
    modal run modal_app.py::download_model                       # optional: pre-cache weights
    modal deploy modal_app.py                                    # prints your https URL

Tunables (environment variables read at deploy time):
    NOVA_MODAL_GPU        GPU types in preference order, default "L4,A10G,T4"
    NOVA_MODAL_IDLE_SECS  seconds a container stays warm after the last request, default 60
"""

from __future__ import annotations

import os

import modal

# Comma-separated, in order of preference; Modal falls back down the list when a type has no capacity.
GPU = [g.strip() for g in os.environ.get("NOVA_MODAL_GPU", "L4,A10G,T4").split(",") if g.strip()]
IDLE_SECS = int(os.environ.get("NOVA_MODAL_IDLE_SECS", "60"))
CACHE_DIR = "/cache"

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "libgl1", "libglib2.0-0")
    .pip_install("torch==2.5.1", "torchvision==0.20.1")
    .pip_install_from_requirements("requirements.txt")
    .pip_install("depth-anything-3 @ git+https://github.com/ByteDance-Seed/Depth-Anything-3")
    .pip_install("addict")  # imported by depth_anything_3 but not declared in its dependencies
    # Grounding DINO + SAM 2. Torch is repeated so pip cannot silently upgrade it.
    .pip_install("transformers>=4.56,<5", "accelerate", "torch==2.5.1", "torchvision==0.20.1")
    .env(
        {
            "HF_HOME": f"{CACHE_DIR}/huggingface",
            "TORCH_HOME": f"{CACHE_DIR}/torch",
            "NOVA_DEPTH_BACKEND": "da3",
            "NOVA_DEVICE": "cuda",
            "NOVA_DETECTORS": "grounding_dino",
            "NOVA_SEGMENTER": "sam2",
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
    """Load every model once so their weights land in the volume (makes the first real cold start faster)."""
    from app.config import Settings
    from app.models.registry import build_depth, build_detectors, build_segmenter

    settings = Settings(_env_file=None)
    depth, detectors, segmenter = build_depth(settings), build_detectors(settings), build_segmenter(settings)
    model_cache.commit()
    print(f"Cached {depth.model_id}, {[d.model_id for d in detectors]}, {segmenter and segmenter.model_id}")


SAMPLE_IMAGE_URL = "http://images.cocodataset.org/val2017/000000039769.jpg"  # two cats on a couch


@app.function(image=image, gpu=GPU, volumes={CACHE_DIR: model_cache}, timeout=900)
def selftest(image_url: str = SAMPLE_IMAGE_URL, fov_deg: float = 60.0):
    """Run the full pipeline on a real photo on the GPU: `modal run modal_app.py::selftest`."""
    import io
    import json
    import time
    import urllib.request

    from PIL import Image

    from app.config import Settings
    from app.models.registry import build_depth, build_detectors, build_segmenter
    from app.services.pipeline import AnalysisPipeline

    settings = Settings(_env_file=None)
    t0 = time.perf_counter()
    depth, detectors, segmenter = build_depth(settings), build_detectors(settings), build_segmenter(settings)
    model_cache.commit()
    print(f"models loaded on {depth.device} in {time.perf_counter() - t0:.1f}s", flush=True)

    img = Image.open(io.BytesIO(urllib.request.urlopen(image_url, timeout=30).read())).convert("RGB")
    pipeline = AnalysisPipeline(depth, detectors, settings, segmenter)
    questions = [
        "How far is that?",
        "How big is that?",
        "How far is the cat on the left?",
        "How big is the remote?",
        "How far away is the couch?",
        "How far is the cat on the right?",
        "How far is the giraffe?",
        "How far is the red chair?",
    ]
    for question in questions:
        for run in ("cold", "warm"):
            r = pipeline.run(img, question, fov_deg)
            if run == "warm":
                print(f"[{question}] {json.dumps(r.model_dump())}", flush=True)

    # Raw detector scores (with a low threshold) for objects that are / aren't in the photo,
    # to help choose NOVA_DETECTOR_MIN_SCORE.
    for det in detectors:
        saved, det.box_threshold = det.box_threshold, 0.1
        for query in ("cat", "remote", "couch", "blanket", "giraffe", "dog", "laptop", "bicycle", "red chair"):
            found = sorted(((round(d.score, 2), d.label) for d in det.detect(img, query)), reverse=True)[:4]
            print(f"[scores] {query!r}: {found}", flush=True)
        det.box_threshold = saved


@app.function(image=image, timeout=600)
def check_install():
    """CPU-only diagnostic: import DA3 and report any undeclared dependencies it needs."""
    import importlib
    import subprocess
    import sys

    pip_name = {"cv2": "opencv-python-headless", "PIL": "pillow", "sklearn": "scikit-learn", "yaml": "pyyaml"}
    added: list[str] = []
    for _ in range(20):
        for mod in [m for m in sys.modules if m.startswith("depth_anything_3")]:
            del sys.modules[mod]
        importlib.invalidate_caches()
        try:
            from depth_anything_3.api import DepthAnything3  # noqa: F401
        except ModuleNotFoundError as exc:
            top = exc.name.split(".")[0]
            print(f"missing {exc.name} -> pip install {pip_name.get(top, top)}", flush=True)
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", pip_name.get(top, top)], check=True)
            added.append(pip_name.get(top, top))
        else:
            print(f"IMPORT OK; missing packages: {added}", flush=True)
            return added
    print(f"gave up; missing so far: {added}")
    return added
