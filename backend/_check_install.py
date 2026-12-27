import modal
from modal_app import image

app = modal.App("nova-install-check")

PIP_NAME = {"cv2": "opencv-python-headless", "PIL": "pillow", "sklearn": "scikit-learn", "yaml": "pyyaml"}

@app.function(image=image, timeout=600)
def check():
    import importlib, subprocess, sys
    installed = []
    for _ in range(20):
        try:
            importlib.invalidate_caches()
            for mod in [m for m in sys.modules if m.startswith("depth_anything_3")]:
                del sys.modules[mod]
            from depth_anything_3.api import DepthAnything3  # noqa: F401
            print("IMPORT OK; had to add:", installed, flush=True)
            return installed
        except ModuleNotFoundError as e:
            name = PIP_NAME.get(e.name.split(".")[0], e.name.split(".")[0])
            print("missing", e.name, "-> pip install", name, flush=True)
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", name], check=True)
            installed.append(name)
    print("gave up; added so far:", installed)
