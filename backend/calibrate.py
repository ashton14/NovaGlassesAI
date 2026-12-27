"""Find the camera's horizontal field of view from photos taken at tape-measured distances.

Put photos in calibration/ named <object>_<distance><unit>.jpg, e.g. white_pillow_70.jpeg (bare number = inches
unless --unit says otherwise), sandal_6ft.jpg, door_2m.jpg. The object name is what the detector looks for.

    python calibrate.py                  # uses the deployed Modal server
    python calibrate.py --unit ft

Metric depth scales with focal length, so for each photo the field of view that would make the estimate match the
tape measure is solved exactly: tan(fov/2) = tan(ref/2) * estimate / truth.
"""

from __future__ import annotations

import argparse
import math
import re
import statistics
from pathlib import Path

UNITS = {"in": 0.0254, "inch": 0.0254, "inches": 0.0254, "ft": 0.3048, "feet": 0.3048, "m": 1.0, "cm": 0.01}
NAME_RE = re.compile(r"^(?P<name>.+?)_(?P<num>\d+(?:\.\d+)?)(?P<unit>[a-z]*)$", re.IGNORECASE)
REF_FOV = 90.0


def parse_name(path: Path, default_unit: str) -> tuple[str, float] | None:
    m = NAME_RE.match(path.stem)
    if not m:
        return None
    unit = (m["unit"] or default_unit).lower()
    if unit not in UNITS:
        return None
    return m["name"].replace("_", " ").replace("-", " "), float(m["num"]) * UNITS[unit]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", nargs="?", default="calibration")
    ap.add_argument("--unit", default="in", choices=sorted(UNITS), help="unit for bare numbers (default: in)")
    args = ap.parse_args()

    import modal
    from PIL import Image

    server = modal.Cls.from_name("nova-glasses-server", "Server")()
    rows = []
    for path in sorted(Path(args.folder).glob("*")):
        if path.suffix.lower() not in (".jpg", ".jpeg", ".png"):
            continue
        parsed = parse_name(path, args.unit)
        if parsed is None:
            print(f"skip {path.name}: name must look like object_70.jpg or object_6ft.jpg")
            continue
        name, truth_m = parsed
        size = Image.open(path).size
        r = server.measure.remote(path.read_bytes(), name, REF_FOV)
        est = r["distance_meters"]
        found = r["pipeline"]["detector_model"] is not None
        if not est:
            print(f"skip {path.name}: no distance ({r['answer']})")
            continue
        fov = 2 * math.degrees(math.atan(math.tan(math.radians(REF_FOV / 2)) * est / truth_m))
        rows.append((path.name, size, name, truth_m, est, found, fov))
        print(f"{path.name:24} {size[0]}x{size[1]}  truth {truth_m:5.2f} m  estimate@{REF_FOV:.0f}deg {est:5.2f} m  "
              f"{'found ' + repr(name) if found else 'NOT FOUND, used center':28}  -> fov {fov:5.1f} deg")

    usable = [r for r in rows if r[5]]
    if not usable:
        print("No photos where the object was found.")
        return
    fovs = [r[6] for r in usable]
    best = statistics.median(fovs)
    print(f"\nper-photo FOV (object found): {', '.join(f'{f:.1f}' for f in fovs)}")
    print(f"median horizontal FOV: {best:.1f} deg  (spread {min(fovs):.1f}-{max(fovs):.1f})")
    print("\nError per photo if NOVA_DEFAULT_HFOV_DEG were set to that value:")
    for name, _, _, truth, est, _, _ in usable:
        new = est * math.tan(math.radians(REF_FOV / 2)) / math.tan(math.radians(best / 2))
        print(f"  {name:24} truth {truth:5.2f} m  estimate {new:5.2f} m  error {100 * (new - truth) / truth:+5.1f}%")


if __name__ == "__main__":
    main()
