"""Convert HumanTestSet43 sparse sets (3views / 9views) to FineSplat's per-scene
`opencv_cameras.json` layout, plus scene lists and an eval index.

Protocol (matches the ZipSplat comparison): context == target == all N views of the sparse set,
i.e. reconstruction fidelity — re-render the N given views at their own (GT or predicted) cameras.

Outputs (under FineSplat/datasets/humantestset43/):
  {3v,9v}/<case>/opencv_cameras.json      frames with absolute file_path + fx/fy/cx/cy + w2c
  scenes_{3v,9v}.txt                      absolute paths to the jsons (one per line)
  eval_ctx3_tgt3.json / eval_ctx9_tgt9.json   {scene_name: {context: [0..N-1], target: [0..N-1]}}
"""
from __future__ import annotations

import collections
import json
import struct
from io import BytesIO
from pathlib import Path

import numpy as np

CameraModel = collections.namedtuple("CameraModel", ["model_id", "model_name", "num_params"])
CAMERA_MODEL_IDS = {
    0: CameraModel(0, "SIMPLE_PINHOLE", 3),
    1: CameraModel(1, "PINHOLE", 4),
    2: CameraModel(2, "SIMPLE_RADIAL", 4),
    3: CameraModel(3, "RADIAL", 5),
    4: CameraModel(4, "OPENCV", 8),
}
ColmapCamera = collections.namedtuple("ColmapCamera", ["id", "model", "width", "height", "params"])
ColmapImage = collections.namedtuple(
    "ColmapImage", ["id", "qvec", "tvec", "camera_id", "name", "xys", "point3d_ids"]
)


def _read_next(fid, n, fmt):
    return struct.unpack("<" + fmt, fid.read(n))


def read_cameras_binary(data: bytes) -> dict:
    fid = BytesIO(data)
    cams = {}
    n = _read_next(fid, 8, "Q")[0]
    for _ in range(n):
        cid, mid, w, h = _read_next(fid, 24, "iiQQ")
        np_ = CAMERA_MODEL_IDS[mid].num_params
        params = np.array(_read_next(fid, 8 * np_, "d" * np_))
        cams[cid] = ColmapCamera(cid, CAMERA_MODEL_IDS[mid].model_name, w, h, params)
    return cams


def read_images_binary(data: bytes) -> dict:
    fid = BytesIO(data)
    imgs = {}
    n = _read_next(fid, 8, "Q")[0]
    for _ in range(n):
        p = _read_next(fid, 64, "idddddddi")
        iid, qvec, tvec, cid = p[0], np.array(p[1:5]), np.array(p[5:8]), p[8]
        name = b""
        ch = _read_next(fid, 1, "c")[0]
        while ch != b"\x00":
            name += ch
            ch = _read_next(fid, 1, "c")[0]
        np2 = _read_next(fid, 8, "Q")[0]
        xys, p3d = [], []
        for _ in range(np2):
            x, y, pid = _read_next(fid, 24, "ddq")
            xys.append((x, y))
            p3d.append(pid)
        imgs[iid] = ColmapImage(iid, qvec, tvec, cid, name.decode(), xys, p3d)
    return imgs


def qvec2rotmat(q):
    w, x, y, z = q
    return np.array([
        [1 - 2 * y * y - 2 * z * z, 2 * x * y - 2 * w * z, 2 * x * z + 2 * w * y],
        [2 * x * y + 2 * w * z, 1 - 2 * x * x - 2 * z * z, 2 * y * z - 2 * w * x],
        [2 * x * z - 2 * w * y, 2 * y * z + 2 * w * x, 1 - 2 * x * x - 2 * y * y],
    ])


def build_scene_json(case_dir: Path, out_dir: Path) -> dict:
    """Write opencv_cameras.json for one case; return (scene_name, json_path, n_frames)."""
    cams = read_cameras_binary((case_dir / "sparse" / "0" / "cameras.bin").read_bytes())
    imgs = read_images_binary((case_dir / "sparse" / "0" / "images.bin").read_bytes())

    cam = cams[list(cams.keys())[0]]
    assert cam.model == "PINHOLE", f"unexpected camera model {cam.model} in {case_dir}"
    fx, fy, cx, cy = (float(x) for x in cam.params[:4])

    sorted_imgs = sorted(imgs.values(), key=lambda x: x.name)
    frames = []
    for im in sorted_imgs:
        R = qvec2rotmat(im.qvec)
        w2c = np.eye(4, dtype=np.float64)
        w2c[:3, :3] = R
        w2c[:3, 3] = im.tvec
        frames.append({
            "file_path": str(case_dir / "images" / im.name),  # absolute; image_base_dir ignored
            "fx": fx, "fy": fy, "cx": cx, "cy": cy,
            "w2c": [[float(x) for x in row] for row in w2c],
        })

    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "opencv_cameras.json"
    json_path.write_text(json.dumps({"scene_name": case_dir.name, "frames": frames}, indent=1))
    return case_dir.name, json_path, len(frames)


def main() -> None:
    src_root = Path("/data/data/2026.10.10-HumanTestSet43")
    out_root = Path("/data/Projects/FeedForwardGS/FineSplat/datasets/humantestset43")

    for nv in (3, 9):
        src = src_root / f"HumanTestSet43-{nv}views"
        cases = sorted(d for d in src.iterdir() if d.is_dir() and (d / "sparse" / "0" / "images.bin").exists())
        out_nv = out_root / f"{nv}v"
        scene_paths = []
        eval_index = {}
        for case in cases:
            name, json_path, n_frames = build_scene_json(case, out_nv / case.name)
            scene_paths.append(str(json_path))
            eval_index[name] = {"context": list(range(n_frames)), "target": list(range(n_frames))}

        (out_root / f"scenes_{nv}v.txt").write_text("\n".join(scene_paths) + "\n")
        (out_root / f"eval_ctx{nv}_tgt{nv}.json").write_text(json.dumps(eval_index, indent=1))
        print(f"[{nv}v] {len(cases)} cases -> {out_nv}")

    print(f"[done] dataset -> {out_root}")


if __name__ == "__main__":
    main()
