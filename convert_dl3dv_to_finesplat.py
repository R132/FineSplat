"""Convert官方 DL3DV (images_8/*.png + transforms.json) to FineSplat per-scene
`opencv_cameras.json` layout, plus a 1K scene list.

Official DL3DV transforms.json is nerfstudio-style:
  w,h,fl_x,fl_y,cx,cy (at 4K resolution), frames[i].file_path ("images/..." but the
  480P download actually stores frames under images_8/), frames[i].transform_matrix (c2w).

FineSplat expects:
  <root>/<split>/<scene id>/opencv_cameras.json
    {scene_name, frames: [{file_path(abs), fx, fy, cx, cy, w2c}]}
where intrinsics are rescaled to the actual 480P image size and w2c = inv(c2w).

Outputs (in-place):
  /data/Dataset/DL3DV/480P/1K/<hash>/opencv_cameras.json
  src/data/DL3DV/train_scenes_1k.txt
"""
from __future__ import annotations

import csv
import json
import os
import sys

import numpy as np
from PIL import Image

SRC = "/data/Dataset/DL3DV/480P/1K"
META = "/data/Dataset/DL3DV/DL3DV-valid.csv"
SCENE_LIST_OUT = "src/data/DL3DV/train_scenes_1k.txt"


def convert_one(scene_hash: str) -> bool:
    scene_dir = os.path.join(SRC, scene_hash)
    tj_path = os.path.join(scene_dir, "transforms.json")
    if not os.path.exists(tj_path):
        return False
    d = json.load(open(tj_path))
    src_w, src_h = d["w"], d["h"]  # 4K intrinsics reference
    fl_x, fl_y, cx, cy = d["fl_x"], d["fl_y"], d["cx"], d["cy"]

    img_dir = os.path.join(scene_dir, "images_8")
    if not os.path.isdir(img_dir):
        return False
    imgs = sorted(f for f in os.listdir(img_dir) if f.lower().endswith((".png", ".jpg")))
    if not imgs:
        return False
    with Image.open(os.path.join(img_dir, imgs[0])) as im:
        aw, ah = im.size  # actual 480P resolution
    sx, sy = aw / src_w, ah / src_h

    out_frames = []
    for fr in d["frames"]:
        basename = os.path.basename(fr["file_path"])  # frame_XXXXX.png
        img_path = os.path.join(img_dir, basename)
        if not os.path.exists(img_path):
            continue
        c2w = np.array(fr["transform_matrix"], dtype=np.float64)
        w2c = np.linalg.inv(c2w)
        out_frames.append({
            "file_path": img_path,
            "fx": float(fl_x * sx),
            "fy": float(fl_y * sy),
            "cx": float(cx * sx),
            "cy": float(cy * sy),
            "w2c": w2c.tolist(),
        })

    if not out_frames:
        return False
    opencv = {"scene_name": scene_hash, "frames": out_frames}
    with open(os.path.join(scene_dir, "opencv_cameras.json"), "w") as f:
        json.dump(opencv, f)
    return True


def main() -> None:
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else 0  # 0 = all
    with open(META) as f:
        hashes = [r["hash"] for r in csv.DictReader(f) if r["batch"] == "1K"]
    if limit:
        hashes = hashes[:limit]
        SCENE_LIST_OUT_LOCAL = "/tmp/train_scenes_1k.txt"
    else:
        SCENE_LIST_OUT_LOCAL = SCENE_LIST_OUT

    done, missing = [], []
    for h in hashes:
        (done if convert_one(h) else missing).append(h)

    with open(SCENE_LIST_OUT_LOCAL, "w") as f:
        for h in done:
            f.write(h + "\n")
    print(f"convert done={len(done)}/missing={len(missing)} -> {os.path.abspath(SCENE_LIST_OUT_LOCAL)}")
    if missing[:5]:
        print("first missing:", missing[:5])


if __name__ == "__main__":
    main()