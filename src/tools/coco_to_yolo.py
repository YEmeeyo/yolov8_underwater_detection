# -*- coding: utf-8 -*-
"""COCO JSON 标注转 Ultralytics YOLO 格式（txt）。

用法:
    python coco_to_yolo.py --ann annotations/instances_train.json \
        --img images/train --out labels/train --names holothurian,echinus,scallop,starfish

每个图片生成同名 .txt，每行: class_id cx cy w h（归一化 0~1）。
"""
import json
import os
import argparse
from collections import defaultdict


def convert(ann_path, img_dir, out_dir, names):
    with open(ann_path, "r", encoding="utf-8") as f:
        coco = json.load(f)

    # category_id -> class_id 映射（按 names 顺序）
    cat_id_to_idx = {}
    for cat in coco.get("categories", []):
        if cat["name"] in names:
            cat_id_to_idx[cat["id"]] = names.index(cat["name"])

    # image_id -> (filename, w, h)
    img_info = {im["id"]: (im["file_name"], im["width"], im["height"]) for im in coco["images"]}

    # image_id -> [annotations]
    ann_by_img = defaultdict(list)
    for a in coco["annotations"]:
        ann_by_img[a["image_id"]].append(a)

    os.makedirs(out_dir, exist_ok=True)
    skipped = 0
    for img_id, anns in ann_by_img.items():
        if img_id not in img_info:
            skipped += 1
            continue
        fname, w, h = img_info[img_id]
        lines = []
        for a in anns:
            cid = cat_id_to_idx.get(a["category_id"])
            if cid is None:
                continue
            x, y, bw, bh = a["bbox"]  # COCO bbox: x,y,w,h (左上角)
            cx = (x + bw / 2.0) / w
            cy = (y + bh / 2.0) / h
            nw = bw / w
            nh = bh / h
            if not (0 <= cx <= 1 and 0 <= cy <= 1 and nw > 0 and nh > 0):
                continue
            lines.append(f"{cid} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")

        base = os.path.splitext(fname)[0]
        with open(os.path.join(out_dir, base + ".txt"), "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + ("\n" if lines else ""))

    print(f"转换完成: {len(ann_by_img)} 张图 -> {out_dir}; 跳过 {skipped} 张无图")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--ann", required=True)
    p.add_argument("--img", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--names", default="holothurian,echinus,scallop,starfish")
    args = p.parse_args()
    convert(args.ann, args.img, args.out, [n.strip() for n in args.names.split(",")])
