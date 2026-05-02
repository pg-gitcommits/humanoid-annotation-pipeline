# Export Label Studio annotations to COCO JSON format
# Includes bounding boxes and segmentation polygons
# Splits into train and val sets

import os
import json
import requests
import random
from pathlib import Path
from datetime import datetime
from dotenv import load_dotenv

load_dotenv()

HOST       = os.getenv("LABEL_STUDIO_HOST")
API_KEY    = os.getenv("LABEL_STUDIO_API_KEY")
PROJECT_ID = os.getenv("LABEL_STUDIO_PROJECT_ID")

HEADERS = {"Authorization": f"Token {API_KEY}"}

OUTPUT_DIR = Path(__file__).parent.parent / "data" / "exports" / "coco"
TRAIN_SPLIT = 0.8
RANDOM_SEED = 42

# Must match label_config/base_manipulation_ontology.xml
CATEGORIES = [
    {"id": 1, "name": "person",       "supercategory": "object"},
    {"id": 2, "name": "object",       "supercategory": "object"},
    {"id": 3, "name": "tool",         "supercategory": "object"},
    {"id": 4, "name": "interface",    "supercategory": "object"},
    {"id": 5, "name": "surface",      "supercategory": "object"},
    {"id": 6, "name": "end_effector", "supercategory": "object"},
]

CATEGORY_MAP = {cat["name"]: cat["id"] for cat in CATEGORIES}


def fetch_annotated_tasks():
    tasks = []
    url = f"{HOST}/api/tasks?project={PROJECT_ID}&page_size=100"
    response = requests.get(url, headers=HEADERS)
    response.raise_for_status()
    all_tasks = response.json()["tasks"]

    for task in all_tasks:
        task_url = f"{HOST}/api/tasks/{task['id']}/"
        r = requests.get(task_url, headers=HEADERS)
        r.raise_for_status()
        task_data = r.json()
        if task_data.get("annotations"):
            tasks.append(task_data)

    print(f"Found {len(tasks)} annotated tasks")
    return tasks


def build_coco(tasks, split):
    coco = {
        "info": {
            "description":  "Humanoid robot manipulation annotation dataset",
            "ontology":     "base_manipulation_ontology",
            "version":      "1.0",
            "date_created": datetime.now().isoformat(),
            "split":        split,
        },
        "categories":  CATEGORIES,
        "images":      [],
        "annotations": [],
    }

    annotation_id = 1

    for image_id, task in enumerate(tasks, start=1):
        filename = task["file_upload"] or f"image_{image_id}.jpg"
        annotation = task["annotations"][0]
        result     = annotation.get("result", [])

        img_w, img_h = 0, 0
        for region in result:
            if "original_width" in region:
                img_w = region["original_width"]
                img_h = region["original_height"]
                break

        coco["images"].append({
            "id":        image_id,
            "file_name": filename,
            "width":     img_w,
            "height":    img_h,
        })

        for region in result:
            rtype = region.get("type")
            value = region.get("value", {})

            # bounding box
            if rtype == "rectanglelabels":
                labels = value.get("rectanglelabels", [])
                if not labels:
                    continue
                cat_id = CATEGORY_MAP.get(labels[0])
                if not cat_id:
                    continue

                x = value["x"] / 100 * img_w
                y = value["y"] / 100 * img_h
                w = value["width"]  / 100 * img_w
                h = value["height"] / 100 * img_h

                coco["annotations"].append({
                    "id":           annotation_id,
                    "image_id":     image_id,
                    "category_id":  cat_id,
                    "bbox":         [round(x,2), round(y,2), round(w,2), round(h,2)],
                    "area":         round(w * h, 2),
                    "segmentation": [],
                    "iscrowd":      0,
                })
                annotation_id += 1

            # segmentation polygon
            elif rtype == "polygonlabels":
                labels = value.get("polygonlabels", [])
                if not labels:
                    continue
                cat_id = CATEGORY_MAP.get(labels[0])
                if not cat_id:
                    continue

                points = value.get("points", [])
                if len(points) < 3:
                    continue

                seg = []
                for pt in points:
                    seg.append(round(pt[0] / 100 * img_w, 2))
                    seg.append(round(pt[1] / 100 * img_h, 2))

                xs = seg[0::2]
                ys = seg[1::2]
                bbox_x = min(xs)
                bbox_y = min(ys)
                bbox_w = max(xs) - bbox_x
                bbox_h = max(ys) - bbox_y

                coco["annotations"].append({
                    "id":           annotation_id,
                    "image_id":     image_id,
                    "category_id":  cat_id,
                    "bbox":         [round(bbox_x,2), round(bbox_y,2),
                                     round(bbox_w,2), round(bbox_h,2)],
                    "area":         round(bbox_w * bbox_h, 2),
                    "segmentation": [seg],
                    "iscrowd":      0,
                })
                annotation_id += 1

    return coco


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    tasks = fetch_annotated_tasks()
    if not tasks:
        print("No annotated tasks found.")
        return

    random.seed(RANDOM_SEED)
    random.shuffle(tasks)
    split_idx   = int(len(tasks) * TRAIN_SPLIT)
    train_tasks = tasks[:split_idx]
    val_tasks   = tasks[split_idx:]

    print(f"Split: {len(train_tasks)} train / {len(val_tasks)} val")

    for split, split_tasks in [("train", train_tasks), ("val", val_tasks)]:
        coco     = build_coco(split_tasks, split)
        out_path = OUTPUT_DIR / f"instances_{split}.json"
        with open(out_path, "w") as f:
            json.dump(coco, f, indent=2)
        print(f"Saved {split}: {len(coco['images'])} images, "
              f"{len(coco['annotations'])} annotations -> {out_path}")


if __name__ == "__main__":
    main()
