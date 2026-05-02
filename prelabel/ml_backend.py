import os
import numpy as np
import requests
from PIL import Image
from io import BytesIO
from dotenv import load_dotenv
from label_studio_ml.model import LabelStudioMLBase

load_dotenv()
class RoboticsBackend(LabelStudioMLBase):

    COCO_LABELS = {
        1:  "person",
        2:  "bicycle",
        3:  "car",
        4:  "motorcycle",
        8:  "truck",
        27: "backpack",
        28: "umbrella",
        31: "handbag",
        33: "suitcase",
        44: "bottle",
        46: "wine glass",
        47: "cup",
        48: "fork",
        49: "knife",
        50: "spoon",
        51: "bowl",
        62: "chair",
        67: "dining table",
        72: "tv",
        73: "laptop",
        74: "mouse",
        75: "remote",
        76: "keyboard",
        77: "cell phone",
        84: "book",
        87: "scissors",
        89: "hair drier",
        90: "toothbrush",
    }

    COCO_TO_ONTOLOGY = {
        "person":       "person",
        "backpack":     "object",
        "umbrella":     "object",
        "handbag":      "object",
        "suitcase":     "object",
        "bottle":       "object",
        "wine glass":   "object",
        "cup":          "object",
        "bowl":         "object",
        "book":         "object",
        "chair":        "object",
        "fork":         "tool",
        "knife":        "tool",
        "spoon":        "tool",
        "scissors":     "tool",
        "hair drier":   "tool",
        "toothbrush":   "tool",
        "tv":           "interface",
        "laptop":       "interface",
        "mouse":        "interface",
        "remote":       "interface",
        "keyboard":     "interface",
        "cell phone":   "interface",
        "dining table": "surface",
    }

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.model = None

    def _get_model(self):
        if self.model is None:
            import tensorflow_hub as hub
            print("Loading model ...")
            self.model = hub.load(
                "https://tfhub.dev/tensorflow/ssd_mobilenet_v2/fpnlite_320x320/1"
            )
            print("Model loaded.")
        return self.model

    def _load_image(self, url):
        if url.startswith("/data/"):
            host = os.getenv("LABEL_STUDIO_HOST", "http://localhost:8080")
            url = host + url
        api_key = os.getenv("LABEL_STUDIO_API_KEY", "")
        headers = {"Authorization": f"Token {api_key}"}
        response = requests.get(url, headers=headers, timeout=15)
        response.raise_for_status()
        image = Image.open(BytesIO(response.content)).convert("RGB")
        return np.array(image)

    def predict(self, tasks, **kwargs):
        predictions = []

        for task in tasks:
            image_url = task["data"].get("image")
            if not image_url:
                predictions.append({"result": [], "score": 0.0})
                continue

            image = self._load_image(image_url)
            img_h, img_w = image.shape[:2]

            input_tensor = np.expand_dims(image, axis=0)
            result = self._get_model()(input_tensor)

            boxes   = result["detection_boxes"][0].numpy()
            classes = result["detection_classes"][0].numpy().astype(int)
            scores  = result["detection_scores"][0].numpy()

            regions = []
            for i in range(len(scores)):
                if scores[i] < 0.4:
                    break

                coco_name = self.COCO_LABELS.get(classes[i])
                if not coco_name:
                    continue

                ontology_label = self.COCO_TO_ONTOLOGY.get(coco_name)
                if not ontology_label:
                    continue

                ymin, xmin, ymax, xmax = boxes[i]
                regions.append({
                    "id": f"pred_{i}",
                    "type": "rectanglelabels",
                    "from_name": "bbox",
                    "to_name": "image",
                    "original_width":  img_w,
                    "original_height": img_h,
                    "image_rotation": 0,
                    "value": {
                        "x":      float(xmin * 100),
                        "y":      float(ymin * 100),
                        "width":  float((xmax - xmin) * 100),
                        "height": float((ymax - ymin) * 100),
                        "rectanglelabels": [ontology_label],
                    },
                    "score": float(scores[i]),
                })

            predictions.append({
                "result": regions,
                "score":  float(np.mean(scores[:len(regions)])) if regions else 0.0,
            })

        return predictions