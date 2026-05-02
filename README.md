# Humanoid Annotation Pipeline

An end-to-end multimodal data annotation pipeline for humanoid robot manipulation tasks. Combines image annotation, pre-labeling automation, synthetic sensor data generation, and data quality tooling into a single reproducible workflow.

---

## Overview

Training a robot to perform manipulation tasks requires labeled data across multiple modalities -- vision, proprioception, and language. This pipeline addresses the full data preparation workflow:

- Structured image annotation using a domain-specific ontology
- Automated pre-labeling using a pre-trained object detection model
- Synthetic generation of robot sensor data (joint angles, gripper state)
- Natural language instruction annotation with consistency checking
- Export to COCO JSON and HDF5 for downstream model training

---

## Project Structure

```
humanoid-annotation-pipeline/
├── label_config/
│   └── base_manipulation_ontology.xml
├── prelabel/
│   ├── ml_backend.py
│   └── _wsgi.py
├── synthetic/
│   └── generate.py
├── export/
│   └── export_coco.py
├── quality/
│   └── consistency_checker.py
├── scripts/
│   ├── download_images.py
│   ├── import_images.py
│   ├── explore_coco_categories.py
│   └── bulk_prelabel.py
├── data/
│   ├── images/
│   └── exports/
├── requirements.txt
└── .env.example
```
---

## Ontology

This pipeline uses the `base_manipulation_ontology` -- a domain-agnostic annotation schema designed for humanoid robot manipulation tasks. It is intentionally generic so it can be adapted to specific deployment environments by updating the category mappings.

| Class | Description |
|---|---|
| `person` | Human present in the scene |
| `object` | Any graspable item the robot may interact with |
| `tool` | An instrument used to perform a specific operation |
| `interface` | Any screen, panel, or control the robot navigates |
| `surface` | Flat area where objects are placed or retrieved from |
| `end_effector` | The robot's hand or gripper visible in frame |

In a real deployment this ontology would be specialised per environment -- for example `object` would become `bottle`, `engine_part`, or `package` depending on the operational context.

---

## Components

### 1. Image Annotation

Images are annotated in Label Studio using a custom interface that supports:

- Bounding boxes for object detection
- Polygon segmentation for precise instance boundaries
- Action phase selection -- `reaching`, `grasping`, `holding`, `placing`, `releasing`, `idle`
- Natural language instruction input per image

### 2. Pre-labeling Backend

A Label Studio ML backend that automatically pre-fills bounding box predictions before human review. Built using `label-studio-ml` with SSD MobileNet V2 from TensorFlow Hub, pre-trained on COCO.

COCO class predictions are mapped to ontology classes via a configurable `CATEGORY_MAP`. The confidence threshold is set to 0.4 -- predictions below this are discarded.

In a production deployment this model would be replaced with one fine-tuned on domain-specific robot footage. The backend architecture remains unchanged -- only the model is swapped.

### 3. Synthetic Sensor Data

Generates plausible robot sensor data for each manipulation phase. Each sample contains:

- 6 DOF joint angles in degrees, constrained by phase-specific ranges
- Gripper state between 0.0 (open) and 1.0 (closed), constrained by phase
- Natural language instruction from a phase-specific template
- Timestamp at 0.5 second intervals

Values are physically consistent with each action phase -- a `reaching` sample will always have a mostly open gripper, a `holding` sample will always have a nearly closed gripper.

Output is saved as both HDF5 (for ML consumption) and JSON (for human inspection).

### 4. Instruction Consistency Checker

Analyses free-text instructions across annotated tasks using sentence embeddings (`all-MiniLM-L6-v2`). Flags pairs of instructions that are semantically similar but worded differently, enabling normalisation before training.

Similarity threshold: 0.85. Pairs above this threshold are written to a JSON report for review.

### 5. COCO Export

Exports human-verified annotations to COCO JSON format with an 80/20 train/val split. Includes both bounding boxes and segmentation polygons. Compatible with TensorFlow Object Detection API, Detectron2, and YOLOv8.

---

## Setup

### Requirements

- Python 3.11+
- macOS or Linux

### Installation

```bash
git clone https://github.com/YOUR_USERNAME/humanoid-annotation-pipeline.git
cd humanoid-annotation-pipeline

python3 -m venv venv
source venv/bin/activate

pip install -r requirements.txt
```

### Configuration

```bash
cp .env.example .env
```

Edit `.env` with your values:

LABEL_STUDIO_HOST=http://localhost:8080
LABEL_STUDIO_API_KEY=your_token_here
LABEL_STUDIO_PROJECT_ID=1

---

## Running the Pipeline

### 1. Start Label Studio

```bash
label-studio start --port 8080
```

### 2. Start the pre-labeling backend

```bash
label-studio-ml start prelabel/ --port 9090
```

### 3. Download images

```bash
python scripts/download_images.py
```

### 4. Import images into Label Studio

```bash
python scripts/import_images.py
```

### 5. Bulk pre-label all tasks

```bash
python scripts/bulk_prelabel.py
```

### 6. Annotate

Open `http://localhost:8080`, review and correct predictions, select action phase, type instruction.

### 7. Run consistency checker

```bash
python quality/consistency_checker.py
```

### 8. Generate synthetic sensor data

```bash
python synthetic/generate.py
```

### 9. Export to COCO JSON

```bash
python export/export_coco.py
```

---

## Output Files

| File | Format | Description |
|---|---|---|
| `data/exports/coco/instances_train.json` | COCO JSON | Training split annotations |
| `data/exports/coco/instances_val.json` | COCO JSON | Validation split annotations |
| `data/exports/synthetic_manipulation_dataset.h5` | HDF5 | Synthetic multimodal samples |
| `data/exports/synthetic_manipulation_dataset.json` | JSON | Human-readable synthetic samples |
| `data/exports/consistency_report.json` | JSON | Instruction consistency report |

---

## Further Development

- **Slot extraction** -- parse free-text instructions automatically to extract structured slots (`action`, `object`, `location`) for Vision-Language-Action model training
- **Model fine-tuning** -- replace SSD MobileNet V2 with a model fine-tuned on domain-specific robot footage using the `fit()` method in the ML backend
- **End-effector coverage** -- supplement COCO images with dedicated hand-object interaction datasets such as DEXYCB for improved `end_effector` annotation coverage
- **Instruction validation** -- extend the consistency checker to flag instructions not phrased as commands, ensuring all language annotations are actionable robot instructions
- **Real sensor integration** -- replace synthetic joint data with real robot sensor logs synchronised to camera frames using ROS bag files or similar

---

## Tech Stack

| Component | Technology |
|---|---|
| Annotation UI | Label Studio 1.23 |
| ML backend framework | label-studio-ml |
| Pre-labeling model | SSD MobileNet V2 (TF Hub) |
| ML framework | TensorFlow 2.21 |
| Sentence embeddings | sentence-transformers |
| Multimodal storage | HDF5 via h5py |
| Export format | COCO JSON |
| Language | Python 3.11 |

---

## License

MIT
