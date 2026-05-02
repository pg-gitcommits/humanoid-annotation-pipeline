# Check instruction text across annotated samples for semantic inconsistency
# Uses sentence embeddings to find instructions that mean the same thing
# but are worded differently -- flags them for normalisation

import os
import json
import requests
import numpy as np
from pathlib import Path
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

load_dotenv()

HOST       = os.getenv("LABEL_STUDIO_HOST")
API_KEY    = os.getenv("LABEL_STUDIO_API_KEY")
PROJECT_ID = os.getenv("LABEL_STUDIO_PROJECT_ID")

HEADERS = {"Authorization": f"Token {API_KEY}"}

# Similarity threshold -- pairs above this are flagged as potential duplicates
SIMILARITY_THRESHOLD = 0.85

OUTPUT_DIR    = Path(__file__).parent.parent / "data" / "exports"
OUTPUT_REPORT = OUTPUT_DIR / "consistency_report.json"


def fetch_annotations():
    url = f"{HOST}/api/tasks?project={PROJECT_ID}&page_size=100"
    response = requests.get(url, headers=HEADERS)
    response.raise_for_status()
    tasks = response.json()["tasks"]

    instructions = []
    for task in tasks:
        task_id = task["id"]
        task_url = f"{HOST}/api/tasks/{task_id}/"
        task_response = requests.get(task_url, headers=HEADERS)
        task_response.raise_for_status()
        task_data = task_response.json()

        for annotation in task_data.get("annotations", []):
            for region in annotation.get("result", []):
                if region.get("type") == "textarea":
                    text = region.get("value", {}).get("text", [])
                    if text and text[0].strip():
                        instructions.append({
                            "task_id":     task_id,
                            "annotation":  annotation["id"],
                            "instruction": text[0].strip(),
                        })

    return instructions


def check_consistency(instructions):
    if len(instructions) < 2:
        print("Not enough instructions to compare. Annotate more tasks first.")
        return []

    print(f"Loading sentence transformer model ...")
    model = SentenceTransformer("all-MiniLM-L6-v2")

    texts = [item["instruction"] for item in instructions]
    print(f"Encoding {len(texts)} instructions ...")
    embeddings = model.encode(texts)

    similarity_matrix = cosine_similarity(embeddings)

    flagged = []
    for i in range(len(instructions)):
        for j in range(i + 1, len(instructions)):
            score = float(similarity_matrix[i][j])
            if score >= SIMILARITY_THRESHOLD:
                if instructions[i]["instruction"] != instructions[j]["instruction"]:
                    flagged.append({
                        "similarity":     round(score, 3),
                        "task_a":         instructions[i]["task_id"],
                        "instruction_a":  instructions[i]["instruction"],
                        "task_b":         instructions[j]["task_id"],
                        "instruction_b":  instructions[j]["instruction"],
                        "recommendation": "normalise to one consistent phrasing",
                    })

    flagged.sort(key=lambda x: x["similarity"], reverse=True)
    return flagged


def save_report(instructions, flagged):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    report = {
        "total_instructions": len(instructions),
        "flagged_pairs":      len(flagged),
        "threshold":          SIMILARITY_THRESHOLD,
        "flags":              flagged,
    }
    with open(OUTPUT_REPORT, "w") as f:
        json.dump(report, f, indent=2)
    print(f"Report saved to {OUTPUT_REPORT}")
    return report


def main():
    print("Fetching annotations from Label Studio ...")
    instructions = fetch_annotations()
    print(f"Found {len(instructions)} instructions across annotated tasks")

    if not instructions:
        print("No instructions found. Make sure you have typed instructions")
        print("in the TextArea field when annotating tasks.")
        return

    print("\nInstructions found:")
    for item in instructions:
        print(f"  Task {item['task_id']}: {item['instruction']}")

    print("\nChecking consistency ...")
    flagged = check_consistency(instructions)

    report = save_report(instructions, flagged)

    print(f"\nResults:")
    print(f"  Total instructions: {report['total_instructions']}")
    print(f"  Flagged pairs:      {report['flagged_pairs']}")

    if flagged:
        print("\nFlagged pairs (similar but differently worded):")
        for flag in flagged[:5]:
            print(f"\n  Similarity: {flag['similarity']}")
            print(f"  Task {flag['task_a']}: {flag['instruction_a']}")
            print(f"  Task {flag['task_b']}: {flag['instruction_b']}")
            print(f"  Action: {flag['recommendation']}")
    else:
        print("\n  No inconsistencies found.")


if __name__ == "__main__":
    main()
