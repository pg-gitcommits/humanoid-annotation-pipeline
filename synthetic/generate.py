# Generate a synthetic multimodal dataset simulating robot manipulation tasks
# Each sample contains joint angles, gripper state, action phase,
# a natural language instruction, and a timestamp

import os
import json
import h5py
import numpy as np
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

OUTPUT_DIR = Path(__file__).parent.parent / "data" / "exports"
OUTPUT_HDF5 = OUTPUT_DIR / "synthetic_manipulation_dataset.h5"
OUTPUT_JSON = OUTPUT_DIR / "synthetic_manipulation_dataset.json"

NUM_SEQUENCES = 20
STEPS_PER_SEQUENCE = 5
TIME_STEP = 0.5

# Action phases in order
PHASES = ["reaching", "grasping", "holding", "placing", "releasing"]

# Gripper state ranges per phase (0.0 = open, 1.0 = closed)
GRIPPER_RANGES = {
    "reaching":  (0.0, 0.2),
    "grasping":  (0.4, 0.8),
    "holding":   (0.8, 1.0),
    "placing":   (0.7, 0.9),
    "releasing": (0.0, 0.3),
}

# Joint angle ranges per phase in degrees (6 DOF arm)
# format: (min, max) per joint
JOINT_RANGES = {
    "reaching":  [(-10, 30), (-60, -20), (40, 80),  (10, 30),  (-10, 10), (-5, 5)],
    "grasping":  [(20, 50),  (-80, -40), (60, 100), (20, 40),  (-20, 20), (-10, 10)],
    "holding":   [(20, 50),  (-80, -40), (60, 100), (20, 40),  (-20, 20), (-10, 10)],
    "placing":   [(10, 40),  (-60, -20), (40, 80),  (30, 50),  (-15, 15), (-8, 8)],
    "releasing": [(10, 40),  (-60, -20), (40, 80),  (30, 50),  (-15, 15), (-8, 8)],
}

# Instruction templates per phase
INSTRUCTIONS = {
    "reaching":  [
        "pick up the object on the surface",
        "reach for the tool on the left",
        "move toward the object in front of you",
        "extend your arm toward the target object",
    ],
    "grasping":  [
        "grasp the object firmly",
        "close your hand around the tool",
        "grip the object on the surface",
        "secure the item in your hand",
    ],
    "holding":   [
        "hold the object steady",
        "maintain your grip on the tool",
        "keep holding the object",
        "stabilize the item in your grasp",
    ],
    "placing":   [
        "place the object at the target location",
        "move the tool to the designated surface",
        "position the object carefully",
        "bring the item to the destination",
    ],
    "releasing": [
        "release the object gently",
        "open your hand and let go",
        "put down the tool",
        "release your grip on the item",
    ],
}

def generate_joint_angles(phase):
    ranges = JOINT_RANGES[phase]
    return [round(float(np.random.uniform(low, high)), 2) for low, high in ranges]

def generate_gripper_state(phase):
    low, high = GRIPPER_RANGES[phase]
    return round(float(np.random.uniform(low, high)), 3)

def generate_instruction(phase):
    return np.random.choice(INSTRUCTIONS[phase])

def generate_sequence(sequence_id):
    samples = []
    timestamp = 0.0

    for step, phase in enumerate(PHASES):
        sample = {
            "sequence_id":    sequence_id,
            "step":           step,
            "timestamp":      round(timestamp, 2),
            "action_phase":   phase,
            "joint_angles":   generate_joint_angles(phase),
            "gripper_state":  generate_gripper_state(phase),
            "instruction":    generate_instruction(phase),
        }
        samples.append(sample)
        timestamp += TIME_STEP

    return samples

def save_hdf5(all_samples):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    with h5py.File(OUTPUT_HDF5, "w") as f:
        f.attrs["description"] = "Synthetic robot manipulation dataset"
        f.attrs["ontology"]    = "base_manipulation_ontology"
        f.attrs["dof"]         = 6
        f.attrs["num_samples"] = len(all_samples)

        for i, sample in enumerate(all_samples):
            grp = f.create_group(f"sample_{i:04d}")
            grp.attrs["sequence_id"]   = sample["sequence_id"]
            grp.attrs["step"]          = sample["step"]
            grp.attrs["timestamp"]     = sample["timestamp"]
            grp.attrs["action_phase"]  = sample["action_phase"].encode("utf-8")
            grp.attrs["instruction"]   = sample["instruction"].encode("utf-8")
            grp.attrs["gripper_state"] = sample["gripper_state"]
            grp.create_dataset(
                "joint_angles",
                data=np.array(sample["joint_angles"], dtype=np.float32)
            )

    print(f"HDF5 saved to {OUTPUT_HDF5}")

def save_json(all_samples):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_JSON, "w") as f:
        json.dump(all_samples, f, indent=2)
    print(f"JSON saved to {OUTPUT_JSON}")

def main():
    print(f"Generating {NUM_SEQUENCES} sequences x {STEPS_PER_SEQUENCE} steps ...")

    all_samples = []
    for seq_id in range(NUM_SEQUENCES):
        sequence = generate_sequence(seq_id)
        all_samples.extend(sequence)

    print(f"Total samples: {len(all_samples)}")

    save_hdf5(all_samples)
    save_json(all_samples)

    print("\nSample preview:")
    for s in all_samples[:3]:
        print(f"  seq={s['sequence_id']} step={s['step']} "
              f"phase={s['action_phase']} "
              f"gripper={s['gripper_state']} "
              f"joints={s['joint_angles']}")

if __name__ == "__main__":
    main()
