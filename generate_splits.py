"""
Generate Train/Validation/Test Splits from manifest.json
Creates JSONL files required for the training script.
"""

import json
import os
import random
from pathlib import Path

# Configuration
SCRIPT_DIR = Path(__file__).parent.resolve()
AUDIO_DATASET_DIR = SCRIPT_DIR / "audio-dataset"
MANIFEST_FILE = AUDIO_DATASET_DIR / "manifest.json"
DATA_DIR = SCRIPT_DIR / "data"  # Where to save the splits

# Split ratios
TRAIN_RATIO = 0.8
VAL_RATIO = 0.1
TEST_RATIO = 0.1

# Random seed for reproducibility
RANDOM_SEED = 42


def main():
    print("📊 Generating Train/Validation/Test Splits")
    print("=" * 60)

    # Load manifest
    if not MANIFEST_FILE.exists():
        print(f"❌ Manifest not found: {MANIFEST_FILE}")
        return

    with open(MANIFEST_FILE, 'r', encoding='utf-8') as f:
        manifest = json.load(f)

    # New manifest is a plain list, not an object with 'files' key
    files = manifest if isinstance(
        manifest, list) else manifest.get('files', [])
    total_count = len(files)
    print(f"📁 Total audio files: {total_count}")

    # Shuffle for random split
    random.seed(RANDOM_SEED)
    random.shuffle(files)

    # Calculate split sizes
    train_size = int(total_count * TRAIN_RATIO)
    val_size = int(total_count * VAL_RATIO)
    test_size = total_count - train_size - val_size

    print(f"\n📈 Split sizes:")
    print(f"   Train: {train_size} ({TRAIN_RATIO*100:.0f}%)")
    print(f"   Validation: {val_size} ({VAL_RATIO*100:.0f}%)")
    print(f"   Test: {test_size} ({TEST_RATIO*100:.0f}%)")

    # Split data
    train_files = files[:train_size]
    val_files = files[train_size:train_size + val_size]
    test_files = files[train_size + val_size:]

    # Create data directory
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    # Convert to JSONL format expected by training script
    def convert_to_jsonl_entry(entry):
        """Convert manifest entry to JSONL format for training"""
        # Use relative path from data folder (audio-dataset is sibling)
        audio_path = "../audio-dataset/" + entry['audio']
        return {
            'audio_filepath': audio_path,
            'text': entry['sentence'],
            'duration': entry['duration']
        }

    # Write train.jsonl
    train_jsonl = DATA_DIR / "train.jsonl"
    with open(train_jsonl, 'w', encoding='utf-8') as f:
        for entry in train_files:
            f.write(json.dumps(convert_to_jsonl_entry(
                entry), ensure_ascii=False) + '\n')
    print(f"\n✅ Created: {train_jsonl}")

    # Write validation.jsonl
    val_jsonl = DATA_DIR / "validation.jsonl"
    with open(val_jsonl, 'w', encoding='utf-8') as f:
        for entry in val_files:
            f.write(json.dumps(convert_to_jsonl_entry(
                entry), ensure_ascii=False) + '\n')
    print(f"✅ Created: {val_jsonl}")

    # Write test.jsonl
    test_jsonl = DATA_DIR / "test.jsonl"
    with open(test_jsonl, 'w', encoding='utf-8') as f:
        for entry in test_files:
            f.write(json.dumps(convert_to_jsonl_entry(
                entry), ensure_ascii=False) + '\n')
    print(f"✅ Created: {test_jsonl}")

    print(f"\n📂 All splits saved to: {DATA_DIR}")
    print("\n" + "=" * 60)
    print("✨ Ready for training! Run: python train.py")
    print("=" * 60)


if __name__ == "__main__":
    main()
