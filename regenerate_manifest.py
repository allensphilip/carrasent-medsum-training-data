#!/usr/bin/env python3
"""
Regenerate manifest.json from audio files and metadata text files.
Scans audio folder and matches with metadata to create a complete manifest.
Only includes: audio path, text/sentence, duration (no gender/term)
"""

import os
import json
import wave
from pathlib import Path


def get_audio_duration(audio_path):
    """Get duration of audio file in seconds"""
    try:
        with wave.open(str(audio_path), 'rb') as audio:
            frames = audio.getnframes()
            rate = audio.getframerate()
            duration = frames / float(rate)
            return round(duration, 2)
    except Exception as e:
        print(f"Error reading {audio_path}: {e}")
        return 0.0


def regenerate_manifest(audio_dir, metadata_dir, output_path):
    """
    Regenerate manifest by scanning audio files and matching with metadata.

    Metadata files are text files with format: metadata_XXXX_YY.txt
    Audio files have format: audio_XXXX_YY.wav

    Only includes: audio path, sentence, duration
    """

    print(f"Scanning audio directory: {audio_dir}")
    print(f"Looking for metadata in: {metadata_dir}")

    # Scan audio files
    audio_files = sorted(
        [f for f in os.listdir(audio_dir) if f.endswith('.wav')])
    print(f"Found {len(audio_files)} audio files")

    manifest_entries = []
    missing_metadata = []

    for audio_file in audio_files:
        audio_path = os.path.join(audio_dir, audio_file)

        # Get corresponding metadata file
        # audio_0001_01.wav -> metadata_0001_01.txt
        metadata_filename = audio_file.replace(
            'audio_', 'metadata_').replace('.wav', '.txt')
        metadata_path = os.path.join(metadata_dir, metadata_filename)

        # Get duration
        duration = get_audio_duration(audio_path)

        # Read metadata (sentence text)
        if os.path.exists(metadata_path):
            try:
                with open(metadata_path, 'r', encoding='utf-8') as f:
                    sentence = f.read().strip()
            except Exception as e:
                print(f"Error reading {metadata_path}: {e}")
                missing_metadata.append(audio_file)
                continue
        else:
            missing_metadata.append(audio_file)
            continue

        if not sentence:
            missing_metadata.append(audio_file)
            continue

        # Create entry (simplified - no gender/term)
        entry = {
            "audio": f"audio/{audio_file}",
            "sentence": sentence,
            "duration": duration
        }
        manifest_entries.append(entry)

    # Save manifest
    print(f"\nCreating manifest with {len(manifest_entries)} entries")

    if missing_metadata:
        print(f"Warning: {len(missing_metadata)} files missing metadata:")
        for f in missing_metadata[:10]:
            print(f"  - {f}")
        if len(missing_metadata) > 10:
            print(f"  ... and {len(missing_metadata) - 10} more")

    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(manifest_entries, f, ensure_ascii=False, indent=2)

    print(f"\n✓ Manifest saved to: {output_path}")
    print(f"  Total entries: {len(manifest_entries)}")

    # Calculate total duration
    total_duration = sum(e['duration'] for e in manifest_entries)
    print(f"  Total audio duration: {total_duration/60:.1f} minutes")

    return manifest_entries


if __name__ == "__main__":
    import sys

    # Default paths - adjust as needed
    base_dir = os.path.dirname(os.path.abspath(__file__))

    audio_dir = os.path.join(base_dir, "audio-dataset", "audio")
    metadata_dir = os.path.join(base_dir, "audio-dataset", "metadata")
    output_path = os.path.join(base_dir, "audio-dataset", "manifest.json")

    # Command line args
    if len(sys.argv) >= 2:
        audio_dir = sys.argv[1]
    if len(sys.argv) >= 3:
        metadata_dir = sys.argv[2]
    if len(sys.argv) >= 4:
        output_path = sys.argv[3]

    print("=" * 60)
    print("REGENERATE MANIFEST FROM AUDIO + METADATA")
    print("=" * 60)

    regenerate_manifest(audio_dir, metadata_dir, output_path)

    print("\n✨ Done!")
