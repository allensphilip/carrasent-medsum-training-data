# KB-Whisper Fine-tuning Package

This package contains everything needed to fine-tune KB-Whisper on Swedish medical terminology.

## Folder Structure

```
dist/
├── audio-dataset/           # Audio files and manifest
│   ├── audio/               # WAV files (16kHz)
│   ├── metadata/            # Text metadata files
│   └── manifest.json        # Master manifest with all entries
├── data/                    # Generated after running generate_splits.py
│   ├── train.jsonl          # Training data (80%)
│   ├── validation.jsonl     # Validation data (10%)
│   └── test.jsonl           # Test data (10%)
├── whisper-finetuned/       # Output directory (created during training)
├── generate_splits.py       # Script to create train/val/test splits
├── train.py                 # Main training script
└── README.md                # This file
```

## Quick Start

### 1. Generate Data Splits

```bash
python generate_splits.py
```

This creates `train.jsonl`, `validation.jsonl`, and `test.jsonl` in the `data/` folder.

### 2. Start Training

```bash
python train.py
```

### 3. Resume Training from Checkpoint

To resume from an existing checkpoint, simply run the training script again:

```bash
python train.py
```

The script will automatically detect and resume from the latest checkpoint.

To specify a specific checkpoint:

```bash
# Edit config in train.py or use environment variable
python train.py
# When prompted, confirm to resume from the detected checkpoint
```

## Continuing Previous Training

If you trained on a different dataset and want to continue with this new data:

1. **Copy your existing checkpoint folder** to this `dist/` directory:

   ```bash
   cp -r /path/to/previous/whisper-finetuned ./
   ```

2. **Run training** - it will auto-detect and resume:

   ```bash
   python train.py
   ```

3. **Or start fresh** if you want to fine-tune the base model on this data only:
   - Delete or rename the `whisper-finetuned` folder
   - Run `python train.py`

## Configuration

Key settings in `train.py`:

| Setting                       | Default                  | Description                      |
| ----------------------------- | ------------------------ | -------------------------------- |
| `model_name`                  | `KBLab/kb-whisper-large` | Base model to fine-tune          |
| `num_train_epochs`            | 5                        | Number of training epochs        |
| `per_device_train_batch_size` | 8                        | Batch size per GPU               |
| `learning_rate`               | 3e-5                     | Initial learning rate            |
| `freeze_strategy`             | `progressive`            | Layer freezing strategy          |
| `resume_from_checkpoint`      | True                     | Auto-resume if checkpoint exists |

## Requirements

```bash
pip install torch transformers datasets evaluate jiwer tqdm
```

## Dataset Info

- **Source**: Swedish medical terminology sentences
- **Audio Format**: 16kHz mono WAV files
- **Voices**: ElevenLabs TTS + Google Cloud TTS (Chirp3-HD)
- **Total Files**: ~659 audio samples (varies by manifest)
