"""
Optimized KB-Whisper Fine-tuning Script - Balanced for Quality & Efficiency
Best practices for achieving excellent fine-tuning results on NVIDIA L40S (46GB)
"""

import os
import torch
from dataclasses import dataclass, field
from typing import Any, Dict, List, Union
from transformers import (
    WhisperForConditionalGeneration,
    WhisperProcessor,
    WhisperFeatureExtractor,
    WhisperTokenizer,
    Seq2SeqTrainingArguments,
    Seq2SeqTrainer,
    TrainerCallback,
    EarlyStoppingCallback
)
from datasets import load_dataset, DatasetDict, Audio
import evaluate
from functools import partial
import numpy as np


# ============================================================================
# CONFIGURATION - Research-backed settings for best results
# ============================================================================

@dataclass
class TrainingConfig:
    # Model - Start fresh from base KB-Whisper large
    model_name: str = "KBLab/kb-whisper-large"

    # Dataset (replace with your dataset)
    dataset_name: str = "mozilla-foundation/common_voice_11_0"
    dataset_config: str = "sv-SE"  # Swedish for KB-Whisper
    dataset_split_train: str = "train"
    dataset_split_eval: str = "validation"

    # Dataset processing (HF datasets safety)
    map_num_proc: int = 1  # MUST be 1 for audio decoding
    normalize_text: bool = True  # Text normalization toggle

    # Whisper behavior
    force_language: bool = True  # Enforce language/task tokens

    # LAYER FREEZING CONFIGURATION - OPTIMIZED FOR DOMAIN ADAPTATION
    # Freeze strategy: 'most' recommended for learning new terminology
    freeze_strategy: str = "most"  # Freeze most layers, train only last few

    # Specific layer control
    freeze_encoder: bool = True  # Always freeze encoder for domain adaptation
    # Freeze first N decoder layers (out of 32) - only train last 4
    decoder_layers_to_freeze: int = 28
    freeze_embed_positions: bool = True  # Freeze positional embeddings

    # Progressive unfreezing - DISABLED for domain adaptation
    use_progressive_unfreezing: bool = False
    unfreeze_schedule: List[tuple] = field(
        default_factory=lambda: [])  # Not used when freeze_strategy='most'

    # Or use local dataset
    use_local_dataset: bool = True
    # Contains train.jsonl, validation.jsonl, test.jsonl
    local_data_path: str = "./data"

    # Training parameters - OPTIMIZED FOR MEDICAL TERMINOLOGY
    output_dir: str = "./whisper-finetuned-medical-v2"
    num_train_epochs: int = 5  # Balanced for learning without overfitting
    per_device_train_batch_size: int = 8  # Moderate batch size
    per_device_eval_batch_size: int = 8
    gradient_accumulation_steps: int = 4  # Effective batch size: 32

    # Learning rate strategy - OPTIMAL for domain adaptation
    learning_rate: float = 1e-5  # Standard fine-tuning LR
    warmup_ratio: float = 0.1  # Good warmup
    lr_scheduler_type: str = "cosine"  # Cosine decay works best
    weight_decay: float = 0.01  # Regularization
    max_grad_norm: float = 1.0  # Gradient clipping

    # Optimization
    fp16: bool = False
    bf16: bool = True  # Better for L40S
    gradient_checkpointing: bool = True
    optim: str = "adamw_torch"  # Standard AdamW for stability
    adam_beta1: float = 0.9
    adam_beta2: float = 0.999
    adam_epsilon: float = 1e-8

    # Logging and evaluation - MORE FREQUENT for quality
    logging_steps: int = 10
    eval_steps: int = 250  # More frequent evaluation
    save_steps: int = 250
    save_total_limit: int = 3  # Keep only 3 checkpoints to save space
    load_best_model_at_end: bool = True
    metric_for_best_model: str = "wer"
    greater_is_better: bool = False

    # Checkpoint management
    # Start fresh (we cleaned old checkpoints)
    resume_from_checkpoint: bool = False
    save_safetensors: bool = True  # Use safetensors format (recommended)
    save_only_model: bool = False  # Save optimizer state for resuming

    # Logging and tracking
    run_name: str = None  # Will be auto-generated with timestamp
    logging_dir: str = None  # Will be set to output_dir/runs
    csv_log_file: str = "training_metrics.csv"  # CSV file for metrics

    # Early stopping for preventing overfitting
    early_stopping_patience: int = 3  # Stop if no improvement for 3 evals
    early_stopping_threshold: float = 0.001

    # Mozilla Common Voice test evaluation
    evaluate_mozilla_test: bool = True  # Evaluate on Mozilla to check general Swedish
    mozilla_dataset: str = "mozilla-foundation/common_voice_11_0"
    mozilla_config: str = "sv-SE"
    mozilla_test_samples: int = 100  # Number of Mozilla test samples to evaluate

    # Data processing
    max_audio_length_seconds: float = 30.0
    min_audio_length_seconds: float = 0.5  # Filter very short audio
    max_label_length: int = 448

    # Data augmentation options
    apply_spec_augment: bool = False  # Enable for more robustness

    # Audio quality/length filtering
    # Enable audio duration/length filtering
    enable_audio_quality_check: bool = False

    # Performance
    dataloader_num_workers: int = 4  # Reduced for stability
    dataloader_pin_memory: bool = True
    torch_compile: bool = False  # Disabled for compatibility

    # Language and task
    language: str = "Swedish"  # Change to your language
    task: str = "transcribe"  # or "translate"

    # Evaluation strategy
    generation_max_length: int = 225
    generation_num_beams: int = 5  # Beam search for better quality


config = TrainingConfig()


# ============================================================================
# LAYER FREEZING UTILITIES
# ============================================================================

def freeze_model_layers(model, config):
    """
    Freeze specified layers of the Whisper model to prevent overfitting.

    Whisper Architecture:
    - Encoder: 32 layers (for large model)
    - Decoder: 32 layers (for large model)
    - Embeddings and position encodings

    Recommended strategies:
    1. "none": Train all layers (risky, may overfit)
    2. "encoder": Freeze encoder, train decoder (moderate)
    3. "most": Freeze encoder + most decoder layers (recommended)
    4. "progressive": Gradually unfreeze layers during training
    """

    total_params = sum(p.numel() for p in model.parameters())

    print("\\n" + "=" * 80)
    print("🔒 LAYER FREEZING CONFIGURATION")
    print("=" * 80)
    print(f"Strategy: {config.freeze_strategy}")

    if config.freeze_strategy == "none":
        print("  All layers will be trained (no freezing)")
        trainable_params = total_params

    elif config.freeze_strategy == "encoder":
        # Freeze entire encoder
        for param in model.model.encoder.parameters():
            param.requires_grad = False
        print("  ✓ Encoder: FROZEN (all 32 layers)")
        print("  ✓ Decoder: TRAINABLE (all 32 layers)")

    elif config.freeze_strategy == "most":
        # Freeze encoder
        if config.freeze_encoder:
            for param in model.model.encoder.parameters():
                param.requires_grad = False
            print("  ✓ Encoder: FROZEN (all layers)")

        # Freeze embeddings
        if config.freeze_embed_positions:
            for param in model.model.decoder.embed_tokens.parameters():
                param.requires_grad = False
            for param in model.model.decoder.embed_positions.parameters():
                param.requires_grad = False
            print("  ✓ Embeddings: FROZEN")

        # Freeze specified decoder layers
        num_decoder_layers = len(model.model.decoder.layers)
        layers_to_freeze = min(
            config.decoder_layers_to_freeze, num_decoder_layers)

        for i in range(layers_to_freeze):
            for param in model.model.decoder.layers[i].parameters():
                param.requires_grad = False

        print(
            f"  ✓ Decoder: FROZEN first {layers_to_freeze}/{num_decoder_layers} layers")
        print(
            f"  ✓ Decoder: TRAINABLE last {num_decoder_layers - layers_to_freeze} layers")

        # Layer normalization and final projection are trainable
        print("  ✓ Layer norm & projection: TRAINABLE")

    elif config.freeze_strategy == "progressive":
        # Start with most frozen, unfreeze during training
        freeze_model_layers_for_progressive(model, config, epoch=0)
        print("  ✓ Progressive unfreezing enabled")
        print("  ✓ Will unfreeze layers according to schedule")

    else:
        raise ValueError(f"Unknown freeze_strategy: {config.freeze_strategy}")

    # Calculate trainable parameters
    trainable_params = sum(p.numel()
                           for p in model.parameters() if p.requires_grad)
    frozen_params = total_params - trainable_params

    print(f"\\n📊 Parameter Summary:")
    print(f"  Total parameters: {total_params / 1e6:.1f}M")
    print(
        f"  Trainable parameters: {trainable_params / 1e6:.1f}M ({100 * trainable_params / total_params:.1f}%)")
    print(
        f"  Frozen parameters: {frozen_params / 1e6:.1f}M ({100 * frozen_params / total_params:.1f}%)")
    print("=" * 80 + "\\n")

    return model


def freeze_model_layers_for_progressive(model, config, epoch):
    """Progressive unfreezing strategy"""
    # Start with everything frozen except last 2 decoder layers
    if epoch == 0:
        # Freeze encoder
        for param in model.model.encoder.parameters():
            param.requires_grad = False

        # Freeze all but last 2 decoder layers
        num_layers = len(model.model.decoder.layers)
        for i in range(num_layers - 2):
            for param in model.model.decoder.layers[i].parameters():
                param.requires_grad = False

        print(f"  Epoch 0: Training only last 2 decoder layers")

    # Unfreeze more layers progressively
    elif config.unfreeze_schedule:
        for schedule_epoch, layers_to_unfreeze in config.unfreeze_schedule:
            if epoch == schedule_epoch:
                num_layers = len(model.model.decoder.layers)
                start_layer = max(0, num_layers - layers_to_unfreeze)

                for i in range(start_layer, num_layers):
                    for param in model.model.decoder.layers[i].parameters():
                        param.requires_grad = True

                print(
                    f"  Epoch {epoch}: Unfroze last {layers_to_unfreeze} decoder layers")


def print_frozen_layers(model):
    """Debug function to print which layers are frozen"""
    print("\\n🔍 Layer-by-layer freeze status:")
    print("  Encoder:")
    for i, layer in enumerate(model.model.encoder.layers):
        trainable = any(p.requires_grad for p in layer.parameters())
        status = "TRAINABLE" if trainable else "FROZEN"
        print(f"    Layer {i:2d}: {status}")

    print("\\n  Decoder:")
    for i, layer in enumerate(model.model.decoder.layers):
        trainable = any(p.requires_grad for p in layer.parameters())
        status = "TRAINABLE" if trainable else "FROZEN"
        print(f"    Layer {i:2d}: {status}")


class ProgressiveUnfreezingCallback(TrainerCallback):
    """Callback to unfreeze layers progressively during training"""

    def __init__(self, config):
        self.config = config
        self.current_epoch = 0

    def on_epoch_begin(self, args, state, control, model, **kwargs):
        """Unfreeze layers at the start of each epoch if configured"""
        new_epoch = int(state.epoch)

        if new_epoch > self.current_epoch and self.config.use_progressive_unfreezing:
            freeze_model_layers_for_progressive(model, self.config, new_epoch)
            self.current_epoch = new_epoch

            # Recalculate trainable params
            trainable = sum(p.numel()
                            for p in model.parameters() if p.requires_grad)
            total = sum(p.numel() for p in model.parameters())
            print(
                f"\\n🔓 Epoch {new_epoch}: {trainable / 1e6:.1f}M/{total / 1e6:.1f}M trainable params\\n")


# ============================================================================
# GPU OPTIMIZATION SETUP
# ============================================================================

def setup_environment():
    """Configure environment for optimal training"""
    # Memory management
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    # Enable TF32 for Ampere+ GPUs (accuracy with speed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    # Set random seeds for reproducibility
    torch.manual_seed(42)
    np.random.seed(42)

    print(f"PyTorch version: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(
            f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
        print(f"CUDA Version: {torch.version.cuda}")


# ============================================================================
# DATA PREPARATION WITH QUALITY CHECKS
# ============================================================================

class DataCollatorSpeechSeq2SeqWithPadding:
    """Enhanced data collator with proper padding and attention masks"""

    def __init__(self, processor, decoder_start_token_id, forward_dtype=None):
        self.processor = processor
        self.decoder_start_token_id = decoder_start_token_id
        self.forward_dtype = forward_dtype

    def __call__(self, features: List[Dict[str, Union[List[int], torch.Tensor]]]) -> Dict[str, torch.Tensor]:
        # Split into input and labels
        input_features = [{"input_features": f["input_features"]}
                          for f in features]
        label_features = [{"input_ids": f["labels"]} for f in features]

        # Pad input features
        batch = self.processor.feature_extractor.pad(
            input_features, return_tensors="pt")

        # Cast to correct dtype if specified
        if self.forward_dtype is not None:
            batch["input_features"] = batch["input_features"].to(
                self.forward_dtype)

        # Pad labels
        labels_batch = self.processor.tokenizer.pad(
            label_features, return_tensors="pt")

        # Replace padding with -100 to ignore in loss
        labels = labels_batch["input_ids"].masked_fill(
            labels_batch.attention_mask.ne(1), -100
        )

        # Remove decoder_start_token_id if present at start
        if (labels[:, 0] == self.decoder_start_token_id).all().cpu().item():
            labels = labels[:, 1:]

        batch["labels"] = labels
        return batch


def prepare_dataset(processor, config):
    """Load and prepare dataset with quality filters"""

    print("\nLoading dataset...")

    if config.use_local_dataset:
        print(
            f"Loading local dataset from JSONL manifests in {config.local_data_path}...")
        data_files = {}
        if os.path.exists(os.path.join(config.local_data_path, "train.jsonl")):
            data_files["train"] = "train.jsonl"
        if os.path.exists(os.path.join(config.local_data_path, "validation.jsonl")):
            data_files["validation"] = "validation.jsonl"
        if os.path.exists(os.path.join(config.local_data_path, "test.jsonl")):
            data_files["test"] = "test.jsonl"

        if not data_files:
            raise ValueError(
                f"No jsonl files found in {config.local_data_path}. Run generate_manifest.py first.")

        raw_datasets = load_dataset(
            "json",
            data_dir=config.local_data_path,
            data_files=data_files,
        )
    else:
        raw_datasets = load_dataset(
            config.dataset_name,
            config.dataset_config,
            split=[config.dataset_split_train, config.dataset_split_eval],
            trust_remote_code=True
        )
        raw_datasets = DatasetDict({
            "train": raw_datasets[0],
            "validation": raw_datasets[1]
        })

    # Rename columns to match script expectations if necessary
    # Local manifest has "audio_filepath" and "text"
    # Script expects "audio" and "sentence"
    if "audio_filepath" in raw_datasets["train"].column_names:
        print("Renaming 'audio_filepath' to 'audio'...")
        raw_datasets = raw_datasets.rename_column("audio_filepath", "audio")

    if "text" in raw_datasets["train"].column_names:
        print("Renaming 'text' to 'sentence'...")
        raw_datasets = raw_datasets.rename_column("text", "sentence")

    print(f"Initial train samples: {len(raw_datasets['train'])}")
    print(f"Initial validation samples: {len(raw_datasets['validation'])}")
    if "test" in raw_datasets:
        print(f"Initial test samples: {len(raw_datasets['test'])}")

    # Resample audio to 16kHz
    raw_datasets = raw_datasets.cast_column(
        "audio", Audio(sampling_rate=16000))

    def normalize_text(text):
        return text.lower().strip()

    def prepare_sample(batch):
        """Process audio and text with quality checks"""
        audio = batch["audio"]

        # Compute input features
        batch["input_features"] = processor.feature_extractor(
            audio["array"],
            sampling_rate=audio["sampling_rate"]
        ).input_features[0]

        # Get and normalize text
        sentence = batch["sentence"]
        if config.normalize_text:
            sentence = normalize_text(sentence)

        # Encode text labels
        batch["labels"] = processor.tokenizer(sentence).input_ids

        # Use existing duration from JSONL if available, otherwise calculate
        if "duration" in batch:
            batch["audio_duration"] = batch["duration"]
        else:
            batch["audio_duration"] = len(
                audio["array"]) / audio["sampling_rate"]

        return batch

    # Process datasets
    print("\nProcessing audio and text...")
    vectorized_datasets = raw_datasets.map(
        prepare_sample,
        remove_columns=raw_datasets["train"].column_names,
        num_proc=config.map_num_proc
    )

    # Apply quality filters (only if enabled)
    if config.enable_audio_quality_check:
        def is_valid_sample(sample):
            """Filter based on length constraints"""
            audio_duration = sample["audio_duration"]
            label_length = len(sample["labels"])

            # Filter by audio duration
            if audio_duration < config.min_audio_length_seconds:
                return False
            if audio_duration > config.max_audio_length_seconds:
                return False

            # Filter by label length
            if label_length > config.max_label_length:
                return False
            if label_length < 1:  # Empty transcription
                return False

            return True

        print("\nApplying quality filters...")
        vectorized_datasets = vectorized_datasets.filter(
            is_valid_sample,
            num_proc=config.map_num_proc
        )

        print(f"Filtered train samples: {len(vectorized_datasets['train'])}")
        print(
            f"Filtered validation samples: {len(vectorized_datasets['validation'])}")
        if "test" in vectorized_datasets:
            print(f"Filtered test samples: {len(vectorized_datasets['test'])}")
    else:
        print("\nSkipping audio quality filters (disabled)")
        print(f"Train samples: {len(vectorized_datasets['train'])}")
        print(f"Validation samples: {len(vectorized_datasets['validation'])}")
        if "test" in vectorized_datasets:
            print(f"Test samples: {len(vectorized_datasets['test'])}")

    # Remove the duration column as it's no longer needed
    vectorized_datasets = vectorized_datasets.remove_columns(
        ["audio_duration"])

    return vectorized_datasets


# ============================================================================
# ENHANCED METRICS
# ============================================================================

def compute_metrics(pred, processor):
    """Compute comprehensive metrics"""
    wer_metric = evaluate.load("wer")
    cer_metric = evaluate.load("cer")

    pred_ids = pred.predictions
    label_ids = pred.label_ids

    # Replace -100 with pad_token_id
    label_ids[label_ids == -100] = processor.tokenizer.pad_token_id

    # Decode predictions and labels
    pred_str = processor.tokenizer.batch_decode(
        pred_ids, skip_special_tokens=True)
    label_str = processor.tokenizer.batch_decode(
        label_ids, skip_special_tokens=True)

    # Compute metrics
    wer = 100 * wer_metric.compute(predictions=pred_str, references=label_str)
    cer = 100 * cer_metric.compute(predictions=pred_str, references=label_str)

    return {
        "wer": wer,
        "cer": cer,
    }


# ============================================================================
# CSV LOGGING FOR METRICS TRACKING
# ============================================================================

class CSVMetricsLogger:
    """Logs all metrics to CSV file for easy analysis"""

    def __init__(self, output_dir, filename="training_metrics.csv"):
        self.csv_path = os.path.join(output_dir, filename)
        self.fieldnames = [
            'timestamp', 'epoch', 'step', 'loss', 'learning_rate',
            'eval_loss', 'eval_wer', 'eval_cer', 'eval_runtime',
            'train_runtime', 'train_samples_per_second', 'train_steps_per_second',
            'checkpoint_saved', 'is_best_model'
        ]
        self.initialize_csv()

    def initialize_csv(self):
        """Create CSV file with headers if it doesn't exist"""
        if not os.path.exists(self.csv_path):
            os.makedirs(os.path.dirname(self.csv_path), exist_ok=True)
            with open(self.csv_path, 'w', newline='') as f:
                import csv
                writer = csv.DictWriter(f, fieldnames=self.fieldnames)
                writer.writeheader()
            print(f"📊 Created CSV log file: {self.csv_path}")
        else:
            print(f"📊 Appending to existing CSV log: {self.csv_path}")

    def log_metrics(self, metrics_dict):
        """Append metrics to CSV"""
        import csv
        from datetime import datetime

        # Add timestamp
        metrics_dict['timestamp'] = datetime.now().strftime(
            '%Y-%m-%d %H:%M:%S')

        # Fill in missing fields with None
        row = {field: metrics_dict.get(field, None)
               for field in self.fieldnames}

        with open(self.csv_path, 'a', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=self.fieldnames)
            writer.writerow(row)
            f.flush()  # Ensure data is written for live dashboarding

    def get_summary_stats(self):
        """Read CSV and return summary statistics"""
        import csv
        import pandas as pd

        if not os.path.exists(self.csv_path):
            return None

        try:
            df = pd.read_csv(self.csv_path)
            return df
        except:
            return None


# ============================================================================
# CHECKPOINT MANAGEMENT
# ============================================================================

def find_latest_checkpoint(output_dir):
    """Find the latest checkpoint in output directory"""
    import glob
    import re

    checkpoints = glob.glob(os.path.join(output_dir, "checkpoint-*"))
    if not checkpoints:
        return None

    # Extract step numbers and find the latest
    checkpoint_steps = []
    for cp in checkpoints:
        match = re.search(r'checkpoint-(\d+)', cp)
        if match:
            checkpoint_steps.append((int(match.group(1)), cp))

    if not checkpoint_steps:
        return None

    # Return the checkpoint with highest step number
    latest = max(checkpoint_steps, key=lambda x: x[0])
    return latest[1]


def print_checkpoint_info(checkpoint_path):
    """Display information about a checkpoint"""
    if not checkpoint_path:
        return

    print(f"\n📁 Checkpoint Information:")
    print(f"  Path: {checkpoint_path}")

    # Check for trainer state
    trainer_state_path = os.path.join(checkpoint_path, "trainer_state.json")
    if os.path.exists(trainer_state_path):
        import json
        with open(trainer_state_path, 'r') as f:
            state = json.load(f)
            print(f"  Global Step: {state.get('global_step', 'N/A')}")
            print(f"  Epoch: {state.get('epoch', 'N/A')}")
            if 'best_metric' in state:
                print(f"  Best Metric: {state['best_metric']:.4f}")

    # Check checkpoint size
    total_size = 0
    for root, dirs, files in os.walk(checkpoint_path):
        total_size += sum(os.path.getsize(os.path.join(root, f))
                          for f in files)
    print(f"  Size: {total_size / 1e9:.2f} GB")


class CheckpointCallback(TrainerCallback):
    """Enhanced checkpoint management callback"""

    def on_save(self, args, state, control, **kwargs):
        """Log checkpoint creation"""
        checkpoint_folder = f"checkpoint-{state.global_step}"
        checkpoint_path = os.path.join(args.output_dir, checkpoint_folder)

        print(f"\n💾 Checkpoint saved: {checkpoint_folder}")
        print(f"   Step: {state.global_step}")
        print(f"   Epoch: {state.epoch:.2f}")

        # Log best metric if available
        if state.best_metric is not None:
            print(
                f"   Best {args.metric_for_best_model}: {state.best_metric:.4f}")


# ============================================================================
# CUSTOM CALLBACKS FOR MONITORING
# ============================================================================

class DetailedLoggingCallback(TrainerCallback):
    """Enhanced logging for better monitoring"""

    def __init__(self, csv_logger=None):
        self.best_wer = float('inf')
        self.csv_logger = csv_logger

    def on_log(self, args, state, control, logs, **kwargs):
        """Log training metrics to CSV"""
        if self.csv_logger and 'loss' in logs:
            metrics = {
                'epoch': state.epoch,
                'step': state.global_step,
                'loss': logs.get('loss'),
                'learning_rate': logs.get('learning_rate'),
                'train_runtime': logs.get('train_runtime'),
                'train_samples_per_second': logs.get('train_samples_per_second'),
                'train_steps_per_second': logs.get('train_steps_per_second'),
            }
            self.csv_logger.log_metrics(metrics)

        # Console logging
        if 'loss' in logs and state.global_step % 100 == 0:
            allocated = torch.cuda.memory_allocated() / 1e9
            reserved = torch.cuda.memory_reserved() / 1e9
            print(f"Step {state.global_step} | Loss: {logs['loss']:.4f} | "
                  f"LR: {logs.get('learning_rate', 0):.2e} | "
                  f"GPU: {allocated:.1f}GB/{reserved:.1f}GB")

    def on_evaluate(self, args, state, control, metrics, **kwargs):
        """Log evaluation metrics to CSV and console"""
        wer = metrics.get('eval_wer', None)
        cer = metrics.get('eval_cer', None)

        is_best = False
        if wer is not None:
            print(f"\n{'=' * 80}")
            print(f"Evaluation at step {state.global_step}:")
            print(f"  WER: {wer:.2f}%")
            if cer is not None:
                print(f"  CER: {cer:.2f}%")
            print(f"  Eval Loss: {metrics.get('eval_loss', 0):.4f}")
            print(f"  Eval Runtime: {metrics.get('eval_runtime', 0):.2f}s")

            if wer < self.best_wer:
                improvement = self.best_wer - wer
                self.best_wer = wer
                is_best = True
                print(f"  🎉 New best WER! (improved by {improvement:.2f}%)")

            print(f"{'=' * 80}\n")

        # Log to CSV
        if self.csv_logger:
            eval_metrics = {
                'epoch': state.epoch,
                'step': state.global_step,
                'eval_loss': metrics.get('eval_loss'),
                'eval_wer': metrics.get('eval_wer'),
                'eval_cer': metrics.get('eval_cer'),
                'eval_runtime': metrics.get('eval_runtime'),
                'is_best_model': is_best,
            }
            self.csv_logger.log_metrics(eval_metrics)

    def on_save(self, args, state, control, **kwargs):
        """Log checkpoint saves to CSV"""
        if self.csv_logger:
            checkpoint_metrics = {
                'epoch': state.epoch,
                'step': state.global_step,
                'checkpoint_saved': True,
            }
            self.csv_logger.log_metrics(checkpoint_metrics)


# ============================================================================
# MODEL CONFIGURATION FOR QUALITY
# ============================================================================

def configure_model_for_training(model, processor, config):
    """Apply model configurations for optimal fine-tuning"""

    # Enable gradient checkpointing for memory efficiency
    if config.gradient_checkpointing:
        model.config.use_cache = False
        model.gradient_checkpointing_enable()

    # Configure generation settings using the model's existing GenerationConfig
    # This preserves Whisper-specific attributes like lang_to_id
    gen_config = model.generation_config

    if config.force_language:
        # Avoid redundant forced_decoder_ids if task/language already set in gen_config
        gen_config.language = config.language
        gen_config.task = config.task
        # Let transformers handle tokens from language/task
        gen_config.forced_decoder_ids = None
        model.generation_config = gen_config
        model.config.forced_decoder_ids = None
    else:
        gen_config.forced_decoder_ids = None
        model.generation_config = gen_config
        model.config.forced_decoder_ids = None

    # Apply SpecAugment if requested
    if config.apply_spec_augment:
        model.config.apply_spec_augment = True
        model.config.mask_time_prob = 0.05
        model.config.mask_time_length = 10
        model.config.mask_feature_prob = 0.05
        model.config.mask_feature_length = 10

    return model


# ============================================================================
# MAIN TRAINING FUNCTION
# ============================================================================

def main():
    """Main training pipeline with best practices"""

    # Setup
    setup_environment()

    print("\n" + "=" * 80)
    print("KB-WHISPER FINE-TUNING - QUALITY-OPTIMIZED PIPELINE")
    print("=" * 80)

    # Set up run name with timestamp
    from datetime import datetime
    if config.run_name is None:
        config.run_name = f"whisper-{datetime.now().strftime('%Y%m%d-%H%M%S')}"

    # Set up logging directory
    if config.logging_dir is None:
        config.logging_dir = os.path.join(
            config.output_dir, "runs", config.run_name)

    print(f"\n📝 Run name: {config.run_name}")
    print(f"📊 TensorBoard logs: {config.logging_dir}")
    print(f"💾 Checkpoints: {config.output_dir}")

    # Initialize CSV logger
    csv_logger = CSVMetricsLogger(config.output_dir, config.csv_log_file)

    # Check for existing checkpoints
    checkpoint_path = None
    if config.resume_from_checkpoint and os.path.exists(config.output_dir):
        checkpoint_path = find_latest_checkpoint(config.output_dir)
        if checkpoint_path:
            print(f"\n🔄 Found existing checkpoint - will resume training")
            print_checkpoint_info(checkpoint_path)

            user_input = input(
                "\nResume from this checkpoint? [Y/n]: ").strip().lower()
            if user_input == 'n':
                checkpoint_path = None
                print("Starting fresh training...")
            else:
                print("Resuming from checkpoint...")
        else:
            print("\n✨ No existing checkpoints found - starting fresh training")

    # Print TensorBoard instructions
    print("\n" + "=" * 80)
    print("📈 TENSORBOARD SETUP")
    print("=" * 80)
    print("\nTo view live training progress, run this in another terminal:")
    print(f"\n  tensorboard --logdir={config.output_dir}/runs --port=6006")
    print("\nThen open in browser: http://localhost:6006")
    print("\nTensorBoard will show:")
    print("  • Training/Validation Loss curves")
    print("  • WER/CER metrics over time")
    print("  • Learning rate schedule")
    print("  • Gradient norms")
    print("  • GPU memory usage")
    print("=" * 80)

    # Load processor components
    print("\nLoading model components...")

    feature_extractor = WhisperFeatureExtractor.from_pretrained(
        config.model_name)
    tokenizer = WhisperTokenizer.from_pretrained(
        config.model_name,
        language=config.language,
        task=config.task
    )
    processor = WhisperProcessor.from_pretrained(
        config.model_name,
        language=config.language,
        task=config.task
    )

    # Load model
    print(f"Loading model: {config.model_name}")
    model = WhisperForConditionalGeneration.from_pretrained(
        config.model_name,
        torch_dtype=torch.bfloat16 if config.bf16 else torch.float32,
    )

    # Configure model
    model = configure_model_for_training(model, processor, config)

    print(f"✓ Model loaded successfully")
    print(f"  Total parameters: {model.num_parameters() / 1e6:.1f}M")
    print(
        f"  Trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6:.1f}M")

    # APPLY LAYER FREEZING
    model = freeze_model_layers(model, config)

    # Prepare dataset
    print("\n" + "=" * 80)
    print("DATASET PREPARATION")
    print("=" * 80)

    vectorized_datasets = prepare_dataset(processor, config)

    # Data collator
    data_collator = DataCollatorSpeechSeq2SeqWithPadding(
        processor=processor,
        decoder_start_token_id=model.config.decoder_start_token_id,
        forward_dtype=model.dtype
    )

    # Calculate total training steps
    total_steps = (
        len(vectorized_datasets["train"])
        // (config.per_device_train_batch_size * config.gradient_accumulation_steps)
        * config.num_train_epochs
    )
    warmup_steps = int(total_steps * config.warmup_ratio)

    print(f"\n📊 Training Configuration:")
    print(f"  Epochs: {config.num_train_epochs}")
    print(f"  Batch size per device: {config.per_device_train_batch_size}")
    print(
        f"  Gradient accumulation steps: {config.gradient_accumulation_steps}")
    print(
        f"  Effective batch size: {config.per_device_train_batch_size * config.gradient_accumulation_steps}")
    print(f"  Total training steps: {total_steps}")
    print(f"  Warmup steps: {warmup_steps}")
    print(f"  Learning rate: {config.learning_rate}")
    print(f"  LR scheduler: {config.lr_scheduler_type}")
    print(f"  Weight decay: {config.weight_decay}")
    print(
        f"\n📊 CSV Metrics: {os.path.join(config.output_dir, config.csv_log_file)}")

    # Training arguments
    training_args = Seq2SeqTrainingArguments(
        output_dir=config.output_dir,
        run_name=config.run_name,
        logging_dir=config.logging_dir,
        per_device_train_batch_size=config.per_device_train_batch_size,
        per_device_eval_batch_size=config.per_device_eval_batch_size,
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        learning_rate=config.learning_rate,
        warmup_ratio=config.warmup_ratio,
        lr_scheduler_type=config.lr_scheduler_type,
        weight_decay=config.weight_decay,
        max_grad_norm=config.max_grad_norm,
        num_train_epochs=config.num_train_epochs,
        gradient_checkpointing=config.gradient_checkpointing,
        fp16=config.fp16,
        bf16=config.bf16,
        eval_strategy="steps",
        eval_steps=config.eval_steps,
        save_steps=config.save_steps,
        save_total_limit=config.save_total_limit,
        load_best_model_at_end=config.load_best_model_at_end,
        metric_for_best_model=config.metric_for_best_model,
        greater_is_better=config.greater_is_better,
        logging_steps=config.logging_steps,
        report_to=["tensorboard"],
        push_to_hub=False,
        predict_with_generate=True,
        generation_max_length=config.generation_max_length,
        generation_num_beams=config.generation_num_beams,
        dataloader_num_workers=config.dataloader_num_workers,
        dataloader_pin_memory=config.dataloader_pin_memory,
        optim=config.optim,
        adam_beta1=config.adam_beta1,
        adam_beta2=config.adam_beta2,
        adam_epsilon=config.adam_epsilon,
        torch_compile=config.torch_compile,
        remove_unused_columns=False,
        label_names=["labels"],
        seed=42,
        # Checkpoint settings
        save_safetensors=config.save_safetensors,
        save_only_model=config.save_only_model,
    )

    # Initialize trainer
    trainer = Seq2SeqTrainer(
        args=training_args,
        model=model,
        train_dataset=vectorized_datasets["train"],
        eval_dataset=vectorized_datasets["validation"],
        data_collator=data_collator,
        compute_metrics=partial(compute_metrics, processor=processor),
        tokenizer=processor.feature_extractor,
        callbacks=[
            DetailedLoggingCallback(csv_logger=csv_logger),
            CheckpointCallback(),
            EarlyStoppingCallback(
                early_stopping_patience=config.early_stopping_patience,
                early_stopping_threshold=config.early_stopping_threshold
            )
        ] + ([ProgressiveUnfreezingCallback(config)] if config.use_progressive_unfreezing else []),
    )

    # Log initial configuration to CSV
    csv_logger.log_metrics({
        'step': 0,
        'epoch': 0,
        'checkpoint_saved': False,
        'is_best_model': False,
    })

    # Run initial evaluation (only if starting fresh)
    if checkpoint_path is None:
        print("\n" + "=" * 80)
        print("INITIAL EVALUATION (Baseline)")
        print("=" * 80)

        initial_metrics = trainer.evaluate()
        print(f"\nBaseline WER: {initial_metrics['eval_wer']:.2f}%")
        if 'eval_cer' in initial_metrics:
            print(f"Baseline CER: {initial_metrics['eval_cer']:.2f}%")
    else:
        # Load metrics from checkpoint
        initial_metrics = None
        print("\n⏭️  Skipping baseline evaluation (resuming from checkpoint)")

    # Start training
    print("\n" + "=" * 80)
    print("STARTING TRAINING")
    print("=" * 80 + "\n")

    # Train with checkpoint resumption
    trainer.train(resume_from_checkpoint=checkpoint_path)

    # Save final model
    print("\n" + "=" * 80)
    print("SAVING MODEL")
    print("=" * 80)

    trainer.save_model(config.output_dir)
    processor.save_pretrained(config.output_dir)

    print(f"✓ Model saved to: {config.output_dir}")

    # Final evaluation
    print("\n" + "=" * 80)
    print("FINAL EVALUATION")
    print("=" * 80)

    final_metrics = trainer.evaluate()

    print(f"\n📈 Training Results:")
    if initial_metrics:
        print(f"  Baseline WER: {initial_metrics['eval_wer']:.2f}%")
        print(f"  Final WER: {final_metrics['eval_wer']:.2f}%")
        print(
            f"  Improvement: {initial_metrics['eval_wer'] - final_metrics['eval_wer']:.2f}%")

        if 'eval_cer' in final_metrics:
            print(f"\n  Baseline CER: {initial_metrics['eval_cer']:.2f}%")
            print(f"  Final CER: {final_metrics['eval_cer']:.2f}%")
            print(
                f"  Improvement: {initial_metrics['eval_cer'] - final_metrics['eval_cer']:.2f}%")
    else:
        print(f"  Final WER: {final_metrics['eval_wer']:.2f}%")
        if 'eval_cer' in final_metrics:
            print(f"  Final CER: {final_metrics['eval_cer']:.2f}%")

    # Test set evaluation (if available)
    if "test" in vectorized_datasets:
        print("\n" + "=" * 80)
        print("TEST SET EVALUATION")
        print("=" * 80)

        test_metrics = trainer.evaluate(
            eval_dataset=vectorized_datasets["test"])

        print(f"\n🧪 Test Set Results:")
        print(f"  Test WER: {test_metrics['eval_wer']:.2f}%")
        if 'eval_cer' in test_metrics:
            print(f"  Test CER: {test_metrics['eval_cer']:.2f}%")
        print(f"  Test Loss: {test_metrics['eval_loss']:.4f}")

    # Mozilla Common Voice test evaluation (to check general Swedish performance)
    if config.evaluate_mozilla_test:
        print("\n" + "=" * 80)
        print("MOZILLA COMMON VOICE TEST (General Swedish)")
        print("=" * 80)

        try:
            print(
                f"\nLoading Mozilla Common Voice test set ({config.mozilla_test_samples} samples)...")

            # Load Mozilla test set
            mozilla_test = load_dataset(
                config.mozilla_dataset,
                config.mozilla_config,
                split=f"test[:{config.mozilla_test_samples}]",
                trust_remote_code=True
            )

            # Process Mozilla test set
            mozilla_test = mozilla_test.cast_column(
                "audio", Audio(sampling_rate=16000))

            def prepare_mozilla_sample(batch):
                audio = batch["audio"]
                batch["input_features"] = processor.feature_extractor(
                    audio["array"],
                    sampling_rate=audio["sampling_rate"]
                ).input_features[0]
                sentence = batch["sentence"].lower().strip()
                batch["labels"] = processor.tokenizer(sentence).input_ids
                return batch

            mozilla_test_processed = mozilla_test.map(
                prepare_mozilla_sample,
                remove_columns=mozilla_test.column_names,
                num_proc=1
            )

            # Evaluate on Mozilla test
            mozilla_metrics = trainer.evaluate(
                eval_dataset=mozilla_test_processed)

            print(f"\n🌍 Mozilla Common Voice Test Results:")
            print(f"  WER: {mozilla_metrics['eval_wer']:.2f}%")
            if 'eval_cer' in mozilla_metrics:
                print(f"  CER: {mozilla_metrics['eval_cer']:.2f}%")
            print(f"  Loss: {mozilla_metrics['eval_loss']:.4f}")

            # Log to CSV
            csv_logger.log_metrics({
                'step': -1,  # Special marker for Mozilla test
                'epoch': config.num_train_epochs,
                'eval_wer': mozilla_metrics['eval_wer'],
                'eval_cer': mozilla_metrics.get('eval_cer'),
                'eval_loss': mozilla_metrics['eval_loss'],
                'is_best_model': False,
            })

            print("\n💡 Compare this to base KB-Whisper (~7.5% WER on Swedish)")
            print("   If WER is significantly higher, the model may be overfitting.")

        except Exception as e:
            print(f"\n⚠️ Could not evaluate Mozilla test set: {e}")
            print("   This is optional - your custom test set evaluation is still valid.")

    print("\n" + "=" * 80)
    print("✨ TRAINING COMPLETE!")
    print("=" * 80)
    print(f"\n💾 All checkpoints saved in: {config.output_dir}")
    print(
        f"📊 CSV metrics log: {os.path.join(config.output_dir, config.csv_log_file)}")
    print(f"📈 TensorBoard logs: {config.logging_dir}")
    print(
        f"\nView TensorBoard: tensorboard --logdir={config.output_dir}/runs --port=6006")

    # Display CSV summary if pandas available
    try:
        import pandas as pd
        df = pd.read_csv(os.path.join(config.output_dir, config.csv_log_file))

        print("\n" + "=" * 80)
        print("📊 TRAINING SUMMARY FROM CSV")
        print("=" * 80)

        # Filter for evaluation rows
        eval_df = df[df['eval_wer'].notna()]

        if len(eval_df) > 0:
            print(f"\nTotal evaluations: {len(eval_df)}")
            print(f"Best WER: {eval_df['eval_wer'].min():.2f}%")
            print(
                f"Best step: {eval_df.loc[eval_df['eval_wer'].idxmin(), 'step']:.0f}")

            if 'eval_cer' in eval_df.columns:
                print(f"Best CER: {eval_df['eval_cer'].min():.2f}%")

            print(f"\nFinal WER: {eval_df.iloc[-1]['eval_wer']:.2f}%")

            # Show improvement trend
            if len(eval_df) >= 3:
                first_wer = eval_df.iloc[0]['eval_wer']
                last_wer = eval_df.iloc[-1]['eval_wer']
                improvement = first_wer - last_wer
                print(f"Total improvement: {improvement:.2f}%")

                # Check for overfitting
                best_wer = eval_df['eval_wer'].min()
                if last_wer > best_wer + 1.0:
                    print(f"\n⚠️  Warning: Possible overfitting detected")
                    print(
                        f"   Best WER was {best_wer:.2f}%, now {last_wer:.2f}%")

        print("\n" + "=" * 80)

    except Exception as e:
        print(f"\nNote: Could not generate CSV summary: {e}")

    print("\n🎉 Fine-tuning pipeline completed successfully!")


if __name__ == "__main__":
    main()
