"""
Apply U-Net worm segmentation to all videos referenced in a SLEAP .slp file.
Outputs output_masks.mp4 in each video's directory: original video with background
blacked out (only the worm region is visible).
"""

import sys
import json
import os
# Disable XLA and cuDNN autotuning (skips per-layer algorithm benchmarking)
os.environ['TF_CUDNN_USE_AUTOTUNE'] = '0'
os.environ['XLA_FLAGS'] = '--xla_gpu_autotune_level=0'

import h5py
import cv2
import numpy as np
from pathlib import Path
from tqdm import tqdm

import tensorflow as tf

gpus = tf.config.experimental.list_physical_devices('GPU')
if gpus:
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)
tf.config.optimizer.set_jit(False)

import tensorflow.keras as keras
from tensorflow.keras.losses import binary_crossentropy


# ── Loss / metric definitions (needed to load the saved model) ────────────────

def dice_loss(y_true, y_pred, smooth=1e-6):
    y_true_f = tf.reshape(tf.cast(y_true, tf.float32), [-1])
    y_pred_f = tf.reshape(tf.cast(y_pred, tf.float32), [-1])
    intersection = tf.reduce_sum(y_true_f * y_pred_f)
    return 1.0 - (2.0 * intersection + smooth) / (
        tf.reduce_sum(y_true_f) + tf.reduce_sum(y_pred_f) + smooth
    )

def combined_loss(y_true, y_pred):
    return binary_crossentropy(y_true, y_pred) + dice_loss(y_true, y_pred)

def iou_metric(y_true, y_pred):
    y_pred_bin = tf.cast(y_pred > 0.5, tf.float32)
    y_true_f   = tf.cast(y_true, tf.float32)
    intersection = tf.reduce_sum(y_true_f * y_pred_bin)
    union = tf.reduce_sum(y_true_f) + tf.reduce_sum(y_pred_bin) - intersection
    return (intersection + 1e-7) / (union + 1e-7)


# ── Preprocessing (matches training pipeline) ─────────────────────────────────

_CLAHE = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

def preprocess_image(img_float):
    """CLAHE + per-image normalisation. img_float in [0, 1], shape (H, W, 3)."""
    img_uint8 = (img_float * 255).astype(np.uint8)
    img_clahe = np.empty_like(img_uint8)
    for i in range(3):
        img_clahe[:, :, i] = _CLAHE.apply(img_uint8[:, :, i])
    img_float2 = img_clahe.astype(np.float32) / 255.0
    mean = img_float2.mean()
    std  = img_float2.std() + 1e-7
    img_norm = (img_float2 - mean) / std
    img_norm = (img_norm - img_norm.min()) / (img_norm.max() - img_norm.min() + 1e-7)
    return img_norm


MODEL_INPUT_SIZE = (512, 512)   # (height, width)
THRESHOLD        = 0.5
BATCH_SIZE       = 16           # frames per inference call; increase if VRAM allows
MODEL_PATH       = Path(__file__).parent / "best_model.keras"
VIDEO_EXTENSIONS = {'.mp4', '.avi', '.mov', '.mkv'}


def get_video_paths(folder: str):
    folder = Path(folder)
    if not folder.is_dir():
        raise NotADirectoryError(f"Not a directory: {folder}")
    paths = sorted(
        p for p in folder.rglob('*')
        if p.suffix.lower() in VIDEO_EXTENSIONS and p.name != 'output_masks.mp4'
    )
    return [str(p) for p in paths]


def process_video(video_path: str, infer_fn, batch_size: int = BATCH_SIZE):
    video_path = Path(video_path)
    out_path   = video_path.parent / "output_masks.mp4"

    if out_path.exists():
        out_path.unlink()

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps          = cap.get(cv2.CAP_PROP_FPS) or 30.0
    orig_w       = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    orig_h       = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(str(out_path), fourcc, fps, (orig_w, orig_h))

    print(f"\n[{video_path.parent.name}] {total_frames} frames  {orig_w}×{orig_h}  → {out_path.name}")

    def read_and_preprocess(frame):
        """Convert a raw cv2 frame to a preprocessed (512,512,3) float32 array."""
        if frame.ndim == 2 or frame.shape[2] == 1:
            f = frame if frame.ndim == 3 else frame[:, :, 0]
            frame_rgb = cv2.cvtColor(f, cv2.COLOR_GRAY2RGB)
        else:
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(frame_rgb, (MODEL_INPUT_SIZE[1], MODEL_INPUT_SIZE[0]))
        return preprocess_image(resized.astype(np.float32) / 255.0)

    def to_bgr(frame):
        """Ensure frame is 3-channel BGR for the VideoWriter."""
        if frame.ndim == 2:
            return cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        if frame.shape[2] == 1:
            return cv2.cvtColor(frame[:, :, 0], cv2.COLOR_GRAY2BGR)
        return frame

    try:
        pbar    = tqdm(total=total_frames, unit='frame')
        raw_buf = []   # original BGR frames for the current batch
        pre_buf = []   # preprocessed model inputs for the current batch

        def flush_batch():
            """Run inference on the accumulated batch and write output frames."""
            if not pre_buf:
                return
            batch_arr = np.stack(pre_buf, axis=0)               # (B, 512, 512, 3)
            preds     = infer_fn(batch_arr).numpy()             # (B, 512, 512, 1)
            for raw_frame, pred in zip(raw_buf, preds):
                mask_small = (pred[:, :, 0] > THRESHOLD).astype(np.uint8)
                mask_full  = cv2.resize(
                    mask_small, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST
                )
                out_frame = to_bgr(raw_frame)
                out_frame[mask_full == 0] = 0
                writer.write(out_frame)
            pbar.update(len(pre_buf))
            raw_buf.clear()
            pre_buf.clear()

        while True:
            ret, frame = cap.read()
            if not ret:
                break
            raw_buf.append(frame)
            pre_buf.append(read_and_preprocess(frame))
            if len(pre_buf) == batch_size:
                flush_batch()

        flush_batch()   # remainder
        pbar.close()
    finally:
        cap.release()
        writer.release()

    print(f"  Saved → {out_path}")


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Apply worm mask NN to all videos in a folder.")
    parser.add_argument('folder', help="Folder to search for video files (recursive)")
    args = parser.parse_args()

    tf.keras.mixed_precision.set_global_policy('mixed_float16')

    print(f"Loading model from {MODEL_PATH} ...")
    model = keras.models.load_model(
        str(MODEL_PATH),
        custom_objects={
            'combined_loss': combined_loss,
            'iou_metric':    iou_metric,
            'dice_loss':     dice_loss,
        }
    )
    print("Model loaded.")

    # Compile inference function once — avoids model.predict() Python overhead
    # on every batch call.
    @tf.function(reduce_retracing=True)
    def infer_fn(batch):
        return model(batch, training=False)

    # Warm-up: trigger GPU kernel compilation once before any video starts
    print("Warming up model (compiling GPU kernels) ...")
    dummy = np.zeros((BATCH_SIZE, MODEL_INPUT_SIZE[0], MODEL_INPUT_SIZE[1], 3), dtype=np.float32)
    infer_fn(dummy)
    print("Warm-up done.")

    video_paths = get_video_paths(args.folder)
    print(f"\nFound {len(video_paths)} videos in {args.folder}:")
    for p in video_paths:
        print(f"  {p}")

    errors = []
    for vp in video_paths:
        try:
            process_video(vp, infer_fn, batch_size=BATCH_SIZE)
        except FileExistsError as e:
            print(f"\nERROR: {e}")
            errors.append((vp, str(e)))
        except Exception as e:
            print(f"\nERROR processing {vp}: {e}")
            errors.append((vp, str(e)))

    print("\n─── Summary ───")
    print(f"  {len(video_paths) - len(errors)}/{len(video_paths)} videos processed successfully.")
    if errors:
        print("  Errors:")
        for path, msg in errors:
            print(f"    {path}: {msg}")
        sys.exit(1)


if __name__ == "__main__":
    main()
