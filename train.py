import os
os.environ['TF_XLA_FLAGS'] = '--tf_xla_enable_xla_devices=false'
os.environ['XLA_FLAGS'] = '--xla_gpu_force_compilation_parallelism=1'

import argparse
import numpy as np
import cv2
from pathlib import Path
from sklearn.model_selection import train_test_split
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.losses import binary_crossentropy

# ── Args ──────────────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser()
parser.add_argument('--data', required=True, help='Path to supervisely_download dir')
parser.add_argument('--out',  default='.',   help='Output directory for model + results')
parser.add_argument('--size', default=512, type=int, help='Input image size (square)')
parser.add_argument('--epochs', default=50, type=int)
parser.add_argument('--backbone', default='scratch',
                    choices=['scratch', 'efficientnetb0'],
                    help='Encoder: scratch (full U-Net) or efficientnetb0 (pretrained)')
args = parser.parse_args()

# ── GPU setup ─────────────────────────────────────────────────────────────────
gpus = tf.config.experimental.list_physical_devices('GPU')
if gpus:
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)
tf.config.optimizer.set_jit(False)
tf.keras.mixed_precision.set_global_policy('mixed_float16')

# ── Config ────────────────────────────────────────────────────────────────────
BASE        = Path(args.data)
TARGET_SIZE = (args.size, args.size)   # (height, width)
BATCH_SIZE  = 1
EPOCHS      = args.epochs
OUT         = Path(args.out)
OUT.mkdir(parents=True, exist_ok=True)
RESULTS_OUT = OUT / "results.npz"
MODEL_OUT   = OUT / "best_model.keras"

# ── Data loading ──────────────────────────────────────────────────────────────
img_dir  = BASE / "images"
mask_dir = BASE / "masks_png"

if not img_dir.exists():
    raise FileNotFoundError(f"Image directory not found: {img_dir}")
if not mask_dir.exists():
    raise FileNotFoundError(f"Mask directory not found: {mask_dir}")

images = list(img_dir.glob("*.bmp"))
masks  = {m.stem: m for m in mask_dir.glob("*.png")}
pairs  = [(img, masks[f"{img.name}__000__worm"])
          for img in images if f"{img.name}__000__worm" in masks]

print(f"Images found : {len(images)}")
print(f"Masks found  : {len(masks)}")
print(f"Paired       : {len(pairs)}")
if len(pairs) == 0:
    # Print a sample of what mask keys look like to help diagnose naming mismatch
    sample_imgs  = [p.name for p in images[:3]]
    sample_masks = list(masks.keys())[:3]
    print(f"Sample image names : {sample_imgs}")
    print(f"Sample mask stems  : {sample_masks}")
    raise ValueError("No pairs found — check that --data points to the right directory and that mask naming matches.")

train_pairs, val_pairs = train_test_split(pairs, test_size=0.2, random_state=42)
print(f"Train: {len(train_pairs)}, Val: {len(val_pairs)}")

# ── Preprocessing ─────────────────────────────────────────────────────────────
def preprocess_image(img):
    """CLAHE + per-image min-max normalization. Expects float32 in [0, 1]."""
    img_uint8 = (img * 255).astype(np.uint8)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    img_clahe = np.zeros_like(img_uint8)
    for i in range(3):
        img_clahe[:, :, i] = clahe.apply(img_uint8[:, :, i])
    img_float = img_clahe.astype(np.float32) / 255.0
    img_mean  = img_float.mean()
    img_std   = img_float.std() + 1e-7
    img_norm  = (img_float - img_mean) / img_std
    img_norm  = (img_norm - img_norm.min()) / (img_norm.max() - img_norm.min() + 1e-7)
    return img_norm

# ── Data generator ────────────────────────────────────────────────────────────
class DataGenerator(keras.utils.Sequence):
    def __init__(self, pairs, target_size, batch_size=1, shuffle=True,
                 preprocess=True, augment=False, **kwargs):
        super().__init__(**kwargs)
        self.pairs       = pairs
        self.target_size = target_size  # (height, width)
        self.batch_size  = batch_size
        self.shuffle     = shuffle
        self.preprocess  = preprocess
        self.augment     = augment
        self.indices     = np.arange(len(pairs))
        if shuffle:
            np.random.shuffle(self.indices)

    def __len__(self):
        return len(self.pairs) // self.batch_size

    def _augment(self, img, mask):
        if np.random.rand() > 0.5:
            img  = img[:, ::-1, :]
            mask = mask[:, ::-1]
        if np.random.rand() > 0.5:
            img  = img[::-1, :, :]
            mask = mask[::-1, :]
        k    = np.random.randint(0, 4)
        img  = np.rot90(img, k)
        mask = np.rot90(mask, k)
        factor = np.random.uniform(0.8, 1.2)
        img  = np.clip(img * factor, 0.0, 1.0).astype(np.float32)
        return img, mask

    def __getitem__(self, idx):
        batch_indices = self.indices[idx * self.batch_size:(idx + 1) * self.batch_size]
        batch_X, batch_y = [], []

        for i in batch_indices:
            img_path, mask_path = self.pairs[i]

            img = cv2.imread(str(img_path))
            if img is None:
                img = np.zeros((self.target_size[0], self.target_size[1], 3), dtype=np.float32)
            else:
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                img = cv2.resize(img, (self.target_size[1], self.target_size[0]))
                img = img.astype(np.float32) / 255.0
                if self.preprocess:
                    img = preprocess_image(img)

            mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
            if mask is None:
                mask = np.zeros((self.target_size[0], self.target_size[1]), dtype=np.float32)
            else:
                mask = cv2.resize(mask, (self.target_size[1], self.target_size[0]),
                                  interpolation=cv2.INTER_NEAREST)
                mask = (mask > 128).astype(np.float32)

            if self.augment:
                img, mask = self._augment(img, mask)

            batch_X.append(img)
            batch_y.append(mask)

        return np.array(batch_X), np.expand_dims(np.array(batch_y), axis=-1)

    def on_epoch_end(self):
        if self.shuffle:
            np.random.shuffle(self.indices)

# ── Loss and metrics ──────────────────────────────────────────────────────────
def dice_loss(y_true, y_pred, smooth=1e-6):
    y_true_f = tf.reshape(tf.cast(y_true, tf.float32), [-1])
    y_pred_f = tf.reshape(tf.cast(y_pred, tf.float32), [-1])
    intersection = tf.reduce_sum(y_true_f * y_pred_f)
    return 1.0 - (2.0 * intersection + smooth) / (
        tf.reduce_sum(y_true_f) + tf.reduce_sum(y_pred_f) + smooth)

def combined_loss(y_true, y_pred):
    return binary_crossentropy(y_true, y_pred) + dice_loss(y_true, y_pred)

def iou_metric(y_true, y_pred):
    y_pred_bin = tf.cast(y_pred > 0.5, tf.float32)
    y_true_f   = tf.cast(y_true, tf.float32)
    intersection = tf.reduce_sum(y_true_f * y_pred_bin)
    union        = tf.reduce_sum(y_true_f) + tf.reduce_sum(y_pred_bin) - intersection
    return (intersection + 1e-7) / (union + 1e-7)

# ── Model ─────────────────────────────────────────────────────────────────────
def conv_block(x, filters):
    x = layers.Conv2D(filters, 3, padding='same', use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.Conv2D(filters, 3, padding='same', use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    return x

def unet_model(input_shape):
    inputs = keras.Input(shape=input_shape)

    c1 = conv_block(inputs, 64);  p1 = layers.MaxPooling2D(2)(c1)
    c2 = conv_block(p1, 128);     p2 = layers.MaxPooling2D(2)(c2)
    c3 = conv_block(p2, 256);     p3 = layers.MaxPooling2D(2)(c3)
    c4 = conv_block(p3, 512);     p4 = layers.MaxPooling2D(2)(c4)

    c5 = conv_block(p4, 1024)
    c5 = layers.Dropout(0.3)(c5)

    u6 = layers.UpSampling2D(2)(c5)
    u6 = layers.Conv2D(512, 2, padding='same')(u6)
    u6 = layers.concatenate([u6, c4])
    c6 = conv_block(u6, 512)

    u7 = layers.UpSampling2D(2)(c6)
    u7 = layers.Conv2D(256, 2, padding='same')(u7)
    u7 = layers.concatenate([u7, c3])
    c7 = conv_block(u7, 256)

    u8 = layers.UpSampling2D(2)(c7)
    u8 = layers.Conv2D(128, 2, padding='same')(u8)
    u8 = layers.concatenate([u8, c2])
    c8 = conv_block(u8, 128)

    u9 = layers.UpSampling2D(2)(c8)
    u9 = layers.Conv2D(64, 2, padding='same')(u9)
    u9 = layers.concatenate([u9, c1])
    c9 = conv_block(u9, 64)

    outputs = layers.Conv2D(1, 1, activation='sigmoid', dtype='float32')(c9)
    return keras.Model(inputs=inputs, outputs=outputs)

def unet_pretrained_model(input_shape):
    """U-Net decoder on top of a frozen EfficientNetB0 encoder.

    EfficientNetB0 skip connection layers (for 512×512 input):
      block1a_project_bn → 256×256,  16 ch
      block2b_add        → 128×128,  24 ch
      block3b_add        →  64×64,   40 ch
      block5c_add        →  32×32,  112 ch
      top_activation     →  16×16, 1280 ch  (bottleneck)
    """
    inputs = keras.Input(shape=input_shape)

    # Our preprocessing yields [0,1]; EfficientNetB0 expects [0,255]
    x = layers.Rescaling(255.0)(inputs)

    backbone = tf.keras.applications.EfficientNetB0(
        include_top=False, weights='imagenet', input_tensor=x
    )
    backbone.trainable = False  # freeze; unfreeze later for fine-tuning

    s1 = backbone.get_layer('block1a_project_bn').output  # 256×256
    s2 = backbone.get_layer('block2b_add').output         # 128×128
    s3 = backbone.get_layer('block3b_add').output         # 64×64
    s4 = backbone.get_layer('block5c_add').output         # 32×32
    b  = backbone.get_layer('top_activation').output      # 16×16 (bottleneck)

    # Decoder — 5 upsampling steps to reach 512×512
    u = layers.UpSampling2D(2)(b)
    u = layers.Conv2D(512, 2, padding='same')(u)
    u = layers.concatenate([u, s4])
    u = conv_block(u, 512)

    u = layers.UpSampling2D(2)(u)
    u = layers.Conv2D(256, 2, padding='same')(u)
    u = layers.concatenate([u, s3])
    u = conv_block(u, 256)

    u = layers.UpSampling2D(2)(u)
    u = layers.Conv2D(128, 2, padding='same')(u)
    u = layers.concatenate([u, s2])
    u = conv_block(u, 128)

    u = layers.UpSampling2D(2)(u)
    u = layers.Conv2D(64, 2, padding='same')(u)
    u = layers.concatenate([u, s1])
    u = conv_block(u, 64)

    u = layers.UpSampling2D(2)(u)  # 256→512, no skip connection
    u = conv_block(u, 32)

    outputs = layers.Conv2D(1, 1, activation='sigmoid', dtype='float32')(u)
    return keras.Model(inputs=inputs, outputs=outputs)

# ── Training ──────────────────────────────────────────────────────────────────
train_gen = DataGenerator(train_pairs, TARGET_SIZE, batch_size=BATCH_SIZE,
                          shuffle=True, preprocess=True, augment=True)
val_gen   = DataGenerator(val_pairs,   TARGET_SIZE, batch_size=BATCH_SIZE,
                          shuffle=False, preprocess=True, augment=False)

if args.backbone == 'efficientnetb0':
    model = unet_pretrained_model((TARGET_SIZE[0], TARGET_SIZE[1], 3))
    print('Using EfficientNetB0 pretrained encoder (frozen)')
else:
    model = unet_model((TARGET_SIZE[0], TARGET_SIZE[1], 3))
    print('Training U-Net from scratch')

model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=1e-3, clipnorm=1.0),
    loss=combined_loss,
    metrics=['accuracy', iou_metric],
)

callbacks = [
    keras.callbacks.EarlyStopping(patience=7, restore_best_weights=True,
                                  monitor='val_iou_metric', mode='max'),
    keras.callbacks.ReduceLROnPlateau(factor=0.5, patience=3, min_lr=1e-7,
                                      monitor='val_iou_metric', mode='max'),
    keras.callbacks.ModelCheckpoint(str(MODEL_OUT), save_best_only=True,
                                    monitor='val_iou_metric', mode='max'),
]

history = model.fit(train_gen, validation_data=val_gen,
                    epochs=EPOCHS, callbacks=callbacks, verbose=1)

# ── Save results for analysis ─────────────────────────────────────────────────
print(f"\nSaving results to {RESULTS_OUT} ...")

# Collect validation predictions (up to 16 samples for visualization)
n_viz = min(16, len(val_pairs))
val_imgs, val_masks_gt, val_preds = [], [], []

for i in range(n_viz):
    img_path, mask_path = val_pairs[i]

    img = cv2.imread(str(img_path))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (TARGET_SIZE[1], TARGET_SIZE[0]))
    img = preprocess_image(img.astype(np.float32) / 255.0)

    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    mask = cv2.resize(mask, (TARGET_SIZE[1], TARGET_SIZE[0]),
                      interpolation=cv2.INTER_NEAREST)
    mask = (mask > 128).astype(np.float32)

    val_imgs.append(img)
    val_masks_gt.append(mask)

val_imgs     = np.array(val_imgs)
val_masks_gt = np.array(val_masks_gt)
val_preds    = model.predict(val_imgs, verbose=0)[..., 0]  # (n, H, W)

np.savez_compressed(
    str(RESULTS_OUT),
    # training curves
    loss         = history.history['loss'],
    val_loss     = history.history['val_loss'],
    accuracy     = history.history['accuracy'],
    val_accuracy = history.history['val_accuracy'],
    iou_metric   = history.history['iou_metric'],
    val_iou_metric = history.history['val_iou_metric'],
    # validation samples
    val_imgs     = val_imgs,
    val_masks_gt = val_masks_gt,
    val_preds    = val_preds,
)

print(f"Model saved to  : {MODEL_OUT}")
print(f"Results saved to: {RESULTS_OUT}")
print("Done.")
