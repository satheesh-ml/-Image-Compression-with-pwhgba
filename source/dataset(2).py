import os
import cv2
import numpy as np
import random
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import layers, models
from skimage.metrics import structural_similarity as ssim
from scipy.stats import pearsonr
from scipy.spatial.distance import cosine

# ============================================================
# PATH
# ============================================================
root_folder = "val2017"

# ============================================================
# SAFE PREPROCESSING (FIXED ERROR HERE)
# ============================================================
def preprocess_image(img, crop_size=256):
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    h, w, _ = img.shape

    # 🔥 FIX 1: ALWAYS RESIZE SMALL IMAGES FIRST
    if h < crop_size or w < crop_size:
        img = cv2.resize(img, (crop_size, crop_size))
        h, w, _ = img.shape

    # 🔥 FIX 2: SAFE RANDOM CROP RANGE
    max_top = max(0, h - crop_size)
    max_left = max(0, w - crop_size)

    top = random.randint(0, max_top)
    left = random.randint(0, max_left)

    img = img[top:top + crop_size, left:left + crop_size]

    # flip safely
    if random.random() > 0.5:
        img = cv2.flip(img, 1)

    return img.astype(np.float32) / 255.0

# ============================================================
# SE BLOCK
# ============================================================
def se_block(x, reduction=16):
    f = x.shape[-1]
    se = layers.GlobalAveragePooling2D()(x)
    se = layers.Dense(f // reduction, activation='relu')(se)
    se = layers.Dense(f, activation='sigmoid')(se)
    se = layers.Reshape((1, 1, f))(se)
    return layers.Multiply()([x, se])

# ============================================================
# CARN MODEL
# ============================================================
def build_carn():
    inp = layers.Input((256, 256, 3))

    x1 = layers.Conv2D(32, 3, padding='same', activation='relu')(inp)
    x2 = layers.Conv2D(32, 5, padding='same', activation='relu')(inp)
    x3 = layers.Conv2D(32, 7, padding='same', activation='relu')(inp)

    x = layers.Concatenate()([x1, x2, x3])
    x = layers.Conv2D(64, 3, activation='relu', padding='same')(x)
    x = layers.Conv2D(128, 3, activation='relu', padding='same')(x)
    x = se_block(x)

    out = layers.Conv2D(1, 1, activation='sigmoid')(x)
    return models.Model(inp, out)

carn = build_carn()

# ============================================================
# AUTOENCODER
# ============================================================
def build_autoencoder():
    inp = layers.Input((256, 256, 3))

    x = layers.Conv2D(64, 3, padding='same', activation='relu')(inp)
    x = layers.MaxPool2D()(x)

    x = layers.Conv2D(128, 3, padding='same', activation='relu')(x)

    x = layers.UpSampling2D()(x)
    x = layers.Conv2D(64, 3, padding='same', activation='relu')(x)

    out = layers.Conv2D(3, 1, activation='sigmoid')(x)

    return models.Model(inp, out)

autoencoder = build_autoencoder()
autoencoder.compile(optimizer='adam', loss='mse')

# ============================================================
# NORMALIZATION
# ============================================================
def normalize(x):
    return (x - np.min(x)) / (np.max(x) - np.min(x) + 1e-6)

# ============================================================
# PHGBA CONTEXT
# ============================================================
w = np.array([1.0, -0.7, 0.6])
b = -0.15

def compute_context(gray):
    gray = np.clip(gray, 0, 255).astype(np.uint8)
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    return normalize(np.abs(lap))

# ============================================================
# METRICS
# ============================================================
def mse(a, b): return np.mean((a - b) ** 2)
def rmse(a, b): return np.sqrt(mse(a, b))
def mae(a, b): return np.mean(np.abs(a - b))

def psnr(a, b):
    return 20 * np.log10(1.0 / np.sqrt(mse(a, b) + 1e-6))

def safe_ssim(a, b):
    a = (a * 255).astype(np.uint8)
    b = (b * 255).astype(np.uint8)
    return np.mean([ssim(a[:, :, i], b[:, :, i], data_range=255) for i in range(3)])

def safe_cos(a, b):
    return 1 - cosine(a.flatten(), b.flatten())

def safe_pcc(a, b):
    if np.std(a) < 1e-6 or np.std(b) < 1e-6:
        return 0
    return pearsonr(a.flatten(), b.flatten())[0]

# ============================================================
# LOAD DATA (SAFE)
# ============================================================
data = []

for s in os.listdir(root_folder):
    p = os.path.join(root_folder, s)
    if os.path.isdir(p):
        for f in os.listdir(p):
            img = cv2.imread(os.path.join(p, f))
            if img is None:
                continue

            data.append(preprocess_image(img))

            if len(data) == 30:
                break
        if len(data) == 30:
            break

data = np.array(data, dtype=np.float32)

# ============================================================
# TRAIN
# ============================================================
autoencoder.fit(data, data, epochs=10, batch_size=4, verbose=1)

# ============================================================
# PIPELINE (3 IMAGES)
# ============================================================
count = 0

for s in os.listdir(root_folder):
    p = os.path.join(root_folder, s)
    if os.path.isdir(p):

        for f in os.listdir(p):

            img = cv2.imread(os.path.join(p, f))
            if img is None:
                continue

            x = preprocess_image(img)
            inp = np.expand_dims(x, 0)

            # CARN
            sal = carn.predict(inp, verbose=0)[0, :, :, 0]
            sal = normalize(sal)

            gray = cv2.cvtColor((x * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
            ctx = compute_context(gray)

            H, W = sal.shape
            alpha = np.zeros((H, W))

            for i in range(H):
                for j in range(W):
                    fvec = np.array([sal[i, j], gray[i, j] / 255, ctx[i, j]])
                    fvec = fvec / (np.linalg.norm(fvec) + 1e-6)
                    z = np.dot(w, fvec) + b
                    alpha[i, j] = 1 / (1 + np.exp(-z))

            # Reconstruction
            recon = autoencoder.predict(inp, verbose=0)[0]

            # Metrics
            print("\n====================")
            print("METRICS")
            print("====================")
            print("MSE :", mse(x, recon))
            print("RMSE:", rmse(x, recon))
            print("MAE :", mae(x, recon))
            print("PSNR:", psnr(x, recon))
            print("SSIM:", safe_ssim(x, recon))
            print("COS :", safe_cos(x, recon))
            print("PCC :", safe_pcc(x, recon))

            # PLOT
            plt.figure(figsize=(12, 4))

            plt.subplot(1, 3, 1)
            plt.imshow(x)
            plt.title("Input",fontweight='bold',fontsize=18,fontfamily='Times New Roman')

            plt.subplot(1, 3, 2)
            plt.imshow(recon)
            plt.title("Reconstruction",fontweight='bold',fontsize=18,fontfamily='Times New Roman')

            plt.subplot(1, 3, 3)
            plt.imshow(alpha, cmap='viridis')
            plt.title("PHGBA",fontweight='bold',fontsize=18,fontfamily='Times New Roman')

            plt.tight_layout()
            plt.show()

            count += 1
            if count == 3:
                break

        if count == 3:
            break