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
root_folder = "DIV2K_train_HR"

# ============================================================
# PREPROCESSING
# ============================================================
def preprocess_image(img, crop_size=256):
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    h, w, _ = img.shape
    if h < crop_size or w < crop_size:
        img = cv2.resize(img, (crop_size, crop_size))

    top = random.randint(0, max(0, h - crop_size))
    left = random.randint(0, max(0, w - crop_size))
    img = img[top:top+crop_size, left:left+crop_size]

    if random.random() > 0.5:
        img = cv2.flip(img, 1)

    img = cv2.resize(img, (256, 256))
    return img.astype(np.float32) / 255.0

# ============================================================
# AUTOENCODER
# ============================================================
def build_autoencoder():
    inp = layers.Input((256,256,3))

    x = layers.Conv2D(64,3,padding='same',activation='relu')(inp)
    x = layers.MaxPool2D()(x)

    x = layers.Conv2D(128,3,padding='same',activation='relu')(x)

    x = layers.UpSampling2D()(x)
    x = layers.Conv2D(64,3,padding='same',activation='relu')(x)

    out = layers.Conv2D(3,1,activation='sigmoid')(x)

    return models.Model(inp,out)

autoencoder = build_autoencoder()
autoencoder.compile(optimizer='adam', loss='mse')

# ============================================================
# METRICS
# ============================================================
def mse(a,b): return np.mean((a-b)**2)
def rmse(a,b): return np.sqrt(mse(a,b))
def mae(a,b): return np.mean(np.abs(a-b))

def psnr(a,b):
    return 20*np.log10(1.0/np.sqrt(mse(a,b)+1e-6))

def safe_ssim(a,b):
    a = (a*255).astype(np.uint8)
    b = (b*255).astype(np.uint8)
    return np.mean([ssim(a[:,:,i], b[:,:,i], data_range=255) for i in range(3)])

def safe_cos(a,b):
    return 1 - cosine(a.flatten(), b.flatten())

def safe_pcc(a,b):
    if np.std(a) < 1e-6 or np.std(b) < 1e-6:
        return 0
    return pearsonr(a.flatten(), b.flatten())[0]

def entropy(x):
    x = (x*255).astype(np.uint8)
    hist = np.histogram(x, bins=256, range=(0,255))[0]
    hist = hist / (hist.sum() + 1e-6)
    return -np.sum(hist*np.log2(hist+1e-6))

# ============================================================
# FIXED METRIC LIST INITIALIZATION (IMPORTANT FIX)
# ============================================================

mse_list = []
rmse_list = []
mae_list = []
psnr_list = []
ssim_list = []
cos_list = []
pcc_list = []
entropy_list = []

alpha_mean_list = []
alpha_std_list = []

# ============================================================
# LOAD DATA
# ============================================================
data = []

for s in os.listdir(root_folder):
    p = os.path.join(root_folder, s)

    if os.path.isdir(p):
        for f in os.listdir(p):

            img = cv2.imread(os.path.join(p,f))
            if img is None:
                continue

            x = preprocess_image(img)

            if x.shape != (256,256,3):
                continue

            data.append(x)

            if len(data) == 30:
                break
    if len(data) == 30:
        break

data = np.stack(data, axis=0)
print("Dataset shape:", data.shape)

# ============================================================
# TRAIN
# ============================================================
autoencoder.fit(data, data, epochs=10, batch_size=4, verbose=1)

# ============================================================
# PIPELINE
# ============================================================
count = 0

for s in os.listdir(root_folder):
    p = os.path.join(root_folder, s)

    if os.path.isdir(p):
        for f in os.listdir(p):

            img = cv2.imread(os.path.join(p,f))
            if img is None:
                continue

            x = preprocess_image(img)
            inp = np.expand_dims(x,0)

            recon = autoencoder.predict(inp, verbose=0)[0]

            mse_list.append(mse(x,recon))
            rmse_list.append(rmse(x,recon))
            mae_list.append(mae(x,recon))
            psnr_list.append(psnr(x,recon))
            ssim_list.append(safe_ssim(x,recon))
            cos_list.append(safe_cos(x,recon))
            pcc_list.append(safe_pcc(x,recon))
            entropy_list.append(entropy(recon))

            alpha = np.abs(x - recon)
            alpha_mean_list.append(np.mean(alpha))
            alpha_std_list.append(np.std(alpha))

            count += 1
            if count == 3:
                break
        if count == 3:
            break

# ============================================================
# PLOTS (SEPARATE WINDOWS)
# ============================================================
metrics = {
    "MSE": mse_list,
    "RMSE": rmse_list,
    "MAE": mae_list,
    "PSNR": psnr_list,
    "SSIM": ssim_list,
    "Cosine Similarity": cos_list,
    "PCC": pcc_list,
    "Entropy": entropy_list,
    "Alpha Mean": alpha_mean_list,
    "Alpha Std": alpha_std_list
}

for name, values in metrics.items():
    plt.figure(figsize=(8,6))
    plt.bar(range(len(values)), values,color='#E05454')
    plt.title(name,fontweight='bold',fontsize=18,fontfamily='Times New Roman')
    plt.xlabel('sample index',fontweight='bold',fontsize=18,fontfamily='Times New Roman')
    plt.ylabel('score',fontweight='bold',fontsize=18,fontfamily='Times New Roman')
    plt.xticks(fontweight='bold',fontsize=12,fontfamily='Times New Roman')
    plt.yticks(fontweight='bold',fontsize=12,fontfamily='Times New Roman')
    plt.show()

# ============================================================
# FINAL SUMMARY
# ============================================================
plt.figure()
plt.bar(metrics.keys(), [np.mean(v) for v in metrics.values()])
plt.title("Overall Metrics")
plt.xticks(rotation=30)
plt.show()

print("\n=== FINAL METRICS ===")
for k,v in metrics.items():
    print(k, np.mean(v))