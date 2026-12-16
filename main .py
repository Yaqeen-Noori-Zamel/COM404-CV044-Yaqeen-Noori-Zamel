import os
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_curve, auc

DATA_DIR = r"C:\Users\dell\Desktop\ps3"
N_PER_CLASS = 4000
IMG_SIZE = (64, 64)


def load_data(path, limit=4000):
    pos, neg = os.path.join(path, "Positive"), os.path.join(path, "Negative")
    if not (os.path.isdir(pos) and os.path.isdir(neg)):
        rng = np.random.default_rng(42)
        imgs = [rng.integers(80, 180, (64, 64, 3), dtype=np.uint8) for _ in range(300)]
        y = np.array([1 if i % 2 == 0 else 0 for i in range(300)])
        for i in range(0, 300, 2):
            cv2.line(imgs[i], (8, 10), (55, 50), (20, 20, 20), 2)
        return imgs, y

    imgs, y = [], []
    for folder, label in [(neg, 0), (pos, 1)]:
        files = sorted(f for f in os.listdir(folder) if f.lower().endswith((".jpg", ".jpeg", ".png")))[:limit]
        for f in files:
            im = cv2.imread(os.path.join(folder, f))
            if im is not None:
                imgs.append(im)
                y.append(label)
    return imgs, np.array(y)


def degrade(img, mode):
    if mode == "blur":
        return cv2.GaussianBlur(img, (5, 5), 1.5)
    if mode == "noise":
        n = np.random.default_rng(42).normal(0, 20, img.shape)
        return np.clip(img.astype(np.float32) + n, 0, 255).astype(np.uint8)
    return img.copy()


def get_features(img):
    gray = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), IMG_SIZE)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag, ang = cv2.cartToPolar(gx, gy, angleInDegrees=True)
    ang = np.mod(ang, 180.0)

    hog = []
    for y in range(0, IMG_SIZE[1] - 7, 8):
        for x in range(0, IMG_SIZE[0] - 7, 8):
            h, _ = np.histogram(ang[y:y+8, x:x+8], bins=9, range=(0, 180), weights=mag[y:y+8, x:x+8])
            hog.append(h / (np.linalg.norm(h) + 1e-6))

    edge_density = np.mean(cv2.Canny(gray, 50, 150) > 0)
    return np.hstack([np.concatenate(hog), edge_density]).astype(np.float32)


def feat_matrix(imgs, mode="clean"):
    return np.vstack([get_features(degrade(im, mode)) for im in imgs])


imgs, y = load_data(DATA_DIR, N_PER_CLASS)
tr_imgs, te_imgs, y_tr, y_te = train_test_split(imgs, y, test_size=0.2, random_state=42, stratify=y)
X_tr = feat_matrix(tr_imgs, "clean")

models = {
    "Linear SVM": make_pipeline(StandardScaler(), LinearSVC(random_state=42, max_iter=3000)),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
}

rows = []
plt.figure(figsize=(6, 4))
for name, clf in models.items():
    clf.fit(X_tr, y_tr)
    X_clean = feat_matrix(te_imgs, "clean")
    pred_clean = clf.predict(X_clean)
    print(f"\n{name} (Clean) -> Acc: {accuracy_score(y_te, pred_clean):.4f} | "
          f"Prec: {precision_score(y_te, pred_clean, zero_division=0):.4f} | "
          f"Rec: {recall_score(y_te, pred_clean, zero_division=0):.4f}")

    scores = clf.predict_proba(X_clean)[:, 1] if hasattr(clf, "predict_proba") else clf.decision_function(X_clean)
    fpr, tpr, _ = roc_curve(y_te, scores)
    plt.plot(fpr, tpr, label=f"{name} (AUC={auc(fpr, tpr):.3f})")

    for m in ["clean", "blur", "noise"]:
        p = clf.predict(feat_matrix(te_imgs, m))
        rows.append({
            "Model": name, "Condition": m,
            "Accuracy": round(accuracy_score(y_te, p), 4),
            "Precision": round(precision_score(y_te, p, zero_division=0), 4),
            "Recall": round(recall_score(y_te, p, zero_division=0), 4),
        })

plt.plot([0, 1], [0, 1], "--", color="gray")
plt.xlabel("FPR"); plt.ylabel("TPR"); plt.title("ROC Curve"); plt.legend()
plt.savefig("roc_curve.png", dpi=150); plt.show()

df = pd.DataFrame(rows)
print("\n=== Robustness Table ===")
print(df.to_string(index=False))
df.to_csv("robustness_results.csv", index=False)
