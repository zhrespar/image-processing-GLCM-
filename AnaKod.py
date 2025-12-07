# -*- coding: utf-8 -*-

"""
BLG447 GÖRÜNTÜ İŞLEME VİZE PROJESİ
GLCM ÖZELLİK ÇIKARMA – BONUSLU
Hazırlayan: Zahra
"""

import os
import cv2
import numpy as np
import pandas as pd
from skimage.feature import greycomatrix, greycoprops
import arff


# ------------------------------------------------------
# 1) DOSYA YOLLARI (RELATIVE PATH – HATA RİSKİ YOK)
# ------------------------------------------------------

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))   # pr/
DATA_DIR = os.path.join(BASE_DIR, "data")
RESULT_DIR = os.path.join(BASE_DIR, "results")

# klasör yoksa oluştur
os.makedirs(RESULT_DIR, exist_ok=True)


# ------------------------------------------------------
# 2) GLCM PARAMETRELERİ
# ------------------------------------------------------

distances = [1]

angles = [
    (0, "0deg"),
    (np.pi/4, "45deg"),
    (np.pi/2, "90deg"),
    (3*np.pi/4, "135deg")
]

properties = [
    'contrast',
    'dissimilarity',
    'homogeneity',
    'energy',
    'correlation',
    'ASM'
]


# ------------------------------------------------------
# 3) TEK AÇI İÇİN GLCM ÖZELLİĞİ ÇIKARAN FONKSİYON
# ------------------------------------------------------

def extract_glcm_features_by_angle(gray_img, angle_value):
    glcm = greycomatrix(
        gray_img,
        distances=[1],
        angles=[angle_value],
        levels=256,
        symmetric=True,
        normed=True
    )

    feats = {}

    for prop in properties:
        val = greycoprops(glcm, prop)[0][0]
        feats[prop] = float(val)

    return feats


# ------------------------------------------------------
# 4) DATASET ÜZERİNDE AÇIYA GÖRE ÖZELLİK ÇIKARMA
# ------------------------------------------------------

def process_dataset_by_angle(angle_value, angle_name):

    print(f"\n[{angle_name}] Açısından özellik çıkarılıyor...\n")

    rows = []

    classes = sorted(os.listdir(DATA_DIR))
    print("Sınıflar:", classes)

    for cls in classes:
        class_path = os.path.join(DATA_DIR, cls)

        if not os.path.isdir(class_path):
            continue

        images = [
            f for f in os.listdir(class_path)
            if f.lower().endswith((".jpg", ".jpeg", ".png"))
        ]

        print(f"→ {cls} sınıfında {len(images)} resim bulundu.")

        for img_name in images:
            img_path = os.path.join(class_path, img_name)
            img = cv2.imread(img_path)

            if img is None:
                print("Okunamadı:", img_path)
                continue

            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

            feats = extract_glcm_features_by_angle(gray, angle_value)
            feats["label"] = cls
            feats["filename"] = img_name

            rows.append(feats)

    df = pd.DataFrame(rows)
    print(f"{angle_name} → Toplam örnek: {len(df)}")
    return df


# ------------------------------------------------------
# 5) CSV ve ARFF KAYDETME
# ------------------------------------------------------

def save_outputs(df, angle_name):

    # ----- CSV -----
    csv_path = os.path.join(RESULT_DIR, f"features_{angle_name}.csv")
    df.to_csv(csv_path, index=False)
    print("CSV kaydedildi:", csv_path)

    # ----- ARFF -----
    arff_path = os.path.join(RESULT_DIR, f"features_{angle_name}.arff")

    attributes = []
    for col in df.columns:
        if col == "label":
            attributes.append(("label", df["label"].unique().tolist()))
        elif col != "filename":
            attributes.append((col, "REAL"))

    arff_data = {
        "description": f"GLCM Features Angle: {angle_name}",
        "relation": f"glcm_{angle_name}",
        "attributes": attributes,
        "data": df.drop(columns=["filename"]).values.tolist()
    }

    with open(arff_path, "w") as f:
        arff.dump(arff_data, f)

    print("ARFF kaydedildi:", arff_path)


# ------------------------------------------------------
# 6) ANA ÇALIŞTIRMA BLOĞU
# ------------------------------------------------------

if __name__ == "__main__":
    print("\nGLCM Çok Açılı Özellik Çıkarma Başlıyor...\n")

    for angle_value, angle_name in angles:

        df_angle = process_dataset_by_angle(angle_value, angle_name)

        if df_angle.empty:
            print(f"UYARI: {angle_name} için hiç veri bulunamadı!")
            continue

        save_outputs(df_angle, angle_name)

    print("\nTAMAMLANDI! ✔ Zahra artık 4 açılı tüm GLCM dosyaların hazır!\n")
