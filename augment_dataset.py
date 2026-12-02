"""
Sefalometrik Veri Çoğaltma Scripti
====================================
Kaynak : VERI CALISMA/SINIF-X/ERKEK|KADIN/*.bmp  (sadece SEF)
Hedef  : VERI_AUGMENTED/SINIF-X/ERKEK|KADIN/*.bmp

Her görüntüye 8 farklı dönüşüm uygulanır → 68 → ~544 görüntü

Kullanım:
    pip install Pillow numpy
    python augment_dataset.py
"""

import os, re, shutil, random
from pathlib import Path
from PIL import Image, ImageEnhance, ImageFilter, ImageOps
import numpy as np

# ── Ayarlar ──────────────────────────────────────────────────────
SOURCE_DIR = Path(__file__).parent                       # script ile aynı klasör
DEST_DIR   = SOURCE_DIR.parent / "VERI_AUGMENTED"       # yan klasör olarak oluşturulur
AUG_PER_IMG = 8                                          # her görüntü için kaç kopya
SEED = 42
random.seed(SEED); np.random.seed(SEED)
# ─────────────────────────────────────────────────────────────────


def augment_image(img: Image.Image, idx: int) -> Image.Image:
    """
    idx'e göre farklı kombinasyonlar uygular.
    Sefalometrik görüntüler için güvenli dönüşümler seçildi
    (büyük geometrik bozulmalar klinik yapıyı tahrip eder).
    """
    img = img.copy()

    # 1) Yatay aynalama
    if idx % 2 == 0:
        img = ImageOps.mirror(img)

    # 2) Hafif döndürme (-12° … +12°)
    angle = random.uniform(-12, 12)
    img = img.rotate(angle, resample=Image.BILINEAR, fillcolor=0)

    # 3) Küçük öteleme (±5%)
    w, h = img.size
    tx = int(random.uniform(-0.05, 0.05) * w)
    ty = int(random.uniform(-0.05, 0.05) * h)
    img = img.transform(img.size, Image.AFFINE,
                        (1, 0, -tx, 0, 1, -ty),
                        resample=Image.BILINEAR, fillcolor=0)

    # 4) Parlaklık & Kontrast (klinik gürültüyü simüle eder)
    if idx % 3 == 0:
        img = ImageEnhance.Brightness(img).enhance(random.uniform(0.75, 1.25))
    if idx % 3 == 1:
        img = ImageEnhance.Contrast(img).enhance(random.uniform(0.75, 1.25))

    # 5) Hafif bulanıklık veya keskinleştirme
    if idx % 4 == 0:
        img = img.filter(ImageFilter.GaussianBlur(radius=random.uniform(0, 0.8)))
    elif idx % 4 == 1:
        img = img.filter(ImageFilter.SHARPEN)

    # 6) Küçük zoom (krop + yeniden boyutlandır)
    if idx % 5 == 0:
        crop_frac = random.uniform(0.88, 0.98)
        cw, ch = int(w * crop_frac), int(h * crop_frac)
        left  = random.randint(0, w - cw)
        top   = random.randint(0, h - ch)
        img   = img.crop((left, top, left+cw, top+ch)).resize((w, h), Image.BILINEAR)

    # 7) Hafif gama düzeltme
    if idx % 6 == 0:
        gamma = random.uniform(0.8, 1.2)
        lut   = [min(255, int(255 * ((i/255)**gamma))) for i in range(256)]
        if img.mode == 'L':
            img = img.point(lut)
        else:
            lut3 = lut * 3
            img  = img.point(lut3)

    return img


def process_folder(src: Path, dst: Path):
    dst.mkdir(parents=True, exist_ok=True)
    files = [f for f in sorted(src.iterdir())
             if f.suffix.lower() in ('.bmp', '.jpg', '.jpeg', '.png')
             and '-PAN.' not in f.name.upper()]

    count = 0
    for f in files:
        # Orijinali kopyala
        shutil.copy2(f, dst / f.name)
        count += 1

        img = Image.open(f).convert('L')  # grayscale (sefalometrik)

        # Augmented kopyalar
        for i in range(AUG_PER_IMG):
            aug = augment_image(img, i)
            stem = f.stem
            suffix = f.suffix
            out_name = f"{stem}_aug{i+1:02d}{suffix}"
            aug.save(dst / out_name)
            count += 1

    return len(files), count


def main():
    print("=" * 60)
    print("  Sefalometrik Veri Çoğaltma")
    print("=" * 60)
    print(f"  Kaynak : {SOURCE_DIR}")
    print(f"  Hedef  : {DEST_DIR}")
    print(f"  Her görüntü için {AUG_PER_IMG} augmented kopya")
    print()

    if DEST_DIR.exists():
        print(f"  ⚠️  {DEST_DIR.name} zaten var, siliniyor...")
        shutil.rmtree(DEST_DIR)

    total_orig = 0
    total_all  = 0
    skipped_cerrahi = []

    for sinif_dir in sorted(SOURCE_DIR.iterdir()):
        if not sinif_dir.is_dir():
            continue
        sn = sinif_dir.name.upper()

        # Cerrahi sınıfı dışla
        if any(x in sn for x in ('CERRAHI', 'CERRAHò', 'CERRAHÝ')):
            skipped_cerrahi.append(sinif_dir.name)
            continue

        # Sadece SINIF-1/2/3
        if not any(x in sn for x in ('1', '2', '3')):
            continue

        for cinsiyet_dir in sorted(sinif_dir.iterdir()):
            if not cinsiyet_dir.is_dir():
                continue

            src = cinsiyet_dir
            dst = DEST_DIR / sinif_dir.name / cinsiyet_dir.name

            n_orig, n_total = process_folder(src, dst)
            total_orig += n_orig
            total_all  += n_total
            print(f"  ✅ {sinif_dir.name}/{cinsiyet_dir.name}: "
                  f"{n_orig} orijinal → {n_total} görüntü")

    print()
    print("=" * 60)
    print(f"  Atlanan (cerrahi): {', '.join(skipped_cerrahi) or 'yok'}")
    print(f"  Orijinal SEF      : {total_orig}")
    print(f"  Toplam (augmented): {total_all}")
    print(f"  Çoğaltma oranı    : {total_all / max(total_orig,1):.1f}x")
    print(f"  Hedef klasör      : {DEST_DIR}")
    print("=" * 60)
    print()
    print("  Sonraki adım:")
    print("  VERI_AUGMENTED klasörünü Google Drive'a yükleyin,")
    print("  Colab notebook'unda DATASET_ROOT'u şu şekilde güncelleyin:")
    print("  DATASET_ROOT = '/content/drive/MyDrive/VERI_AUGMENTED'")


if __name__ == "__main__":
    main()
