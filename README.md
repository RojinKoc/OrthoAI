# 🦷 OrthoAI — Multi-Task Deep Learning for Orthodontic Decision Support

> **Senior project (B.Sc. Computer Engineering, Karabük University, June 2026)**
> Supervisor: Prof. Dr. İlhami M. Orak

OrthoAI predicts a patient's **skeletal class (Class I / II / III)** and **sex** directly from a lateral cephalometric X-ray with a single multi-task ResNet50 network. A rule-based module then turns those predictions into **literature-backed treatment suggestions**. All of this runs inside a role-based **Streamlit clinic app** with patient records, doctor review and patient submissions.

Instead of the classic pipeline (manually marking anatomical landmarks, then measuring angles), the model works **end-to-end on the raw image**.

---

## ✨ Features

- **Multi-task ResNet50** (ImageNet pre-trained): one shared backbone with separate heads for skeletal class, sex and age.
- **Model comparison** under the same 5-fold protocol: ResNet50 vs VGG16 vs ResNet110.
- **Clinical decision support**: treatment suggestions based on class, age and growth stage (sex-specific growth-spurt thresholds). Sources: Proffit 2018, Baccetti 2005, Ngan & Moon 2015, Littlewood 2016, Papageorgiou 2024.
- **Role-based web app** (Admin / Doctor / Observer / Patient):
  - Patients upload their X-ray and choose a doctor
  - Doctors review pending submissions, run the AI analysis and add treatment notes
  - Observers (e.g. interns) get read-only access
  - Patient dashboard with analysis history, stored in SQLite
- **Data augmentation script** for small medical datasets (8 safe transforms per image).

## 🧠 Model

```mermaid
flowchart LR
    A[Cephalometric X-ray] --> B[Resize 224×224<br/>Grayscale→3ch<br/>ImageNet norm]
    B --> C[ResNet50 backbone<br/>ImageNet pre-trained]
    C --> D1[Head: Skeletal class<br/>Linear-BN-ReLU-Dropout-Linear → 3]
    C --> D2[Head: Sex<br/>→ 2]
    C --> D3[Head: Age<br/>→ 1, regression]
    D1 --> E[Rule-based clinical<br/>decision module]
    D2 --> E
    E --> F[Treatment suggestion<br/>in Streamlit app]
```

| Setting | Value |
|---|---|
| Loss | `1.0·CE(class) + 0.8·CE(sex) + 0.3·SmoothL1(age)` |
| Optimizer | AdamW, lr = 1e-4, weight decay = 1e-4, cosine annealing |
| Training | 50 epochs, batch size 8, mixed precision |
| Validation | 5-fold Stratified K-Fold (stratified on class) |
| Augmentation | horizontal flip, ±10° rotation, brightness/contrast jitter, small translation |

## 📊 Results

The dataset has **68 lateral cephalometric radiographs** from a single clinic. Each fold trains on ~54 images and validates on ~14.

**Model comparison (5-fold mean, validation):**

| Model | Params | Pre-training | Skeletal class acc. | Sex acc. |
|---|---|---|---|---|
| **ResNet50** | 25.6M | ImageNet | **67.58%** | **82.20%** |
| VGG16 | 138M | ImageNet | 66.15% | 79.01% |
| ResNet110 | 1.7M | none | 60.11% | 53.30% |

**ResNet50 per fold:**

| Fold | Class acc. | Sex acc. |
|---|---|---|
| 1 | 71.43% | 78.57% |
| 2 | 64.29% | 92.86% |
| 3 | 71.43% | 85.71% |
| 4 | 46.15% | 84.62% |
| 5 | 84.62% | 69.23% |
| **Mean** | **67.58%** | **82.20%** |

**Limitations (honest take):** 68 images is very small. With only ~14 validation images per fold, one wrong prediction moves accuracy by about 7 points, which explains the large spread across folds. The data also comes from a single institution and the classes are imbalanced (Class II is the most confused). For reference, published work with ~1,600 images reaches ~90% class accuracy. The next steps are a larger multi-center dataset, more modern backbones (EfficientNet, ViT) and attention maps (Grad-CAM) for interpretability.

## 📁 Repository structure

```
.
├── app.py                     # Full clinic app: login, roles, patients, AI analysis, SQLite
├── streamlit_app.py           # Lightweight single-page demo: upload X-ray → prediction + suggestion
├── augment_dataset.py         # Offline data augmentation (68 → ~544 images)
├── notebooks/
│   ├── cephalo_multitask_resnet50.ipynb   # Training: multi-task ResNet50, 5-fold CV (Colab)
│   └── cephalo_model_karsilastirma.ipynb  # Model comparison: ResNet50 vs VGG16 vs ResNet110
└── requirements.txt
```

## 🚀 Run locally

```bash
git clone https://github.com/RojinKoc/OrthoAI.git
cd OrthoAI
pip install -r requirements.txt

# Put the trained weights file next to app.py (see "Model weights" below)
streamlit run app.py            # full clinic app
# or
streamlit run streamlit_app.py  # simple demo
```

The SQLite database (`orthoai_v5.db`) is created automatically on first run, together with **demo accounts** (password `12345`): `admin`, `dr.rojin`, `stajyer`. These are for local testing only. Change them before any real deployment.

### Model weights
The trained checkpoint (`cephalo_multitask_resnet50.pt`, ~100 MB) is not stored in git. Download it from the **Releases** page and place it in the project root.

To train your own: open `notebooks/cephalo_multitask_resnet50.ipynb` in Google Colab, set `DATASET_ROOT` to your data folder and run all cells.

## 🔒 Data & privacy

The radiographs used in this project are **real patient data and are not published** in this repository. The repository contains only code. To train the model, you need your own dataset in this structure:

```
SINIF-1/ERKEK/*.bmp   SINIF-1/KADIN/*.bmp
SINIF-2/...           SINIF-3/...
```

This is a **research/educational prototype, not a medical device**. Its outputs must not replace a clinician's diagnosis.

## 🛠️ Tech stack

Python · PyTorch · torchvision · scikit-learn · pandas · NumPy · Streamlit · SQLite · Google Colab

---

### 🇹🇷 Türkçe özet
Bu proje, yanal sefalometrik röntgenlerden iskeletsel sınıf (I/II/III) ve cinsiyet tahmini yapan çoklu görevli bir ResNet50 modeli ile literatüre dayalı tedavi önerileri sunan rol tabanlı bir Streamlit klinik karar destek uygulamasıdır. 68 görüntülük veri setinde 5-katlı çapraz doğrulama ile ortalama **%67,58 sınıf** ve **%82,20 cinsiyet** doğruluğu elde edilmiştir. Hasta verileri gizlilik nedeniyle paylaşılmamaktadır.

**Author:** Rojin Koç · [LinkedIn](https://linkedin.com/in/rojinkoc) · rojinin.koc@gmail.com
