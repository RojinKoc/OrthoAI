"""
Sefalometrik Röntgen Analiz Sistemi
Multi-Task ResNet50 — Sınıf / Cinsiyet / Yaş Tahmini + Klinik Öneri

Kullanım:
  pip install streamlit torch torchvision Pillow
  streamlit run streamlit_app.py
"""

import streamlit as st
import torch
import torch.nn as nn
import torchvision
from torchvision import transforms
from PIL import Image
import numpy as np
import io

# ─────────────────────────────────────────────────────────────────
# Sayfa ayarları
# ─────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Sefalometrik Röntgen Analizi",
    page_icon="🦷",
    layout="wide",
)

# ─────────────────────────────────────────────────────────────────
# Model Tanımı (Colab'da eğitilen ağla aynı mimari)
# ─────────────────────────────────────────────────────────────────
class MultiTaskNet(nn.Module):
    def __init__(self, drop=0.4):
        super().__init__()
        base = torchvision.models.resnet50(weights=None)
        d = base.fc.in_features
        base.fc = nn.Identity()
        self.bb = base

        def H(o):
            return nn.Sequential(
                nn.Linear(d, 256), nn.BatchNorm1d(256),
                nn.ReLU(), nn.Dropout(drop), nn.Linear(256, o)
            )

        self.sinif    = H(3)
        self.cinsiyet = H(2)
        self.yas      = H(1)

    def forward(self, x):
        f = self.bb(x)
        return self.sinif(f), self.cinsiyet(f), self.yas(f).squeeze(1)


# ─────────────────────────────────────────────────────────────────
# Ön-işleme (eğitimle aynı)
# ─────────────────────────────────────────────────────────────────
IMG_TF = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225]),
])

SINIF_AD    = ["Sınıf I", "Sınıf II", "Sınıf III"]
CINSIYET_AD = ["Erkek", "Kadın"]
DEVICE      = torch.device("cpu")


# ─────────────────────────────────────────────────────────────────
# Model yükleme (cache)
# ─────────────────────────────────────────────────────────────────
@st.cache_resource
def load_model(path: str):
    net = MultiTaskNet().to(DEVICE)
    ckpt = torch.load(path, map_location=DEVICE)
    state = ckpt.get("model_state_dict", ckpt)
    net.load_state_dict(state)
    net.eval()
    return net


# ─────────────────────────────────────────────────────────────────
# Tahmin
# ─────────────────────────────────────────────────────────────────
def predict(model, img: Image.Image):
    x = IMG_TF(img.convert("RGB")).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        os_, oc_, oy_ = model(x)
    sp  = torch.softmax(os_, 1).cpu().numpy()[0]
    cp  = torch.softmax(oc_, 1).cpu().numpy()[0]
    yas = round(float(oy_.cpu().numpy()[0]))
    return {
        "sinif":        SINIF_AD[sp.argmax()],
        "sinif_probs":  sp,
        "cinsiyet":     CINSIYET_AD[cp.argmax()],
        "cinsiyet_probs": cp,
        "yas":          yas,
    }


# ─────────────────────────────────────────────────────────────────
# Klinik Öneri Motoru
# ─────────────────────────────────────────────────────────────────
def klinik_oneriler(sinif: str, cinsiyet: str, yas: int) -> dict:
    """
    Ortodontik literatüre dayalı basit kural tabanlı öneri sistemi.
    Gerçek klinik kararlar her zaman bir uzman hekime danışılarak verilmelidir.
    """
    buyume_aktif = yas <= 17
    buyume_tamamlanmis = yas >= 18

    oneriler = {
        "Sınıf I": {
            "tani": "Normal iskeletsel ilişki (ANB: 0°–4°)",
            "tedavi": [
                "Genellikle hafif dental tedavi yeterlidir.",
                "Kalabalıklık varsa → ekstraksiyonlu/ekstraksiyon-suz ortodontik tedavi.",
                "Büyüme aktif ise fonksiyonel apareylere gerek yoktur.",
            ],
            "takip": "Yıllık kontrol önerilir.",
        },
        "Sınıf II": {
            "tani": "Mandibular retrognatizm veya maksiller prognatizm (ANB > 4°)",
            "tedavi": [
                "Büyüme aktif ise → Fonksiyonel apareye (Activator, Twin Block, Herbst).",
                "Büyüme tamamlanmış ise → Kompansatuvar ortodonti veya ortognatik cerrahi.",
                "Derin kapanış eşlik ediyorsa → vertikal kontrole dikkat.",
            ] if buyume_aktif else [
                "Orta-hafif vaka → Sınıf II elastikler + sabit apareyle kompansasyon.",
                "Şiddetli vaka → Bimaksiller ortognatik cerrahi planlanmalı.",
                "Uyku apnesi şüphesi varsa PSG gereklidir.",
            ],
            "takip": "6 ayda bir kontrol önerilir.",
        },
        "Sınıf III": {
            "tani": "Mandibular prognatizm veya maksiller hipoplazi (ANB < 0°)",
            "tedavi": [
                "Büyüme aktif ise → Yüz maskesi (ters çekme aparey) veya çene ortopedisi.",
                "Erken müdahale (7-10 yaş) büyüme potansiyelini kullanır.",
            ] if buyume_aktif else [
                "Büyüme tamamlanmış → Kompansatuvar ortodonti + Bimaksiller ortognatik cerrahi.",
                "Genioplasti gereksinimi değerlendirilmeli.",
                "Cerrahi öncesi dekompansasyon ortodontisi uygulanmalı.",
            ],
            "takip": "3-6 ayda bir kontrol önerilir.",
        },
    }

    ek_notlar = []
    if cinsiyet == "Kadın" and buyume_aktif:
        ek_notlar.append("Kız hastalarda büyüme atılımı erkeklere göre ~2 yıl erken olur (ortalama 11-13 yaş). Büyüme durumu el bilek grafisiyle teyit edilmelidir.")
    if cinsiyet == "Erkek" and buyume_aktif:
        ek_notlar.append("Erkek hastalarda büyüme atılımı ortalama 13-15 yaş civarındadır. Mandibula büyümesi daha geç ve uzun sürer.")
    if buyume_tamamlanmis:
        ek_notlar.append("Büyüme tamamlandığı için iskeletsel düzeltim ancak ortognatik cerrahi ile mümkündür.")

    oneriler[sinif]["ek_notlar"] = ek_notlar
    return oneriler[sinif]


# ─────────────────────────────────────────────────────────────────
# Arayüz
# ─────────────────────────────────────────────────────────────────
def main():
    # ── Başlık ──────────────────────────────────────────────────
    st.markdown("""
    <div style='text-align:center; padding:10px 0 5px'>
        <h1 style='color:#1a5276'>🦷 Sefalometrik Röntgen Analiz Sistemi</h1>
        <p style='color:#555; font-size:16px'>
        Multi-Task ResNet50 · İskeletsel Sınıf · Cinsiyet · Yaş Tahmini · Klinik Öneri
        </p>
    </div>
    <hr>
    """, unsafe_allow_html=True)

    # ── Yan Panel: Model Yükleme ─────────────────────────────────
    with st.sidebar:
        st.header("⚙️ Model Ayarları")
        model_path = st.text_input(
            "Model Dosyası (.pt)",
            value="cephalo_multitask_resnet50.pt",
            help="Colab'da eğitilen modelin yerel yolunu girin."
        )
        model_loaded = False
        model = None
        if st.button("Modeli Yükle", type="primary"):
            try:
                model = load_model(model_path)
                st.success("✅ Model yüklendi!")
                model_loaded = True
                st.session_state["model"] = model
            except FileNotFoundError:
                st.error(f"Dosya bulunamadı: {model_path}")
            except Exception as e:
                st.error(f"Hata: {e}")

        if "model" in st.session_state:
            model = st.session_state["model"]
            model_loaded = True
            st.info("Model bellekte hazır.")

        st.divider()
        st.caption(
            "⚠️ Bu sistem yalnızca araştırma ve eğitim amaçlıdır. "
            "Klinik kararlar her zaman uzman bir hekim tarafından verilmelidir."
        )

    # ── Ana Alan ────────────────────────────────────────────────
    col_upload, col_result = st.columns([1, 1.4], gap="large")

    with col_upload:
        st.subheader("📤 Görüntü Yükle")
        uploaded = st.file_uploader(
            "Yanal sefalometrik röntgen yükleyin",
            type=["bmp", "jpg", "jpeg", "png"],
            help="Sadece SEF (sefalometrik) görüntüler kullanılmalıdır."
        )

        if uploaded:
            img = Image.open(io.BytesIO(uploaded.read()))
            st.image(img, caption=uploaded.name, use_column_width=True)

            if not model_loaded:
                st.warning("Lütfen önce kenar çubuğundan modeli yükleyin.")
            else:
                if st.button("🔍 Analiz Et", type="primary", use_container_width=True):
                    with st.spinner("Model çalışıyor..."):
                        try:
                            result = predict(model, img)
                            st.session_state["result"] = result
                        except Exception as e:
                            st.error(f"Tahmin hatası: {e}")

    with col_result:
        if "result" in st.session_state:
            res = st.session_state["result"]
            st.subheader("📊 Tahmin Sonuçları")

            # ── Metrik kutular ──
            m1, m2, m3 = st.columns(3)
            m1.metric("İskeletsel Sınıf", res["sinif"])
            m2.metric("Cinsiyet",         res["cinsiyet"])
            m3.metric("Tahmini Yaş",      f"{res['yas']} yıl")

            st.divider()

            # ── Olasılık grafikleri ──
            st.markdown("**Sınıf Olasılıkları**")
            for lbl, prob in zip(SINIF_AD, res["sinif_probs"]):
                st.progress(float(prob), text=f"{lbl}: {prob:.1%}")

            st.markdown("**Cinsiyet Olasılıkları**")
            for lbl, prob in zip(CINSIYET_AD, res["cinsiyet_probs"]):
                st.progress(float(prob), text=f"{lbl}: {prob:.1%}")

            st.divider()

            # ── Klinik Öneri ──
            st.subheader("🏥 Klinik Değerlendirme")
            oneri = klinik_oneriler(res["sinif"], res["cinsiyet"], res["yas"])

            st.markdown(f"**Tanı:** {oneri['tani']}")

            st.markdown("**Tedavi Önerileri:**")
            for o in oneri["tedavi"]:
                st.markdown(f"- {o}")

            st.markdown(f"**Takip:** {oneri['takip']}")

            if oneri.get("ek_notlar"):
                with st.expander("📌 Ek Notlar"):
                    for n in oneri["ek_notlar"]:
                        st.info(n)

            # ── Rapor İndir ──
            st.divider()
            rapor = f"""SEFALOMETRIK RONTGEN ANALIZ RAPORU
======================================
Dosya       : {uploaded.name if uploaded else '-'}
--------------------------------------
İskeletsel Sınıf : {res['sinif']}  ({', '.join(f'{l}={p:.1%}' for l,p in zip(SINIF_AD, res['sinif_probs']))})
Cinsiyet         : {res['cinsiyet']}  ({', '.join(f'{l}={p:.1%}' for l,p in zip(CINSIYET_AD, res['cinsiyet_probs']))})
Tahmini Yaş      : {res['yas']} yıl
--------------------------------------
Tanı       : {oneri['tani']}
Tedavi     :
""" + "\n".join(f"  - {o}" for o in oneri["tedavi"]) + f"""
Takip      : {oneri['takip']}
--------------------------------------
NOT: Bu rapor yapay zeka destekli analiz içerir.
Klinik karar uzman hekim tarafından verilmelidir.
"""
            st.download_button(
                "📥 Raporu İndir (.txt)",
                data=rapor.encode("utf-8"),
                file_name="sefalo_rapor.txt",
                mime="text/plain",
                use_container_width=True,
            )


if __name__ == "__main__":
    main()
