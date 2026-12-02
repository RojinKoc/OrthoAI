import streamlit as st
import pandas as pd
import sqlite3
import time
import hashlib
import torch
import torch.nn as nn
import torchvision
from torchvision import transforms
from PIL import Image
from datetime import datetime, date
import io

# ─────────────────────────────────────────────────────────────────────────────
# SAYFA AYARLARI
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(page_title="OrthoAI - Klinik Karar Destek", layout="wide", page_icon="🦷")

st.markdown("""
<style>
    .main { background-color: #0E1117; color: #FAFAFA; }
    [data-testid="stSidebar"] { background-color: #1A1C24; border-right: 1px solid #2D3748; }
    div[data-testid="metric-container"] {
        background-color: #262D3D; padding: 15px; border-radius: 10px; border: 1px solid #4A5568;
    }
    .suggestion-box {
        padding: 15px; background-color: #22543D; color: #C6F6D5; border-radius: 8px;
        border-left: 5px solid #48BB78; margin-top: 15px;
    }
    .warning-box {
        padding: 12px; background-color: #744210; color: #FBD38D; border-radius: 8px;
        border-left: 5px solid #F6AD55; margin-top: 10px;
    }
    .info-box {
        padding: 12px; background-color: #1A365D; color: #BEE3F8; border-radius: 8px;
        border-left: 5px solid #4299E1; margin-top: 10px;
    }
    .hasta-box {
        padding: 20px; background-color: #1a2744; color: #BEE3F8; border-radius: 12px;
        border: 1px solid #4299E1; margin: 20px 0; text-align: center;
    }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# MODEL MİMARİSİ
# ─────────────────────────────────────────────────────────────────────────────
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
                nn.ReLU(), nn.Dropout(drop), nn.Linear(256, o))
        self.sinif    = H(3)
        self.cinsiyet = H(2)
        self.yas      = H(1)

    def forward(self, x):
        f = self.bb(x)
        return self.sinif(f), self.cinsiyet(f), self.yas(f).squeeze(1)

IMG_TF = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

SINIF_AD    = ["Sınıf I", "Sınıf II", "Sınıf III"]
CINSIYET_AD = ["Erkek", "Kadın"]
DEVICE      = torch.device("cpu")

@st.cache_resource
def load_model(path):
    net = MultiTaskNet().to(DEVICE)
    ckpt = torch.load(path, map_location=DEVICE)
    net.load_state_dict(ckpt.get("model_state_dict", ckpt))
    net.eval()
    return net

def predict(model, img: Image.Image):
    x = IMG_TF(img.convert("RGB")).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        os_, oc_, oy_ = model(x)
    sp = torch.softmax(os_, 1).cpu().numpy()[0]
    cp = torch.softmax(oc_, 1).cpu().numpy()[0]
    return {
        "sinif":         SINIF_AD[sp.argmax()],
        "sinif_id":      int(sp.argmax()) + 1,
        "sinif_probs":   sp,
        "cinsiyet":      CINSIYET_AD[cp.argmax()],
        "cinsiyet_probs": cp,
    }

# ─────────────────────────────────────────────────────────────────────────────
# KLİNİK ÖNERİ  (gerçek yaşa göre çalışır)
# ─────────────────────────────────────────────────────────────────────────────
def klinik_oneri(sinif: str, yas: int, cinsiyet: str) -> dict:
    """
    Literatüre dayalı klinik karar destek önerileri.
    Kaynaklar: Proffit ve ark. (2018), Baccetti ve ark. (2005),
    Papageorgiou ve ark. (2024), Ngan & Moon (2015), Littlewood ve ark. (2016)
    """
    # Cinsiyet bazlı büyüme atılımı eşiği (Baccetti ve ark., 2005)
    if cinsiyet == "Kadın":
        buyume_siniri = 15   # kızlarda büyüme atılımı ort. 11-12 yaş, 15'e kadar aktif
    else:
        buyume_siniri = 17   # erkeklerde ort. 13-14 yaş, 17'ye kadar aktif
    buyume_aktif = yas <= buyume_siniri

    # Yaş aralığı belirle
    erken_donem  = yas <= 10   # erken karma dişlenme
    orta_donem   = 11 <= yas <= buyume_siniri  # aktif büyüme atılımı
    yetiskin     = not buyume_aktif

    oneriler = {
        "Sınıf I": {
            "tani": "Normal iskeletsel ilişki — ANB: 0°–4° (Littlewood ve ark., 2016)",
            "tedavi": (
                ["Hafif dental anomali: sabit ortodontik tedavi yeterlidir.",
                 "Hafif-orta kalabalık (2–5 mm): arklara bağlı ekstraksiyon kararı verilir.",
                 "Şiddetli kalabalık: seçici diş çekimi protokole dahil edilebilir.",
                 "Büyüme aktif ise erken müdahale ilerleyen iskeletsel sorunları önler."]
                if buyume_aktif else
                ["Sabit aparey veya şeffaf plak (aligner) sistemi uygulanabilir.",
                 "Şiddetli çapraşıklıkta seçici diş çekimi değerlendirilebilir.",
                 "İskeletsel komponent yoksa cerrahi endikasyon beklenmez."]
            ),
            "takip": "Yıllık rutin kontrol önerilir.",
        },
        "Sınıf II": {
            "tani": "Mandibular retrognatizm veya maksiller prognatizm — ANB > 4° (Proffit ve ark., 2018)",
            "tedavi": (
                ["Erken dönem (≤10 yaş): hafif vakada erken müdahale; ciddi vakada büyüme atılımı beklenir.",
                 "Büyüme atılımında (11–15 yaş): fonksiyonel aparey — Twin Block, Herbst veya Forsus.",
                 "Derin kapanış varsa vertikal boyut kontrolüne özellikle dikkat edilmeli.",
                 "CVM indeksi ile iskeletsel olgunluk değerlendirilerek tedavi zamanı optimize edilmeli."]
                if buyume_aktif else
                ["Hafif-orta vaka: Sınıf II elastikler ile dental kamuflaj tedavisi uygulanabilir.",
                 "Şiddetli iskeletsel uyumsuzluk: bimaksiller ortognatik cerrahi (Le Fort I + BSSO) planlanmalı.",
                 "Cerrahi öncesi 12–18 ay dekompansasyon ortodontisi gereklidir.",
                 "Uyku apnesi şüphesi varsa polisomnografi istenebilir."]
            ),
            "takip": "Büyüme döneminde 4–6 ayda bir; yetişkinde 6 ayda bir kontrol önerilir.",
        },
        "Sınıf III": {
            "tani": "Mandibular prognatizm veya maksiller hipoplazi — ANB < 0° (Ngan & Moon, 2015)",
            "tedavi": (
                ["Erken dönem (≤10 yaş): yüz maskesi (fasiyal maske) + hızlı damak genişletmesi (RME).",
                 "8 yaş öncesi başlanan tedavide kemik sütürleri geniş olduğundan protraksiyon daha etkilidir.",
                 "Hafif-orta vaka: büyüme atılımında dental kamuflaj tedavisi değerlendirilebilir.",
                 "Tedavi uzun süreli retansiyon gerektirir; relaps riski yüksektir."]
                if buyume_aktif else
                ["Hafif vaka: dental kamuflaj (kompansasyon ortodontisi) uygulanabilir.",
                 "Şiddetli vaka: mandibular geri alma veya bimaksiller cerrahi tek kalıcı çözümdür.",
                 "Cerrahi öncesi dekompansasyon ortodontisi zorunludur.",
                 "Genioplasti ihtiyacı ayrıca değerlendirilmelidir."]
            ),
            "takip": "Büyüme döneminde 3–4 ayda bir; yetişkinde 6 ayda bir kontrol önerilir.",
        },
    }

    ek = []
    if buyume_aktif:
        if cinsiyet == "Kadın":
            ek.append(
                "👧 Kız hastalarda büyüme atılımı erkeklere kıyasla ~1–2 yıl erken başlar "
                "(ort. 11–12 yaş zirve). Büyüme modifikasyonu tedavisine daha erken başlanması önerilir "
                "(Baccetti ve ark., 2005)."
            )
        else:
            ek.append(
                "👦 Erkek hastalarda büyüme atılımı ort. 13–14 yaşta zirveye ulaşır; "
                "mandibula büyümesi kızlara göre daha uzun sürer. "
                "Fonksiyonel aparey tedavisi için büyüme atılımı öncesi dönem en uygun zamandır "
                "(Baccetti ve ark., 2005)."
            )
        ek.append(
            "📋 El-bilek grafisi veya Servikal Vertebra Olgunlaşma (CVM) indeksi ile "
            "iskeletsel olgunluk evrelendirilmesi tedavi zamanlamasını optimize eder."
        )
    else:
        ek.append(
            "⚠️ Büyüme tamamlandığı için iskeletsel düzeltim yalnızca ortognatik cerrahi "
            "ile mümkündür. Dental kamuflaj ancak hafif vakalarda uygulanabilir."
        )

    oneriler[sinif]["ek"] = ek
    return oneriler[sinif]

# ─────────────────────────────────────────────────────────────────────────────
# VERİTABANI
# ─────────────────────────────────────────────────────────────────────────────
DB_NAME = "orthoai_v5.db"

def make_hash(pw): return hashlib.sha256(pw.encode()).hexdigest()

def init_db():
    conn = sqlite3.connect(DB_NAME, check_same_thread=False)
    c = conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS user_roles(
        id INTEGER PRIMARY KEY, name TEXT, description TEXT)''')
    c.execute('''CREATE TABLE IF NOT EXISTS users(
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        username TEXT UNIQUE, password TEXT, full_name TEXT,
        role_id INTEGER, created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
        FOREIGN KEY(role_id) REFERENCES user_roles(id))''')
    c.execute('''CREATE TABLE IF NOT EXISTS patients(
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        doctor_id INTEGER, tc_no TEXT UNIQUE, full_name TEXT,
        birth_date DATE, gender TEXT, phone TEXT, email TEXT,
        created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
        FOREIGN KEY(doctor_id) REFERENCES users(id))''')
    c.execute('''CREATE TABLE IF NOT EXISTS analyses(
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        patient_id INTEGER,
        sinif_pred TEXT, sinif_pred_id INTEGER,
        cinsiyet_pred TEXT,
        yas_gercek INTEGER,
        sinif_probs TEXT, cinsiyet_probs TEXT,
        treatment_note TEXT,
        image_data BLOB,
        created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
        FOREIGN KEY(patient_id) REFERENCES patients(id))''')
    # Migrate: add image_data column if it doesn't exist yet
    try:
        conn_tmp = sqlite3.connect(DB_NAME, check_same_thread=False)
        conn_tmp.execute("ALTER TABLE analyses ADD COLUMN image_data BLOB")
        conn_tmp.commit()
        conn_tmp.close()
    except Exception:
        pass  # column already exists
    # Hasta başvuruları (Hasta rolü görüntü yüklediğinde oluşur, doktor analiz eder)
    c.execute('''CREATE TABLE IF NOT EXISTS hasta_basvurulari(
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        hasta_user_id INTEGER,
        doctor_id INTEGER,
        tc_no TEXT, full_name TEXT, birth_date DATE, gender TEXT, phone TEXT,
        image_data BLOB,
        durum TEXT DEFAULT 'Beklemede',
        created_at DATETIME DEFAULT CURRENT_TIMESTAMP)''')

    # Roller
    c.execute("INSERT OR IGNORE INTO user_roles VALUES (1,'Admin','Yönetici')")
    c.execute("INSERT OR IGNORE INTO user_roles VALUES (2,'Doktor','Hekim')")
    c.execute("INSERT OR IGNORE INTO user_roles VALUES (3,'İzleyici','Stajyer')")
    c.execute("INSERT OR IGNORE INTO user_roles VALUES (4,'Hasta','Hasta')")

    # Varsayılan kullanıcılar (şifre: 12345)
    pw = make_hash("12345")
    for u in [('admin',    pw, 'Süper Yönetici', 1),
              ('dr.rojin', pw, 'Dr. Rojin Koç',  2),
              ('stajyer',  pw, 'Stajyer Ali',     3)]:
        c.execute("INSERT OR IGNORE INTO users(username,password,full_name,role_id) VALUES(?,?,?,?)", u)
    conn.commit(); conn.close()

def get_conn():
    conn = sqlite3.connect(DB_NAME, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn

def login_user(username, password):
    conn = get_conn()
    user = conn.execute(
        "SELECT u.*, r.name as role_name FROM users u JOIN user_roles r ON u.role_id=r.id WHERE u.username=?",
        (username,)).fetchone()
    conn.close()
    if user and make_hash(password) == user['password']: return user
    return None

def register_user(username, password, fullname, role_id):
    conn = get_conn()
    try:
        conn.execute("INSERT INTO users(username,password,full_name,role_id) VALUES(?,?,?,?)",
                     (username, make_hash(password), fullname, role_id))
        conn.commit(); return True
    except sqlite3.IntegrityError: return False
    finally: conn.close()

def get_doctors():
    conn = get_conn()
    rows = conn.execute("SELECT id, full_name FROM users WHERE role_id=2").fetchall()
    conn.close()
    return rows

def get_dashboard(user_id, role):
    conn = get_conn()
    # Admin ve İzleyici tüm hastaları görür; Doktor sadece kendi hastalarını
    if role in ('Admin', 'İzleyici'):
        where, params = "", ()
    else:
        where, params = "WHERE p.doctor_id=?", (user_id,)
    df = pd.read_sql(f"""
        SELECT p.id, p.tc_no, p.full_name, p.birth_date, p.gender, p.phone,
               u.full_name as doctor_name,
               a.sinif_pred, a.cinsiyet_pred, a.yas_gercek,
               a.treatment_note, a.created_at as analiz_tarihi
        FROM patients p
        JOIN users u ON p.doctor_id=u.id
        LEFT JOIN analyses a ON p.id=a.patient_id
            AND a.id=(SELECT MAX(id) FROM analyses WHERE patient_id=p.id)
        {where} ORDER BY p.id DESC""", conn, params=params)
    conn.close()
    def calc_age(bd):
        try:
            d = datetime.strptime(str(bd), "%Y-%m-%d").date()
            return date.today().year - d.year
        except: return "-"
    if not df.empty:
        df['gercek_yas'] = df['birth_date'].apply(calc_age)
    return df

def get_bekleyen_basvurular(doctor_id, role):
    conn = get_conn()
    if role == 'Admin':
        rows = conn.execute("""
            SELECT hb.*, u.full_name as doctor_name
            FROM hasta_basvurulari hb
            JOIN users u ON hb.doctor_id=u.id
            WHERE hb.durum='Beklemede' ORDER BY hb.created_at DESC""").fetchall()
    else:
        rows = conn.execute("""
            SELECT hb.*, u.full_name as doctor_name
            FROM hasta_basvurulari hb
            JOIN users u ON hb.doctor_id=u.id
            WHERE hb.doctor_id=? AND hb.durum='Beklemede'
            ORDER BY hb.created_at DESC""", (doctor_id,)).fetchall()
    conn.close()
    return rows

def save_basvuru(hasta_user_id, doctor_id, tc, name, bdate, gender, phone, image_bytes):
    conn = get_conn(); c = conn.cursor()
    try:
        c.execute("""INSERT INTO hasta_basvurulari
            (hasta_user_id,doctor_id,tc_no,full_name,birth_date,gender,phone,image_data)
            VALUES(?,?,?,?,?,?,?,?)""",
            (hasta_user_id, doctor_id, tc, name, str(bdate), gender, phone, image_bytes))
        conn.commit(); return True
    except Exception as e:
        conn.rollback(); st.error(str(e)); return False
    finally: conn.close()

def save_analysis(doctor_id, tc, name, bdate, gender, phone,
                  sinif_pred, sinif_pred_id, cinsiyet_pred,
                  yas_gercek, sinif_probs, cinsiyet_probs,
                  basvuru_id=None, image_bytes=None):
    conn = get_conn(); c = conn.cursor()
    try:
        exist = c.execute("SELECT id FROM patients WHERE tc_no=?", (tc,)).fetchone()
        if exist:
            p_id = exist['id']
            c.execute("UPDATE patients SET full_name=?,birth_date=?,gender=?,phone=? WHERE id=?",
                      (name, bdate, gender, phone, p_id))
        else:
            c.execute("INSERT INTO patients(doctor_id,tc_no,full_name,birth_date,gender,phone,email) VALUES(?,?,?,?,?,?,'')",
                      (doctor_id, tc, name, bdate, gender, phone))
            p_id = c.lastrowid
        c.execute("""INSERT INTO analyses
            (patient_id,sinif_pred,sinif_pred_id,cinsiyet_pred,yas_gercek,sinif_probs,cinsiyet_probs,image_data)
            VALUES(?,?,?,?,?,?,?,?)""",
            (p_id, sinif_pred, sinif_pred_id, cinsiyet_pred,
             yas_gercek, str(sinif_probs.tolist()), str(cinsiyet_probs.tolist()), image_bytes))
        # Başvuruyu tamamlandı olarak işaretle
        if basvuru_id:
            c.execute("UPDATE hasta_basvurulari SET durum='Tamamlandi' WHERE id=?", (basvuru_id,))
        conn.commit(); return True
    except Exception as e:
        conn.rollback(); st.error(str(e)); return False
    finally: conn.close()

def delete_record(p_id):
    conn = get_conn()
    conn.execute("DELETE FROM analyses WHERE patient_id=?", (p_id,))
    conn.execute("DELETE FROM patients WHERE id=?", (p_id,))
    conn.commit(); conn.close()

init_db()

# ─────────────────────────────────────────────────────────────────────────────
# SESSION STATE
# ─────────────────────────────────────────────────────────────────────────────
for k, v in [('logged_in', False), ('page', 'login'), ('sel_patient', None),
             ('sel_basvuru', None)]:
    if k not in st.session_state: st.session_state[k] = v

def get_model(): return st.session_state.get("model", None)

# ─────────────────────────────────────────────────────────────────────────────
# GİRİŞ / KAYIT EKRANI
# ─────────────────────────────────────────────────────────────────────────────
if not st.session_state.logged_in:
    _, c2, _ = st.columns([1, 1.5, 1])
    with c2:
        st.markdown("<br><h1 style='text-align:center'>🦷 OrthoAI Giriş</h1>", unsafe_allow_html=True)
        tab1, tab2 = st.tabs(["🔑 Giriş Yap", "📝 Kayıt Ol"])

        with tab1:
            with st.form("login"):
                u = st.text_input("Kullanıcı Adı", placeholder="dr.rojin")
                p = st.text_input("Şifre", type="password")
                if st.form_submit_button("Giriş Yap", use_container_width=True):
                    user = login_user(u, p)
                    if user:
                        st.session_state.update(
                            logged_in=True, user_id=user['id'],
                            user_name=user['full_name'], role=user['role_name'],
                            page='dashboard')
                        st.rerun()
                    else:
                        st.error("Kullanıcı adı veya şifre hatalı!")

        with tab2:
            with st.form("register"):
                nu = st.text_input("Kullanıcı Adı")
                np = st.text_input("Şifre", type="password")
                nn = st.text_input("Ad Soyad")
                nr = st.selectbox("Rol", ["Hasta", "Doktor", "İzleyici"])
                rol_map = {"Hasta": 4, "Doktor": 2, "İzleyici": 3}
                if st.form_submit_button("Kayıt Ol", use_container_width=True):
                    if nu and np and nn:
                        if register_user(nu, np, nn, rol_map[nr]):
                            st.success("Kayıt başarılı! Giriş sekmesinden giriş yapın.")
                        else:
                            st.error("Bu kullanıcı adı zaten alınmış.")
                    else:
                        st.warning("Tüm alanları doldurun.")

# ─────────────────────────────────────────────────────────────────────────────
# ANA UYGULAMA
# ─────────────────────────────────────────────────────────────────────────────
else:
    role = st.session_state.role

    # ── Sidebar ──────────────────────────────────────────────────────────────
    with st.sidebar:
        st.title(f"👤 {st.session_state.user_name}")
        st.info(f"Yetki: {role}")
        st.divider()

        if role == 'Hasta':
            if st.button("📤 Görüntü Gönder", use_container_width=True):
                st.session_state.page = 'hasta_basvuru'; st.rerun()
            if st.button("📋 Başvurularım", use_container_width=True):
                st.session_state.page = 'hasta_sonuc'; st.rerun()
        else:
            if st.button("📊 Yönetim Paneli", use_container_width=True):
                st.session_state.page = 'dashboard'; st.rerun()
            if role in ('Admin', 'Doktor'):
                if st.button("➕ Yeni Analiz", use_container_width=True):
                    st.session_state.page = 'analysis'; st.rerun()
                # Bekleyen başvuru sayısı
                bekleyenler = get_bekleyen_basvurular(st.session_state.user_id, role)
                lbl = f"📥 Hasta Başvuruları"
                if bekleyenler:
                    lbl += f" 🔴 {len(bekleyenler)}"
                if st.button(lbl, use_container_width=True):
                    st.session_state.page = 'basvurular'; st.rerun()

        if role != 'Hasta':
            st.divider()
            st.subheader("⚙️ Model")
            model_path = st.text_input("Model yolu (.pt)", value="cephalo_multitask_resnet50.pt")
            if st.button("Modeli Yükle", use_container_width=True):
                try:
                    m = load_model(model_path)
                    st.session_state["model"] = m
                    st.success("✅ Model yüklendi!")
                except Exception as e:
                    st.error(f"Hata: {e}")
            if get_model(): st.caption("🟢 Model hazır")
            else:           st.caption("🔴 Model yüklenmedi")

        st.divider()
        if st.button("Çıkış Yap", use_container_width=True):
            st.session_state.clear(); st.rerun()
        st.caption("⚠️ Bu sistem yalnızca araştırma amaçlıdır.")

    # ─────────────────────────────────────────────────────────────────────────
    # HASTA ROLÜ — GÖRÜNTÜ GÖNDER
    # ─────────────────────────────────────────────────────────────────────────
    if st.session_state.page == 'hasta_basvuru':
        st.title("📤 Röntgen Gönder")
        st.markdown("<div class='info-box'>Röntgeninizi yükleyin ve doktorunuzu seçin. "
                    "Analiziniz doktorunuz tarafından gerçekleştirilecek ve size bildirilecektir.</div>",
                    unsafe_allow_html=True)
        st.write("")

        doctors = get_doctors()
        if not doctors:
            st.error("Sistemde kayıtlı doktor bulunmuyor.")
            st.stop()

        with st.form("hasta_form"):
            tc     = st.text_input("TC Kimlik No", max_chars=11)
            name   = st.text_input("Ad Soyad")
            bdate  = st.date_input("Doğum Tarihi", value=date(1990,1,1),
                                   min_value=date(1950,1,1), max_value=date.today())
            gender = st.selectbox("Cinsiyet", ["Kadın", "Erkek"])
            phone  = st.text_input("Telefon")
            doc_id = st.selectbox("Doktorunuzu Seçin",
                                  options=[d['id'] for d in doctors],
                                  format_func=lambda x: next(d['full_name'] for d in doctors if d['id']==x))
            file   = st.file_uploader("Sefalometrik Röntgen (BMP/JPG/PNG)",
                                      type=['bmp','png','jpg','jpeg'])
            submitted = st.form_submit_button("Gönder 🚀", use_container_width=True)

        if submitted:
            hatalar = []
            if not name:
                hatalar.append("Ad Soyad boş bırakılamaz.")
            if len(tc) < 11:
                hatalar.append(f"TC Kimlik No 11 hane olmalı (şu an {len(tc)} hane girildi).")
            if not file:
                hatalar.append("Röntgen görüntüsü yüklenmedi.")
            if hatalar:
                for h in hatalar:
                    st.error(h)
            else:
                img_bytes = file.read()
                if save_basvuru(st.session_state.user_id, doc_id, tc, name,
                                bdate, gender, phone, img_bytes):
                    st.success("✅ Başvurunuz iletildi! Doktorunuz analizi tamamladığında bilgilendirileceksiniz.")

    # ─────────────────────────────────────────────────────────────────────────
    # HASTA ROLÜ — BAŞVURU DURUMU
    # ─────────────────────────────────────────────────────────────────────────
    elif st.session_state.page == 'hasta_sonuc':
        st.title("📋 Başvurularım")
        conn = get_conn()
        rows = conn.execute("""
            SELECT hb.*, u.full_name as doctor_name
            FROM hasta_basvurulari hb
            JOIN users u ON hb.doctor_id=u.id
            WHERE hb.hasta_user_id=?
            ORDER BY hb.created_at DESC""",
            (st.session_state.user_id,)).fetchall()
        conn.close()
        if not rows:
            st.info("Henüz başvurunuz bulunmuyor.")
        else:
            for r in rows:
                durum_icon = "🟡 Beklemede" if r['durum'] == 'Beklemede' else "✅ Tamamlandı"
                st.markdown(f"""
                <div class='info-box'>
                <b>{r['full_name']}</b> | TC: {r['tc_no']} |
                Doktor: {r['doctor_name']} | {durum_icon}<br>
                <small>Tarih: {r['created_at']}</small>
                </div>""", unsafe_allow_html=True)

    # ─────────────────────────────────────────────────────────────────────────
    # DOKTOR/ADMİN — HASTA BAŞVURULARI (gelen kutusu)
    # ─────────────────────────────────────────────────────────────────────────
    elif st.session_state.page == 'basvurular':
        st.title("📥 Bekleyen Hasta Başvuruları")
        bekleyenler = get_bekleyen_basvurular(st.session_state.user_id, role)

        if not bekleyenler:
            st.info("Bekleyen başvuru yok.")
        else:
            if not get_model():
                st.warning("⚠️ Analiz yapmak için sol panelden modeli yükleyin.")

            for b in bekleyenler:
                with st.expander(f"👤 {b['full_name']} — TC: {b['tc_no']} | {b['created_at'][:16]}"):
                    c1, c2 = st.columns([1, 1])
                    with c1:
                        st.write(f"**Doğum Tarihi:** {b['birth_date']}")
                        st.write(f"**Cinsiyet:** {b['gender']}")
                        st.write(f"**Telefon:** {b['phone']}")
                        st.write(f"**Atanan Doktor:** {b['doctor_name']}")
                    with c2:
                        if b['image_data']:
                            img = Image.open(io.BytesIO(b['image_data']))
                            st.image(img, caption="Hasta Röntgeni", use_column_width=True)

                    if get_model() and st.button(f"✅ Analiz Et & Kaydet", key=f"analiz_{b['id']}"):
                        with st.spinner("Model çalışıyor..."):
                            res = predict(get_model(), img)
                        try:
                            bd = datetime.strptime(str(b['birth_date']), "%Y-%m-%d").date()
                            yas_gercek = date.today().year - bd.year
                        except:
                            yas_gercek = 0

                        if save_analysis(
                            b['doctor_id'], b['tc_no'], b['full_name'],
                            b['birth_date'], b['gender'], b['phone'],
                            res['sinif'], res['sinif_id'], res['cinsiyet'],
                            yas_gercek, res['sinif_probs'], res['cinsiyet_probs'],
                            basvuru_id=b['id']
                        ):
                            st.success(f"✅ {b['full_name']} analizi tamamlandı: **{res['sinif']}** / **{res['cinsiyet']}**")
                            time.sleep(1); st.rerun()

    # ─────────────────────────────────────────────────────────────────────────
    # DASHBOARD (Admin / Doktor / İzleyici)
    # ─────────────────────────────────────────────────────────────────────────
    elif st.session_state.page == 'dashboard':
        st.title("📋 Hasta Yönetim Paneli")
        df = get_dashboard(st.session_state.user_id, role)

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Toplam Hasta", len(df))
        k2.metric("Sınıf I",   len(df[df['sinif_pred'] == 'Sınıf I'])   if not df.empty else 0)
        k3.metric("Sınıf II",  len(df[df['sinif_pred'] == 'Sınıf II'])  if not df.empty else 0)
        k4.metric("Sınıf III", len(df[df['sinif_pred'] == 'Sınıf III']) if not df.empty else 0)

        st.divider()
        search = st.text_input("🔍 İsim veya TC Ara")
        if search and not df.empty:
            df = df[df['full_name'].str.contains(search, case=False, na=False) |
                    df['tc_no'].astype(str).str.contains(search)]

        if not df.empty:
            st.dataframe(df[['tc_no','full_name','gercek_yas','gender',
                              'sinif_pred','cinsiyet_pred','yas_gercek',
                              'doctor_name','analiz_tarihi']].rename(columns={
                'tc_no':'TC No', 'full_name':'Ad Soyad', 'gercek_yas':'Gerçek Yaş',
                'gender':'Cinsiyet', 'sinif_pred':'Sınıf (AI)', 'cinsiyet_pred':'Cin. (AI)',
                'yas_gercek':'Yaş', 'doctor_name':'Doktor', 'analiz_tarihi':'Tarih'
            }), use_container_width=True, hide_index=True)

            c_sel, c_btn = st.columns([3, 1])
            with c_sel:
                pat_tc = st.selectbox("İşlem yapılacak hasta:",
                    df['tc_no'].tolist(),
                    format_func=lambda x: f"{x} — {df[df['tc_no']==x]['full_name'].values[0]}")
            with c_btn:
                st.write(""); st.write("")
                if st.button("Detay >", type="primary"):
                    st.session_state.sel_patient = df[df['tc_no'] == pat_tc].iloc[0]
                    st.session_state.page = 'detail'; st.rerun()
        else:
            st.info("Kayıtlı hasta yok.")

    # ─────────────────────────────────────────────────────────────────────────
    # YENİ ANALİZ (Doktor / Admin doğrudan girer)
    # ─────────────────────────────────────────────────────────────────────────
    elif st.session_state.page == 'analysis':
        st.title("🧠 Yeni Hasta Analizi")
        if not get_model():
            st.warning("⚠️ Lütfen önce sol panelden modeli yükleyin.")
            st.stop()

        c1, c2 = st.columns(2)
        with c1:
            st.subheader("Hasta Bilgileri")
            tc = st.text_input("TC Kimlik No", max_chars=11)
            conn = get_conn()
            exist = conn.execute("SELECT * FROM patients WHERE tc_no=?", (tc,)).fetchone()
            conn.close()
            dn, db, dp = "", date(2010, 1, 1), ""
            if exist:
                st.success(f"Kayıtlı hasta: {exist['full_name']}")
                dn, dp = exist['full_name'], exist['phone']
                try: db = datetime.strptime(exist['birth_date'], '%Y-%m-%d').date()
                except: pass

            with st.form("new_analysis"):
                name   = st.text_input("Ad Soyad", value=dn)
                bdate  = st.date_input("Doğum Tarihi", value=db,
                                       min_value=date(1950,1,1), max_value=date.today())
                gender = st.selectbox("Cinsiyet", ["Kadın", "Erkek"])
                phone  = st.text_input("Telefon", value=dp)
                file   = st.file_uploader("Sefalometrik Röntgen (BMP/JPG/PNG)",
                                          type=['bmp','png','jpg','jpeg'])
                submitted = st.form_submit_button("Analizi Başlat 🚀", use_container_width=True)

        with c2:
            if submitted:
                if not file:
                    st.error("Lütfen bir röntgen görüntüsü yükleyin.")
                elif len(tc) != 11:
                    st.error("TC Kimlik No 11 haneli olmalıdır.")
                else:
                    st.subheader("Analiz Sonuçları")
                    with st.spinner("Model çalışıyor..."):
                        img_bytes = file.read()
                        img = Image.open(io.BytesIO(img_bytes))
                        res = predict(get_model(), img)

                    yas_gercek = date.today().year - bdate.year

                    m1, m2, m3 = st.columns(3)
                    m1.metric("🦷 İskeletsel Sınıf", res['sinif'])
                    m2.metric("👤 Cinsiyet (AI)",    res['cinsiyet'])
                    m3.metric("📅 Yaş (Gerçek)",     f"{yas_gercek} yıl")

                    st.divider()
                    st.markdown("**Sınıf Olasılıkları**")
                    for lbl, p in zip(["Sınıf I","Sınıf II","Sınıf III"], res['sinif_probs']):
                        st.progress(float(p), text=f"{lbl}: {p:.1%}")

                    st.markdown("**Cinsiyet Olasılıkları**")
                    for lbl, p in zip(["Erkek","Kadın"], res['cinsiyet_probs']):
                        st.progress(float(p), text=f"{lbl}: {p:.1%}")

                    st.divider()
                    st.image(img, caption="Yüklenen Sefalometrik Görüntü", width=600)
                    st.divider()
                    oneri = klinik_oneri(res['sinif'], yas_gercek, res['cinsiyet'])
                    st.markdown(f"**🏥 Tanı:** {oneri['tani']}")
                    st.markdown("**💊 Tedavi Önerileri:**")
                    for o in oneri['tedavi']:
                        st.markdown(f"- {o}")
                    st.markdown(f"**📆 Takip:** {oneri['takip']}")
                    for n in oneri.get('ek', []):
                        st.markdown(f"<div class='warning-box'>📌 {n}</div>", unsafe_allow_html=True)

                    if save_analysis(
                        st.session_state.user_id, tc, name, bdate, gender, phone,
                        res['sinif'], res['sinif_id'], res['cinsiyet'],
                        yas_gercek, res['sinif_probs'], res['cinsiyet_probs'],
                        image_bytes=img_bytes
                    ):
                        st.success("✅ Analiz kaydedildi! Anasayfaya dönmek için sol menüden 'Dashboard'a tıklayabilirsiniz.")


            elif file and not submitted:
                img = Image.open(io.BytesIO(file.read()))
                st.image(img, caption="Yüklenen röntgen", use_column_width=True)

    # ─────────────────────────────────────────────────────────────────────────
    # DETAY SAYFASI
    # ─────────────────────────────────────────────────────────────────────────
    elif st.session_state.page == 'detail':
        p = st.session_state.sel_patient
        if p is None:
            st.session_state.page = 'dashboard'; st.rerun()

        st.button("← Listeye Dön",
                  on_click=lambda: st.session_state.update(page='dashboard'))

        st.title(f"👤 {p['full_name']}")
        st.caption(f"TC: {p['tc_no']} | Yaş: {p.get('gercek_yas', '-')} | Cinsiyet: {p.get('gender', '-')}")

        if role == "İzleyici":
            st.warning("👁️ İzleyici Modu: Düzenleme yapamazsınız.")

        # Görüntü + AI Sonuçları yan yana
        try:
            conn_img = get_conn()
            img_row = conn_img.execute(
                "SELECT image_data FROM analyses WHERE patient_id=? AND image_data IS NOT NULL ORDER BY id DESC LIMIT 1",
                (int(p['id']),)).fetchone()
            conn_img.close()
            has_image = img_row and img_row['image_data']
        except Exception as e:
            st.warning(f"Görüntü yüklenemedi: {e}")
            has_image = False

        col_img, col_res = st.columns([1, 1.4])

        with col_img:
            st.subheader("🩻 Sefalometrik Görüntü")
            if has_image:
                st.image(Image.open(io.BytesIO(img_row['image_data'])),
                         caption="Hasta Sefalometrik Röntgeni", width=340)
            else:
                st.info("Bu analiz için görüntü bulunmuyor.")

        with col_res:
            if p.get('sinif_pred'):
                st.subheader("🤖 AI Tahmin Sonuçları")
                c1, c2, c3 = st.columns(3)
                c1.metric("İskeletsel Sınıf", p['sinif_pred']    or "-")
                c2.metric("Cinsiyet (AI)",    p['cinsiyet_pred'] or "-")
                c3.metric("Yaş (Gerçek)",     f"{p['yas_gercek']} yıl" if p['yas_gercek'] else "-")

                if p['sinif_pred'] and p['yas_gercek']:
                    oneri = klinik_oneri(p['sinif_pred'],
                                         int(p['yas_gercek']),
                                         p['cinsiyet_pred'] or "Erkek")
                    st.markdown(
                        f"<div class='suggestion-box'><b>💡 Sistem Önerisi:</b> {oneri['tani']}<br>"
                        + "<br>".join(f"• {o}" for o in oneri['tedavi']) + "</div>",
                        unsafe_allow_html=True)
                    for n in oneri.get('ek', []):
                        st.info(n)
            else:
                st.info("Bu hasta için henüz AI analizi yapılmamış.")

        st.divider()
        st.subheader("📝 Doktor Notu")
        with st.form("edit_note"):
            note = st.text_area("Not", value=p.get('treatment_note') or "",
                                disabled=(role == "İzleyici"))
            if role != "İzleyici":
                if st.form_submit_button("Notu Kaydet"):
                    conn = get_conn()
                    conn.execute(
                        "UPDATE analyses SET treatment_note=? WHERE patient_id=? AND id=(SELECT MAX(id) FROM analyses WHERE patient_id=?)",
                        (note, p['id'], p['id']))
                    conn.commit(); conn.close()
                    st.success("Not güncellendi!")

        if role not in ("İzleyici", "Hasta"):
            with st.expander("⚠️ Kaydı Sil"):
                if st.button("Hastayı Kalıcı Olarak Sil", type="primary"):
                    delete_record(p['id'])
                    st.success("Hasta silindi.")
                    time.sleep(1)
                    st.session_state.page = 'dashboard'; st.rerun()
