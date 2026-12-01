"""
Dashboard Streamlit - Klasifikasi Tangisan Bayi (Donate a Cry Corpus)
Diekstrak dari notebook ADS (1).ipynb

Jalankan:
    pip install -r requirements.txt
    streamlit run app.py

File yang dibutuhkan di folder yang sama:
    model_tangisan_bayi.joblib   (hasil joblib.dump di notebook)
Jika file model tidak ada, model bisa diunggah lewat sidebar.
"""

import io
import os
import tempfile

import joblib
import librosa
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from scipy.signal import butter, lfilter, sosfiltfilt

# ----------------------------------------------------------------------
# KONFIGURASI (sama persis dengan notebook)
# ----------------------------------------------------------------------
SR = 8000
UKURAN_FRAME = 512
JARAK_FRAME = 256
N_MFCC, HOP = 13, 256
AMBANG_YAKIN = 0.50
MODEL_PATH = "model_tangisan_bayi.joblib"

KELAS_ID = {
    "hungry": "Lapar",
    "tired": "Lelah",
    "discomfort": "Tidak nyaman",
    "belly_pain": "Sakit perut",
    "burping": "Perlu sendawa",
}

FILTER_HIGHPASS = butter(4, 150, btype="highpass", fs=SR, output="sos")

st.set_page_config(page_title="Analisis Tangisan Bayi", page_icon="👶", layout="wide")

# ----------------------------------------------------------------------
# HASIL YANG SUDAH DIHITUNG DI NOTEBOOK (dataset tidak perlu diunggah)
# ----------------------------------------------------------------------
JUMLAH_KELAS = pd.Series(
    {"hungry": 382, "discomfort": 27, "tired": 24, "belly_pain": 16, "burping": 8}
)

DURASI = pd.DataFrame(
    {
        "count": [16, 8, 27, 382, 24],
        "mean": [6.95, 6.90, 6.92, 6.92, 6.91],
        "std": [0.07, 0.19, 0.11, 0.11, 0.13],
        "min": [6.82, 6.54, 6.66, 6.52, 6.52],
        "median": [7.00, 7.00, 6.96, 6.94, 7.00],
        "max": [7.00, 7.00, 7.06, 7.06, 7.00],
    },
    index=["belly_pain", "burping", "discomfort", "hungry", "tired"],
)

UMUR_URUT = ["0–4 minggu", "4–8 minggu", "2–6 bulan", "7–24 bulan", "2–11 tahun"]
TABEL_UMUR = pd.DataFrame(
    {
        "0–4 minggu": [133, 6, 1, 3, 6],
        "4–8 minggu": [42, 3, 2, 1, 7],
        "2–6 bulan": [130, 13, 4, 4, 11],
        "7–24 bulan": [68, 2, 1, 8, 2],
        "2–11 tahun": [9, 0, 0, 0, 1],
    },
    index=["Lapar", "Lelah", "Perlu sendawa", "Sakit perut", "Tidak nyaman"],
)

AKTIF_RINGKASAN = pd.DataFrame(
    {
        "Audio aktif (%)": [41.19, 21.07, 2.74, 24.42, 40.28, 57.41, 100.00],
        "Jeda atau hening (%)": [58.81, 21.07, 0.00, 42.59, 59.72, 75.58, 97.26],
    },
    index=["mean", "std", "min", "25%", "50%", "75%", "max"],
)
AKTIF_PER_KELAS = pd.Series(
    {"belly_pain": 44.52, "burping": 51.31, "discomfort": 45.65, "hungry": 40.55, "tired": 40.67}
)

DTW_RASIO = pd.Series(
    {"belly_pain": 0.999, "burping": 1.049, "discomfort": 1.005, "hungry": 0.975, "tired": 0.979}
)

HASIL_CV = pd.DataFrame(
    [
        ("SVM linear", "tanpa penanganan", 0.772, 0.288, 0.283),
        ("SVM linear", "SMOTE", 0.663, 0.266, 0.256),
        ("SVM poly", "SMOTE", 0.725, 0.264, 0.245),
        ("SVM linear", "class_weight", 0.601, 0.251, 0.228),
        ("SVM rbf", "class_weight", 0.704, 0.198, 0.217),
        ("SVM poly", "class_weight", 0.805, 0.222, 0.212),
        ("SVM rbf", "undersampling + SMOTE", 0.559, 0.219, 0.211),
        ("Random Forest", "undersampling + SMOTE", 0.450, 0.278, 0.204),
        ("Random Forest", "undersampling", 0.574, 0.220, 0.201),
        ("Random Forest", "class_weight", 0.849, 0.200, 0.184),
        ("Random Forest", "tanpa penanganan", 0.849, 0.200, 0.184),
        ("SVM rbf", "tanpa penanganan", 0.849, 0.200, 0.184),
        ("SVM poly", "tanpa penanganan", 0.840, 0.198, 0.183),
        ("Random Forest", "SMOTE", 0.840, 0.198, 0.183),
        ("SVM rbf", "SMOTE", 0.822, 0.194, 0.181),
        ("SVM poly", "undersampling + SMOTE", 0.361, 0.271, 0.174),
        ("SVM poly", "undersampling", 0.447, 0.221, 0.171),
        ("SVM rbf", "undersampling", 0.441, 0.199, 0.168),
        ("SVM linear", "undersampling + SMOTE", 0.308, 0.243, 0.155),
        ("SVM linear", "undersampling", 0.308, 0.225, 0.146),
    ],
    columns=["Model", "Strategi", "Accuracy", "Balanced accuracy", "F1 macro"],
)

LAPORAN_TEST = pd.DataFrame(
    {
        "precision": [0.00, 0.00, 0.00, 0.83, 0.15],
        "recall": [0.00, 0.00, 0.00, 0.40, 0.38],
        "f1-score": [0.00, 0.00, 0.00, 0.54, 0.21],
        "support": [5, 2, 9, 95, 8],
    },
    index=["Sakit perut", "Perlu sendawa", "Tidak nyaman", "Lapar", "Lelah"],
)
METRIK_TEST = {"Accuracy": 0.345, "Balanced accuracy": 0.155, "F1 macro": 0.151}


# ----------------------------------------------------------------------
# FUNGSI AUDIO (disalin dari notebook)
# ----------------------------------------------------------------------
def bersihkan_audio(audio):
    """High-pass 150 Hz -> normalisasi puncak -> pre-emphasis 0,97."""
    audio = sosfiltfilt(FILTER_HIGHPASS, audio)
    audio = audio / (np.max(np.abs(audio)) + 1e-9)
    audio = lfilter([1, -0.97], [1], audio)
    return audio


def deteksi_audio_aktif(audio, ambang=0.15):
    """VAD sederhana berbasis RMS."""
    energi = librosa.feature.rms(y=audio, frame_length=UKURAN_FRAME, hop_length=JARAK_FRAME)[0]
    aktif = energi > ambang * energi.max()
    if aktif.sum() < 5:
        aktif[:] = True
    return aktif


def ekstrak_fitur(audio_mentah):
    """44 fitur: MFCC mean/std, delta std, spectral centroid, ZCR, RMS."""
    a = bersihkan_audio(audio_mentah)
    aktif = deteksi_audio_aktif(a)
    m = librosa.feature.mfcc(y=a, sr=SR, n_mfcc=N_MFCC, n_fft=512, hop_length=HOP)
    d = librosa.feature.delta(m, width=3 if m.shape[1] < 9 else 9)
    cen = librosa.feature.spectral_centroid(y=a, sr=SR, n_fft=512, hop_length=HOP)
    zcr = librosa.feature.zero_crossing_rate(a, frame_length=512, hop_length=HOP)
    rms = librosa.feature.rms(y=a, frame_length=512, hop_length=HOP)
    k = aktif[: m.shape[1]]
    m, d, cen, zcr, rms = [f[:, k] for f in (m, d, cen, zcr, rms)]
    return np.r_[
        m.mean(axis=1), m.std(axis=1), d.std(axis=1),
        cen.mean(), cen.std(), zcr.mean(), rms.mean(), rms.std(),
    ]


def mfcc_cmvn(audio_bersih, aktif):
    """MFCC setelah dipilih frame aktif dan CMVN (seperti extract_mfcc di notebook)."""
    m = librosa.feature.mfcc(y=audio_bersih, sr=SR, n_mfcc=N_MFCC, n_fft=512, hop_length=HOP)
    m = m[:, aktif[: m.shape[1]]]
    return (m - m.mean(axis=1, keepdims=True)) / (m.std(axis=1, keepdims=True) + 1e-8)


def baca_audio_upload(file_unggahan):
    """Baca wav/mp3/ogg/flac dari uploader Streamlit pada sr=8000."""
    data = file_unggahan.getvalue()
    try:
        return librosa.load(io.BytesIO(data), sr=SR)[0]
    except Exception:
        suffix = os.path.splitext(file_unggahan.name)[1] or ".wav"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(data)
            path = tmp.name
        try:
            return librosa.load(path, sr=SR)[0]
        finally:
            os.remove(path)


# ----------------------------------------------------------------------
# MODEL
# ----------------------------------------------------------------------
@st.cache_resource(show_spinner="Memuat model...")
def muat_model(sumber):
    bundel = joblib.load(sumber)
    return bundel["model"] if isinstance(bundel, dict) else bundel


def prediksi_suara(audio, model):
    fitur = ekstrak_fitur(audio).reshape(1, -1)
    if hasattr(model, "predict_proba"):
        pr = model.predict_proba(fitur)[0]
    else:  # SVM tanpa probabilitas -> softmax dari skor keputusan (perkiraan kasar)
        sk = model.decision_function(fitur)[0]
        pr = np.exp(sk - sk.max())
        pr /= pr.sum()
    tabel = pd.Series(pr, index=[KELAS_ID.get(c, c) for c in model.classes_]).sort_values(
        ascending=False
    )
    label = tabel.index[0] if tabel.iloc[0] >= AMBANG_YAKIN else "Tidak yakin"
    return label, tabel


# ----------------------------------------------------------------------
# HALAMAN
# ----------------------------------------------------------------------
def halaman_ringkasan():
    st.title("👶 Analisis & Klasifikasi Tangisan Bayi")
    st.caption("Dataset: Donate a Cry Corpus · Fitur: MFCC · Analisis: DTW · Model: SVM & Random Forest")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total rekaman", "457")
    c2.metric("Jumlah kelas", "5")
    c3.metric("Rata-rata audio aktif", "41,19%")
    c4.metric("Baseline 'tebak hungry'", "83,6%")

    st.subheader("Tujuan")
    st.markdown(
        "- Menganalisis pola suara tangisan bayi pada lima kategori: *hungry, tired, burping, belly pain, discomfort*.\n"
        "- Mencoba mengelompokkan jenis tangisan dengan beberapa algoritma machine learning."
    )

    st.subheader("Alur analisis")
    st.markdown(
        "1. **Eksplorasi data**: distribusi kelas, durasi, umur bayi.\n"
        "2. **Preprocessing**: high-pass filter 150 Hz, normalisasi puncak, pre-emphasis 0,97, "
        "dan VAD berbasis RMS (ambang 15%).\n"
        "3. **Ekstraksi fitur**: MFCC 13 koefisien (+ delta, spectral centroid, ZCR, RMS) → 44 fitur per rekaman.\n"
        "4. **Analisis DTW**: matriks jarak 457×457 pada deret MFCC.\n"
        "5. **Pemodelan**: SVM (linear/rbf/poly) dan Random Forest dengan 5 strategi penanganan ketidakseimbangan kelas, "
        "validasi `StratifiedGroupKFold` agar rekaman dari perangkat yang sama tidak bocor ke data uji."
    )

    st.subheader("Kesimpulan")
    st.warning(
        "Kelima kategori tangisan masih **sulit dibedakan**. Rasio jarak DTW dalam-kelas vs antar-kelas "
        "rata-rata ≈ 1,001 (tidak ada pemisahan), dan model terpilih (SVM rbf + undersampling) hanya mencapai "
        "accuracy 0,345 / balanced accuracy 0,155 pada data uji. Model perlu dikembangkan lebih lanjut."
    )


def halaman_eksplorasi():
    st.header("📊 Eksplorasi Data")

    st.subheader("Distribusi kelas")
    tabel = pd.DataFrame(
        {"jumlah": JUMLAH_KELAS, "persen": (JUMLAH_KELAS / JUMLAH_KELAS.sum() * 100).round(1)}
    )
    col1, col2 = st.columns([1, 2])
    col1.dataframe(tabel)
    fig, ax = plt.subplots(figsize=(6, 3.2))
    bars = ax.bar(JUMLAH_KELAS.index, JUMLAH_KELAS.values, color=plt.cm.Set2.colors[:5])
    for b, v in zip(bars, JUMLAH_KELAS.values):
        ax.text(b.get_x() + b.get_width() / 2, v + 4, str(v), ha="center")
    ax.set_ylabel("jumlah file")
    ax.set_title("Jumlah rekaman per kelas")
    col2.pyplot(fig)
    st.info(f"Baseline 'tebak hungry terus' = {JUMLAH_KELAS.max() / JUMLAH_KELAS.sum():.1%} akurasi.")

    st.subheader("Umur bayi")
    total_umur = TABEL_UMUR.sum().reindex(UMUR_URUT)
    col1, col2 = st.columns([2, 3])
    fig, ax = plt.subplots(figsize=(5, 3))
    ax.barh(total_umur.index[::-1], total_umur.values[::-1], color="#4c72b0")
    for i, v in enumerate(total_umur.values[::-1]):
        ax.text(v + 2, i, str(v), va="center")
    ax.set_xlabel("Jumlah rekaman")
    col1.pyplot(fig)
    col2.markdown("**Jumlah rekaman per kelas dan umur**")
    col2.dataframe(TABEL_UMUR)

    st.subheader("Durasi audio (detik) per kelas")
    st.dataframe(DURASI)
    st.caption("Semua rekaman memiliki sample rate 8000 Hz dan berdurasi ± 7 detik; tidak ada file gagal dibaca.")


def halaman_preprocessing():
    st.header("🎛️ Preprocessing & MFCC")
    st.markdown(
        "Sekitar separuh durasi rekaman berupa hening atau noise. Preprocessing: **high-pass 150 Hz**, "
        "**normalisasi puncak**, **pre-emphasis 0,97**, lalu **VAD** (frame dengan RMS < 15% dari RMS maksimum diabaikan)."
    )

    st.subheader("Proporsi audio aktif di seluruh dataset")
    col1, col2 = st.columns(2)
    col1.dataframe(AKTIF_RINGKASAN)
    fig, ax = plt.subplots(figsize=(5, 3))
    ax.bar(AKTIF_PER_KELAS.index, AKTIF_PER_KELAS.values, color="#2a9d8f")
    ax.set_ylabel("Audio aktif rata-rata (%)")
    ax.tick_params(axis="x", rotation=25)
    col2.pyplot(fig)

    st.subheader("Coba pada rekaman Anda")
    f = st.file_uploader("Unggah audio (wav/mp3/ogg/flac)", type=["wav", "mp3", "ogg", "flac"], key="prep")
    if f is None:
        st.caption("Unggah file untuk melihat sebelum/sesudah preprocessing dan MFCC-nya.")
        return

    audio = baca_audio_upload(f)
    bersih = bersihkan_audio(audio)
    aktif = deteksi_audio_aktif(bersih)
    st.audio(f.getvalue())
    st.write(f"Durasi: **{len(audio) / SR:.2f} detik** · Audio aktif: **{aktif.mean() * 100:.1f}%**")

    t_asli = np.arange(len(audio)) / SR
    t_frame = librosa.frames_to_time(np.arange(len(aktif)), sr=SR, hop_length=JARAK_FRAME)
    fig, ax = plt.subplots(1, 2, figsize=(12, 3))
    ax[0].plot(t_asli, audio, lw=0.5)
    ax[0].set_title("Audio asli")
    ax[1].plot(np.arange(len(bersih)) / SR, bersih, lw=0.5)
    ax[1].fill_between(t_frame, -1, 1, where=aktif, color="green", alpha=0.2)
    ax[1].set_title("Setelah preprocessing (hijau = frame aktif)")
    for a in ax:
        a.set_xlabel("Waktu (detik)")
        a.set_ylabel("Amplitudo")
    plt.tight_layout()
    st.pyplot(fig)

    mentah = librosa.feature.mfcc(y=audio, sr=SR, n_mfcc=N_MFCC, n_fft=512, hop_length=HOP)
    cmvn = mfcc_cmvn(bersih, aktif)
    fig, ax = plt.subplots(1, 2, figsize=(12, 3.2))
    im0 = ax[0].imshow(mentah, aspect="auto", cmap="magma")
    ax[0].set_title("MFCC mentah")
    im1 = ax[1].imshow(cmvn, aspect="auto", cmap="coolwarm", vmin=-3, vmax=3)
    ax[1].set_title("Setelah frame aktif + CMVN")
    for a in ax:
        a.set_xlabel("Frame")
        a.set_ylabel("Koefisien ke-")
    fig.colorbar(im0, ax=ax[0])
    fig.colorbar(im1, ax=ax[1])
    plt.tight_layout()
    st.pyplot(fig)


def halaman_dtw():
    st.header("📐 Analisis Jarak DTW")
    st.markdown(
        "Matriks jarak DTW (window = 40 frame) dihitung pada deret MFCC ternormalisasi semua rekaman. "
        "Rasio = **jarak rata-rata dalam kelas ÷ jarak rata-rata ke kelas lain**. "
        "Nilai < 1 berarti kelas relatif terpisah; ≈ 1 berarti tidak ada pemisahan."
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Ukuran matriks", "457 × 457")
    c2.metric("Jumlah pasangan", "104.196")
    c3.metric("Jarak rata-rata / median", "46,2 / 47,1")
    c4.metric("Rata-rata rasio", f"{DTW_RASIO.mean():.3f}")

    warna = ["#2a9d8f" if v < 0.95 else "#e9c46a" if v < 1.0 else "#e76f51" for v in DTW_RASIO.values]
    fig, ax = plt.subplots(figsize=(8, 4))
    bars = ax.bar(DTW_RASIO.index, DTW_RASIO.values, color=warna, edgecolor="black")
    ax.axhline(1.0, color="red", ls="--", label="rasio = 1 (tidak ada pemisahan)")
    ax.axhline(DTW_RASIO.mean(), color="gray", ls=":", label=f"rata-rata = {DTW_RASIO.mean():.3f}")
    for b, v in zip(bars, DTW_RASIO.values):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.3f}", ha="center")
    ax.set_ylim(0, 1.25)
    ax.set_ylabel("Rasio dalam / antar kelas")
    ax.legend(loc="lower right", fontsize=8)
    st.pyplot(fig)

    st.dataframe(DTW_RASIO.rename("rasio").to_frame().round(3))
    st.warning(
        "Seluruh rasio mendekati 1 (rata-rata ≈ 1,001): jarak dalam kelas hampir sama dengan jarak antar kelas, "
        "sehingga data kurang cocok untuk clustering berbasis DTW."
    )


def halaman_evaluasi():
    st.header("🧪 Evaluasi Model")

    st.subheader("Perbandingan model & strategi (CV pada data train)")
    st.caption(
        "Split: 338 train / 119 test (StratifiedGroupKFold, 221 grup perangkat). "
        "Pembanding 'tebak hungry terus': accuracy 0,836, balanced accuracy 0,200."
    )
    metrik = st.radio("Metrik heatmap", ["F1 macro", "Balanced accuracy", "Accuracy"], horizontal=True)
    pv = HASIL_CV.pivot(index="Model", columns="Strategi", values=metrik)
    urut_strategi = ["tanpa penanganan", "class_weight", "SMOTE", "undersampling", "undersampling + SMOTE"]
    pv = pv.reindex(columns=urut_strategi)
    fig, ax = plt.subplots(figsize=(9, 3.2))
    im = ax.imshow(pv.values, cmap="YlGnBu", vmin=0, vmax=max(0.5, np.nanmax(pv.values)))
    ax.set_xticks(range(len(pv.columns)))
    ax.set_xticklabels(pv.columns, rotation=25, ha="right")
    ax.set_yticks(range(len(pv.index)))
    ax.set_yticklabels(pv.index)
    for i in range(pv.shape[0]):
        for j in range(pv.shape[1]):
            ax.text(j, i, f"{pv.values[i, j]:.2f}", ha="center", va="center", fontsize=9)
    fig.colorbar(im, ax=ax)
    ax.set_title(f"{metrik} (CV di data train)")
    plt.tight_layout()
    st.pyplot(fig)

    with st.expander("Tabel lengkap (urut F1 macro)"):
        st.dataframe(HASIL_CV.sort_values("F1 macro", ascending=False).reset_index(drop=True))

    st.subheader("Model terpilih di data test: SVM rbf + undersampling")
    st.caption("Undersampling kelas hungry ke 20 sampel pada data latih.")
    c1, c2, c3 = st.columns(3)
    for col, (k, v) in zip((c1, c2, c3), METRIK_TEST.items()):
        col.metric(k, f"{v:.3f}")
    st.markdown("**Classification report (119 rekaman uji)**")
    st.dataframe(LAPORAN_TEST)
    st.error(
        "Model terpilih gagal mengenali 3 dari 5 kelas (recall 0 untuk sakit perut, perlu sendawa, tidak nyaman). "
        "Hasil ini menunjukkan fitur yang dipakai belum cukup membedakan jenis tangisan."
    )


def halaman_prediksi(model):
    st.header("🔊 Prediksi Suara Baru")
    if model is None:
        st.error(
            f"Model tidak ditemukan. Letakkan `{MODEL_PATH}` di folder aplikasi atau unggah lewat sidebar."
        )
        return

    st.caption(
        f"Peluang dihitung dari skor keputusan SVM (softmax, perkiraan kasar). "
        f"Jika peluang tertinggi < {AMBANG_YAKIN:.2f}, hasil ditampilkan sebagai 'Tidak yakin'."
    )
    f = st.file_uploader("Unggah rekaman tangisan bayi", type=["wav", "mp3", "ogg", "flac"], key="pred")
    if f is None:
        return

    st.audio(f.getvalue())
    try:
        audio = baca_audio_upload(f)
        if len(audio) < SR // 2:
            st.warning("Rekaman terlalu pendek (< 0,5 detik) untuk dianalisis.")
            return
        with st.spinner("Menganalisis..."):
            label, tabel = prediksi_suara(audio, model)
    except Exception as e:
        st.error(f"Gagal memproses audio: {e}")
        return

    c1, c2 = st.columns([1, 2])
    c1.metric("Prediksi", label)
    c1.metric("Peluang tertinggi", f"{tabel.iloc[0]:.2f}")
    fig, ax = plt.subplots(figsize=(6, 3))
    ax.barh(tabel.index[::-1], tabel.values[::-1], color="#4c72b0")
    ax.set_xlim(0, 1)
    ax.set_xlabel("Peluang")
    c2.pyplot(fig)
    st.warning(
        "Model ini bersifat eksperimen (balanced accuracy uji ≈ 0,155) dan **bukan alat diagnosis**. "
        "Jangan dijadikan dasar keputusan medis."
    )


# ----------------------------------------------------------------------
# MAIN
# ----------------------------------------------------------------------
def main():
    st.sidebar.title("Menu")
    halaman = st.sidebar.radio(
        "Pilih halaman",
        ["Ringkasan", "Eksplorasi Data", "Preprocessing & MFCC", "Analisis DTW",
         "Evaluasi Model", "Prediksi Suara"],
    )

    model = None
    if os.path.exists(MODEL_PATH):
        model = muat_model(MODEL_PATH)
    else:
        up = st.sidebar.file_uploader("Unggah model (.joblib)", type=["joblib"])
        if up is not None:
            model = muat_model(io.BytesIO(up.getvalue()))
    if model is not None:
        st.sidebar.success("Model dimuat")

    if halaman == "Ringkasan":
        halaman_ringkasan()
    elif halaman == "Eksplorasi Data":
        halaman_eksplorasi()
    elif halaman == "Preprocessing & MFCC":
        halaman_preprocessing()
    elif halaman == "Analisis DTW":
        halaman_dtw()
    elif halaman == "Evaluasi Model":
        halaman_evaluasi()
    else:
        halaman_prediksi(model)


main()
