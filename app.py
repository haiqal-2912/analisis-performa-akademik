"""
app.py
======
Aplikasi Web Interaktif Streamlit untuk Proyek Akhir Aljabar Matriks (Prodi TI PCR).
Tema: Proyek 3 — Aplikasi Analisis Performa Akademik Mahasiswa.

Jalankan dengan:
    streamlit run app.py
"""

from __future__ import annotations

import os
from typing import List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from src.matrix_core import (
    compute_covariance_and_pca,
    compute_descriptive_stats,
    compute_final_scores,
    determinant_manual,
    solve_weighting_spl,
    vector_space_analysis,
)

# -----------------------------------------------------------------------------
# KONFIGURASI HALAMAN & CUSTOM CSS
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Analisis Performa Akademik — Aljabar Matriks",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    /* Container spacing */
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2.5rem;
    }

    /* Hero Banner */
    .hero-card {
        background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 58%, #0284c7 100%);
        padding: 1.75rem 2rem;
        border-radius: 16px;
        color: #ffffff;
        margin-bottom: 1.25rem;
        box-shadow: 0 10px 25px rgba(15, 23, 42, 0.14);
    }
    .hero-title {
        font-size: 1.85rem;
        font-weight: 800;
        margin: 0 0 0.35rem 0;
        letter-spacing: -0.02em;
        color: #ffffff;
    }
    .hero-sub {
        font-size: 0.96rem;
        color: #e0f2fe;
        margin: 0 0 0.9rem 0;
    }
    .badge-row {
        display: flex;
        flex-wrap: wrap;
        gap: 0.5rem;
    }
    .hero-badge {
        background: rgba(255, 255, 255, 0.15);
        border: 1px solid rgba(255, 255, 255, 0.25);
        color: #f8fafc;
        padding: 0.28rem 0.75rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        backdrop-filter: blur(4px);
    }

    /* Role Pills (Core Engine vs Modul Eksplorasi) */
    .role-core {
        display: inline-block;
        background: #dbeafe;
        color: #1d4ed8;
        border: 1px solid #93c5fd;
        padding: 0.2rem 0.7rem;
        border-radius: 999px;
        font-size: 0.76rem;
        font-weight: 700;
        letter-spacing: 0.03em;
        margin-bottom: 0.4rem;
    }
    .role-explore {
        display: inline-block;
        background: #fef3c7;
        color: #b45309;
        border: 1px solid #fcd34d;
        padding: 0.2rem 0.7rem;
        border-radius: 999px;
        font-size: 0.76rem;
        font-weight: 700;
        letter-spacing: 0.03em;
        margin-bottom: 0.4rem;
    }
    .role-valid {
        display: inline-block;
        background: #dcfce7;
        color: #15803d;
        border: 1px solid #86efac;
        padding: 0.2rem 0.7rem;
        border-radius: 999px;
        font-size: 0.76rem;
        font-weight: 700;
        letter-spacing: 0.03em;
        margin-bottom: 0.4rem;
    }

    /* Metric cards */
    div[data-testid="stMetric"] {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-top: 4px solid #2563eb;
        border-radius: 12px;
        padding: 0.9rem 1.1rem;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.05);
    }
    div[data-testid="stMetricLabel"] {
        font-weight: 600;
        color: #475569;
    }
    div[data-testid="stMetricValue"] {
        font-weight: 800;
        color: #0f172a;
    }

    /* Tabs styling */
    button[data-baseweb="tab"] {
        font-weight: 600;
        border-radius: 8px 8px 0 0;
        padding: 0.55rem 1rem;
    }

    /* Section card */
    .info-box {
        background: #ffffff;
        border-left: 4px solid #0284c7;
        border-radius: 8px;
        padding: 0.85rem 1.1rem;
        box-shadow: 0 1px 4px rgba(15, 23, 42, 0.05);
        margin-bottom: 1rem;
        color: #334155;
        font-size: 0.92rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# Set gaya matplotlib agar bersih & modern
plt.rcParams.update(
    {
        "axes.edgecolor": "#cbd5e1",
        "axes.linewidth": 0.9,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "xtick.color": "#334155",
        "ytick.color": "#334155",
        "figure.facecolor": "#ffffff",
        "axes.facecolor": "#ffffff",
    }
)

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CSV = os.path.join(ROOT_DIR, "data", "nilai_mahasiswa.csv")
REQUIRED_COLS = ["ID_Mahasiswa", "Tugas", "Kuis", "UTS", "UAS"]
COMP_COLS = ["Tugas", "Kuis", "UTS", "UAS"]


def style_axes(ax: plt.Axes) -> None:
    """Menghilangkan garis tepi atas & kanan grafik agar tampil bersih."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def score_to_grade(score: float) -> str:
    if score >= 85:
        return "A"
    if score >= 80:
        return "AB"
    if score >= 75:
        return "B"
    if score >= 70:
        return "BC"
    if score >= 60:
        return "C"
    if score >= 50:
        return "D"
    return "E"


def grade_color(score: float) -> str:
    if score >= 80:
        return "#10b981"  # Emerald
    if score >= 70:
        return "#2563eb"  # Blue
    if score >= 60:
        return "#f59e0b"  # Amber
    return "#ef4444"  # Red


@st.cache_data
def load_default_data() -> pd.DataFrame:
    return pd.read_csv(DEFAULT_CSV)


def format_matrix_df(
    mat: List[List[float]], col_names: List[str], row_names: List[str] | None = None
) -> pd.DataFrame:
    df_out = pd.DataFrame(mat, columns=col_names)
    if row_names is not None:
        df_out.index = row_names
    return df_out


# -----------------------------------------------------------------------------
# HERO HEADER UTAMA
# -----------------------------------------------------------------------------
st.markdown(
    """
    <div class="hero-card">
        <div class="hero-title">📊 Analisis Performa Akademik Mahasiswa</div>
        <div class="hero-sub">
            Proyek Akhir Mata Kuliah Aljabar Matriks (2 SKS) — Program Studi Teknologi Informasi, Politeknik Caltex Riau
        </div>
        <div class="badge-row">
            <span class="hero-badge">🎓 Proyek 3 — Data Science &amp; PCA</span>
            <span class="hero-badge">⚙️ 3 Algoritma Manual: matmul • det • Gauss-Jordan</span>
            <span class="hero-badge">📐 7 Materi Kuliah Terverifikasi</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# -----------------------------------------------------------------------------
# SIDEBAR: SUMBER DATA & BOBOT AKTIF
# -----------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### ⚙️ Pengaturan Dataset")
    data_mode = st.radio(
        "Sumber Data Nilai:",
        ["Dataset Default (10 Mahasiswa)", "Unggah File CSV"],
        index=0,
    )

    if data_mode == "Unggah File CSV":
        uploaded = st.file_uploader(
            "Unggah CSV (kolom: ID_Mahasiswa, Tugas, Kuis, UTS, UAS)", type=["csv"]
        )
        if uploaded is not None:
            try:
                raw_df = pd.read_csv(uploaded)
                missing = [c for c in REQUIRED_COLS if c not in raw_df.columns]
                if missing:
                    st.error(
                        f"Kolom wajib tidak ditemukan: {missing}. Kembali ke dataset default."
                    )
                    raw_df = load_default_data()
                else:
                    raw_df = raw_df[REQUIRED_COLS].copy()
                    st.success(f"✅ Berhasil memuat {len(raw_df)} data mahasiswa.")
            except Exception as exc:
                st.error(f"Gagal membaca CSV: {exc}. Kembali ke dataset default.")
                raw_df = load_default_data()
        else:
            st.info("Belum ada file diunggah. Menampilkan dataset default.")
            raw_df = load_default_data()
    else:
        raw_df = load_default_data()

    st.download_button(
        label="⬇️ Unduh Dataset Contoh (CSV)",
        data=load_default_data().to_csv(index=False).encode("utf-8"),
        file_name="nilai_mahasiswa.csv",
        mime="text/csv",
        width="stretch",
    )

    st.divider()
    st.markdown("### ⚖️ Bobot Nilai Akhir Aktif")
    st.caption("Digunakan pada Transformasi Linier $\\mathbf{y} = X\\mathbf{w}$.")

    if "active_weights" not in st.session_state:
        st.session_state.active_weights = [0.20, 0.15, 0.30, 0.35]

    col_w1, col_w2 = st.columns(2)
    w_tugas = col_w1.number_input("Tugas (w1)", 0.0, 1.0, float(st.session_state.active_weights[0]), 0.05)
    w_kuis = col_w2.number_input("Kuis (w2)", 0.0, 1.0, float(st.session_state.active_weights[1]), 0.05)
    w_uts = col_w1.number_input("UTS (w3)", 0.0, 1.0, float(st.session_state.active_weights[2]), 0.05)
    w_uas = col_w2.number_input("UAS (w4)", 0.0, 1.0, float(st.session_state.active_weights[3]), 0.05)

    active_w = [w_tugas, w_kuis, w_uts, w_uas]
    sum_active_w = sum(active_w)
    if abs(sum_active_w - 1.0) <= 1e-4:
        st.success(f"✅ Total bobot = {sum_active_w:.2f} (Valid)")
    else:
        st.warning(f"⚠️ Total bobot = {sum_active_w:.2f} (Disarankan = 1.00)")

    st.divider()
    st.markdown(
        """
        <div class="info-box">
            <strong>Kejujuran Matematis</strong><br>
            • <b>Core Engine:</b> Dasar Matriks, OBE, SPL, Eigen/PCA, Transformasi Linier.<br>
            • <b>Modul Eksplorasi:</b> Determinan &amp; Ruang Vektor.
        </div>
        """,
        unsafe_allow_html=True,
    )

# -----------------------------------------------------------------------------
# EDITOR DATA INTERAKTIF RINGKAS
# -----------------------------------------------------------------------------
with st.expander("📝 Edit Data Nilai Secara Langsung (Skala 0–100, ID Anonim)", expanded=False):
    st.caption(
        "Ubah angka di bawah ini untuk langsung melihat efek perubahan pada matriks, nilai akhir, dan grafik PCA."
    )
    edited_df = st.data_editor(
        raw_df,
        num_rows="dynamic",
        width="stretch",
        column_config={
            "ID_Mahasiswa": st.column_config.TextColumn("ID Mahasiswa", required=True),
            "Tugas": st.column_config.NumberColumn("Tugas", min_value=0.0, max_value=100.0, step=1.0),
            "Kuis": st.column_config.NumberColumn("Kuis", min_value=0.0, max_value=100.0, step=1.0),
            "UTS": st.column_config.NumberColumn("UTS", min_value=0.0, max_value=100.0, step=1.0),
            "UAS": st.column_config.NumberColumn("UAS", min_value=0.0, max_value=100.0, step=1.0),
        },
        key="editor_nilai",
    )

df = edited_df.dropna(subset=COMP_COLS).copy()
if len(df) < 2:
    st.error("Minimal diperlukan 2 baris data mahasiswa yang lengkap.")
    st.stop()

student_ids = df["ID_Mahasiswa"].astype(str).tolist()
X_matrix: List[List[float]] = df[COMP_COLS].astype(float).values.tolist()

# Hitung statistik deskriptif & nilai akhir (menggunakan fungsi manual)
desc = compute_descriptive_stats(X_matrix)
final_scores = compute_final_scores(X_matrix, active_w)

# -----------------------------------------------------------------------------
# TAB UTAMA (5 TAB TERSTRUKTUR)
# -----------------------------------------------------------------------------
tab1, tab2, tab3, tab4, = st.tabs(
    [
        "📊 Dasar Matriks & Nilai Akhir",
        "⚖️ SPL & OBE Pembobotan",
        "🎯 Kovarians, Eigen & PCA",
        "📐 Eksplorasi (Det & Vektor)",
    ]
)

# =============================================================================
# TAB 1: DASAR MATRIKS & NILAI AKHIR (CORE ENGINE)
# =============================================================================
with tab1:
    st.markdown('<span class="role-core">CORE ENGINE • MATERI 1 & 7</span>', unsafe_allow_html=True)
    st.subheader("Dasar Matriks & Transformasi Pembobotan ($\\mathbb{R}^4 \\to \\mathbb{R}^1$)")
    m_rows, n_cols = desc["ordo"]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Ordo Matriks Nilai X", f"{m_rows} × {n_cols}")
    c2.metric("Rata-rata Kelas", f"{np.mean(final_scores):.2f}")
    best_idx = int(np.argmax(final_scores))
    worst_idx = int(np.argmin(final_scores))
    c3.metric("Performa Tertinggi", f"{student_ids[best_idx]}", f"{final_scores[best_idx]:.2f}")
    c4.metric("Perlu Perhatian", f"{student_ids[worst_idx]}", f"{final_scores[worst_idx]:.2f}", delta_color="inverse")

    st.markdown("")
    col_left, col_right = st.columns([1.25, 1])

    result_df = df.copy()
    result_df["Rata2_Komp"] = [round(v, 2) for v in desc["mean_per_student"]]
    result_df["Nilai_Akhir"] = [round(v, 2) for v in final_scores]
    result_df["Grade"] = [score_to_grade(v) for v in final_scores]
    result_df["Peringkat"] = result_df["Nilai_Akhir"].rank(ascending=False, method="min").astype(int)
    sorted_df = result_df.sort_values("Peringkat")

    with col_left:
        st.markdown("#### Peringkat & Hasil Transformasi Nilai Akhir ($\\mathbf{y} = X\\mathbf{w}$)")
        st.dataframe(sorted_df, width="stretch", hide_index=True)

    with col_right:
        st.markdown("#### Rata-rata Per Komponen ($\\frac{1}{m} X^T \\mathbf{1}_m$)")
        fig_bar, ax_bar = plt.subplots(figsize=(5.5, 3.6), dpi=130)
        colors = ["#2563eb", "#0ea5e9", "#f59e0b", "#ef4444"]
        bars = ax_bar.bar(COMP_COLS, desc["mean_per_component"], color=colors, width=0.55, zorder=3)
        style_axes(ax_bar)
        ax_bar.set_ylim(0, 108)
        ax_bar.set_ylabel("Rata-rata Nilai")
        ax_bar.set_title("Perbandingan Rata-rata Komponen Penilaian")
        ax_bar.grid(axis="y", linestyle="--", alpha=0.35, zorder=0)
        for bar, val in zip(bars, desc["mean_per_component"]):
            ax_bar.text(
                bar.get_x() + bar.get_width() / 2,
                val + 2.0,
                f"{val:.2f}",
                ha="center",
                fontsize=9.5,
                fontweight="bold",
                color="#0f172a",
            )
        fig_bar.tight_layout()
        st.pyplot(fig_bar)
        plt.close(fig_bar)

    st.markdown("#### Visualisasi Sebaran Nilai Akhir Mahasiswa")
    fig_rank, ax_rank = plt.subplots(figsize=(9.5, max(3.2, 0.36 * len(sorted_df))), dpi=130)
    plot_rank = sorted_df.iloc[::-1]
    bar_colors = [grade_color(v) for v in plot_rank["Nilai_Akhir"]]
    hbars = ax_rank.barh(plot_rank["ID_Mahasiswa"], plot_rank["Nilai_Akhir"], color=bar_colors, height=0.62, zorder=3)
    style_axes(ax_rank)
    ax_rank.set_xlim(0, 108)
    ax_rank.set_xlabel("Nilai Akhir (Skala 0–100)")
    ax_rank.set_title("Peringkat Nilai Akhir Mahasiswa (Hijau ≥ 80 • Biru ≥ 70 • Kuning ≥ 60 • Merah < 60)")
    ax_rank.axvline(np.mean(final_scores), color="#0f172a", linestyle="--", linewidth=1.2, label=f"Rata-rata ({np.mean(final_scores):.2f})")
    ax_rank.grid(axis="x", linestyle="--", alpha=0.35, zorder=0)
    for bar, val, gr in zip(hbars, plot_rank["Nilai_Akhir"], plot_rank["Grade"]):
        ax_rank.text(val + 1.2, bar.get_y() + bar.get_height() / 2, f"{val:.2f} ({gr})", va="center", fontsize=8.8, fontweight="bold", color="#0f172a")
    ax_rank.legend(loc="lower right", frameon=True)
    fig_rank.tight_layout()
    st.pyplot(fig_rank)
    plt.close(fig_rank)

    with st.expander("🔍 Lihat Matriks Transpose $X^T$ (Dihitung via `transpose_manual`)"):
        st.latex(r"(X^T)_{j,i} = X_{i,j}, \quad \text{ordo } X^T = " + f"{n_cols} \\times {m_rows}")
        st.dataframe(
            format_matrix_df(desc["X_transpose"], col_names=student_ids, row_names=COMP_COLS).round(2),
            width="stretch",
        )

# =============================================================================
# TAB 2: SPL & OBE PEMBOBOTAN (CORE ENGINE)
# =============================================================================
with tab2:
    st.markdown('<span class="role-core">CORE ENGINE • MATERI 3 & 4</span>', unsafe_allow_html=True)
    st.subheader("Sistem Persamaan Linier ($A\\mathbf{w} = \\mathbf{b}$) & OBE Gauss-Jordan Manual")
    st.markdown(
        '<div class="info-box">'
        "Menentukan vektor bobot penilaian <b>w = [w₁, w₂, ...]ᵀ</b> dari skenario target nilai akhir "
        "menggunakan algoritma <b>Eliminasi Gauss-Jordan manual (<code>gauss_jordan_manual</code>)</b> "
        "serta uji nonsingularitas <b>(<code>determinant_manual</code>)</b>."
        "</div>",
        unsafe_allow_html=True,
    )

    preset = st.selectbox(
        "Pilih Skenario Uji SPL (Demo & Pengujian Kasus Batas):",
        [
            "1. Kasus Normal 4×4 — Solusi Tunggal Valid (w = [0.20, 0.15, 0.30, 0.35])",
            "2. Validasi Hitung Tangan 2×2 — Solusi Tunggal Valid (w = [0.40, 0.60])",
            "3. Kasus Batas (Edge Case) — Singular det(A) = 0, Tidak Ada Solusi",
            "4. Kasus Batas (Edge Case) — Singular det(A) = 0, Tak Hingga Banyak Solusi",
            "5. Kasus Uji Kelayakan — Solusi Tunggal tetapi Bobot Tidak Layak (w_i < 0)",
        ],
    )

    if preset.startswith("1."):
        default_A = [X_matrix[0], X_matrix[2], X_matrix[5], X_matrix[8]] if len(X_matrix) >= 9 else [
            [92, 88, 90, 94],
            [90, 86, 72, 70],
            [68, 70, 86, 88],
            [62, 60, 64, 60],
        ]
        default_b = compute_final_scores(default_A, [0.20, 0.15, 0.30, 0.35])
        col_labels = COMP_COLS
    elif preset.startswith("2."):
        default_A = [[80.0, 90.0], [90.0, 70.0]]
        default_b = [86.0, 78.0]
        col_labels = ["Tugas (w1)", "UTS (w2)"]
    elif preset.startswith("3."):
        default_A = [[80.0, 90.0], [40.0, 45.0]]
        default_b = [86.0, 50.0]
        col_labels = ["Tugas (w1)", "UTS (w2)"]
    elif preset.startswith("4."):
        default_A = [[80.0, 90.0], [40.0, 45.0]]
        default_b = [86.0, 43.0]
        col_labels = ["Tugas (w1)", "UTS (w2)"]
    else:
        default_A = [[80.0, 90.0], [90.0, 70.0]]
        default_b = [95.0, 60.0]
        col_labels = ["Tugas (w1)", "UTS (w2)"]

    n_spl = len(col_labels)
    spl_input_df = pd.DataFrame(default_A, columns=col_labels)
    spl_input_df["Target_Nilai (b)"] = [round(v, 4) for v in default_b]
    spl_input_df.index = [f"Skenario {i + 1}" for i in range(n_spl)]

    st.markdown("#### Edit Matriks Koefisien $A$ dan Vektor Target $\\mathbf{b}$")
    edited_spl = st.data_editor(spl_input_df, width="stretch", key=f"spl_editor_{preset[:2]}")

    A_in = edited_spl[col_labels].astype(float).values.tolist()
    b_in = edited_spl["Target_Nilai (b)"].astype(float).tolist()

    spl_res = solve_weighting_spl(A_in, b_in)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Determinan det(A)", f"{spl_res['determinant']:.2f}")
    m2.metric("Status Matriks A", "Singular" if spl_res["is_singular"] else "Non-Singular")
    m3.metric("Rank(A) vs Rank([A|b])", f"{spl_res['rank_A']} vs {spl_res['rank_aug']}")
    status_map = {
        "solusi_tunggal": "Solusi Tunggal",
        "tak_hingga": "Tak Hingga Solusi",
        "tidak_ada_solusi": "Tidak Ada Solusi",
    }
    m4.metric("Jenis Solusi SPL", status_map[spl_res["status"]])

    st.markdown("")
    if spl_res["status"] == "solusi_tunggal" and spl_res["solution"] is not None:
        w_sol = spl_res["solution"]
        st.markdown("#### Solusi Bobot Komponen ($\\mathbf{w}$)")
        sol_df = pd.DataFrame({"Komponen": col_labels, "Bobot (w_i)": [round(v, 6) for v in w_sol]})
        st.dataframe(sol_df, width="stretch", hide_index=True)

        c_chk1, c_chk2 = st.columns(2)
        if spl_res["is_non_negative"]:
            c_chk1.success("✅ Syarat $w_i \\ge 0$ terpenuhi (tidak ada bobot negatif).")
        else:
            c_chk1.error("❌ Syarat $w_i \\ge 0$ TIDAK terpenuhi (terdapat bobot negatif).")

        if spl_res["is_sum_one"]:
            c_chk2.success(f"✅ Syarat $\\sum w_i = 1$ terpenuhi ($\\sum w_i = {spl_res['sum_w']:.4f}$).")
        else:
            c_chk2.error(f"❌ Syarat $\\sum w_i = 1$ TIDAK terpenuhi ($\\sum w_i = {spl_res['sum_w']:.4f}$).")

        if spl_res["is_valid_weight"] and n_spl == 4:
            if st.button("🚀 Terapkan Bobot Ini ke Perhitungan Nilai Akhir (Tab 1)", type="primary"):
                st.session_state.active_weights = [round(v, 4) for v in w_sol]
                st.rerun()
    elif spl_res["status"] == "tidak_ada_solusi":
        st.error(
            "**Tidak Ada Solusi (Sistem Inkonsisten):** Karena $\\det(A) = 0$ dan $\\text{rank}(A) < \\text{rank}([A|\\mathbf{b}])$, "
            "terdapat baris kontradiksi $[0\\;\\dots\\;0 \\mid c]$ dengan $c \\neq 0$. Target nilai saling bertentangan secara linier."
        )
    else:
        st.warning(
            "**Tak Hingga Banyak Solusi:** Karena $\\det(A) = 0$ dan $\\text{rank}(A) = \\text{rank}([A|\\mathbf{b}]) < n$, "
            "skenario persamaan saling bergantung linier (ada variabel bebas), sehingga bobot tidak dapat ditentukan secara tunggal."
        )

    st.markdown("#### Matriks Eselon Baris Tereduksi (RREF) Akhir")
    aug_cols = col_labels + ["b"]
    st.dataframe(
        format_matrix_df(spl_res["rref"], col_names=aug_cols, row_names=[f"B{i+1}" for i in range(n_spl)]).round(4),
        width="stretch",
    )

    with st.expander(f"🪜 Lihat Langkah-demi-Langkah OBE Manual ({len(spl_res['steps']) - 1} Operasi)", expanded=False):
        for idx, step in enumerate(spl_res["steps"]):
            st.markdown(f"**Langkah {idx}:** `{step['operasi']}`")
            st.dataframe(
                format_matrix_df(
                    step["matriks"], col_names=aug_cols, row_names=[f"B{i+1}" for i in range(n_spl)]
                ).round(4),
                width="stretch",
            )

# =============================================================================
# TAB 3: KOVARIANS, EIGEN & PROYEKSI PCA (CORE ENGINE)
# =============================================================================
with tab3:
    st.markdown('<span class="role-core">CORE ENGINE • MATERI 6 & 7</span>', unsafe_allow_html=True)
    st.subheader("Matriks Kovarians, Nilai & Vektor Eigen, serta Proyeksi PCA ($\\mathbb{R}^4 \\to \\mathbb{R}^2$)")

    pca = compute_covariance_and_pca(X_matrix, n_components=2)
    pc1_pct = pca["explained_variance_ratio"][0] * 100
    pc2_pct = pca["explained_variance_ratio"][1] * 100
    cum2_pct = pc1_pct + pc2_pct

    p1, p2, p3 = st.columns(3)
    p1.metric("Variansi Dijelaskan PC1", f"{pc1_pct:.2f}%")
    p2.metric("Variansi Dijelaskan PC2", f"{pc2_pct:.2f}%")
    p3.metric("Total Informasi Terjaga (2D)", f"{cum2_pct:.2f}%")

    st.markdown("")
    col_pca1, col_pca2 = st.columns([1.35, 1])

    with col_pca1:
        st.markdown("#### Visualisasi Transformasi Linier Proyeksi PCA ($Z = X_c V_2$)")
        proj = np.array(pca["projected"])
        fig_pca, ax_pca = plt.subplots(figsize=(6.8, 4.8), dpi=130)
        sc = ax_pca.scatter(
            proj[:, 0],
            proj[:, 1],
            c=final_scores,
            cmap="viridis",
            s=130,
            edgecolors="#0f172a",
            linewidths=0.9,
            zorder=4,
        )
        cbar = plt.colorbar(sc, ax=ax_pca, pad=0.02)
        cbar.set_label("Nilai Akhir Mahasiswa")

        for i, sid in enumerate(student_ids):
            ax_pca.annotate(
                sid,
                (proj[i, 0], proj[i, 1]),
                xytext=(7, 5),
                textcoords="offset points",
                fontsize=8.5,
                fontweight="bold",
                color="#0f172a",
                bbox=dict(boxstyle="round,pad=0.18", fc="#ffffff", ec="#cbd5e1", alpha=0.85),
                zorder=5,
            )

        max_extent = max(np.max(np.abs(proj[:, 0])), np.max(np.abs(proj[:, 1])), 1.0)
        arrow_scale = max_extent * 0.62
        v1 = pca["eigenvectors"][0]
        v2 = pca["eigenvectors"][1]
        for j, cname in enumerate(COMP_COLS):
            ax_pca.arrow(
                0,
                0,
                v1[j] * arrow_scale,
                v2[j] * arrow_scale,
                color="#e11d48",
                alpha=0.72,
                width=max_extent * 0.006,
                head_width=max_extent * 0.032,
                length_includes_head=True,
                zorder=3,
            )
            ax_pca.text(
                v1[j] * arrow_scale * 1.13,
                v2[j] * arrow_scale * 1.13,
                cname,
                color="#be123c",
                fontsize=9,
                fontweight="bold",
                ha="center",
                va="center",
            )

        style_axes(ax_pca)
        ax_pca.axhline(0, color="#94a3b8", linestyle="--", linewidth=0.9, zorder=1)
        ax_pca.axvline(0, color="#94a3b8", linestyle="--", linewidth=0.9, zorder=1)
        ax_pca.set_xlabel(f"PC1 ({pc1_pct:.1f}% variansi — Performa Umum)")
        ax_pca.set_ylabel(f"PC2 ({pc2_pct:.1f}% variansi — Kontras Tugas/Kuis vs Ujian)")
        ax_pca.set_title("Peta Proyeksi Mahasiswa di Ruang 2D (Biplot PCA)")
        ax_pca.grid(True, linestyle=":", alpha=0.45, zorder=0)
        fig_pca.tight_layout()
        st.pyplot(fig_pca)
        plt.close(fig_pca)

    with col_pca2:
        st.markdown("#### Scree Plot (Proporsi Variansi Eigenvalue)")
        fig_scree, ax_scree = plt.subplots(figsize=(5.0, 4.8), dpi=130)
        pc_labels = [f"PC{i+1}" for i in range(len(pca["eigenvalues"]))]
        var_pcts = [r * 100 for r in pca["explained_variance_ratio"]]
        cum_pcts = np.cumsum(var_pcts)

        ax_scree.bar(pc_labels, var_pcts, color="#2563eb", alpha=0.88, width=0.55, label="Variansi Individu (%)", zorder=3)
        ax_scree.plot(pc_labels, cum_pcts, color="#e11d48", marker="o", markersize=6.5, linewidth=2.2, label="Kumulatif (%)", zorder=4)
        style_axes(ax_scree)
        ax_scree.set_ylim(0, 112)
        ax_scree.set_ylabel("Persentase Variansi (%)")
        ax_scree.set_title("Kontribusi Setiap Komponen Utama")
        ax_scree.legend(loc="center right", frameon=True)
        ax_scree.grid(axis="y", linestyle="--", alpha=0.35, zorder=0)
        for i, v in enumerate(var_pcts):
            ax_scree.text(i, v + 2.5, f"{v:.1f}%", ha="center", fontsize=9, fontweight="bold", color="#0f172a")
        fig_scree.tight_layout()
        st.pyplot(fig_scree)
        plt.close(fig_scree)

    st.markdown("#### Matriks Kovarians Sampel $S = \\frac{1}{m-1} X_c^T X_c$ (Dihitung via `matmul_manual`)")
    st.dataframe(format_matrix_df(pca["cov_matrix"], col_names=COMP_COLS, row_names=COMP_COLS).round(4), width="stretch")

    st.markdown("#### Verifikasi Numerik Wajib: Bukti $S\\mathbf{v}_i \\approx \\lambda_i\\mathbf{v}_i$")
    ver_rows = []
    for item in pca["verifications"]:
        ver_rows.append(
            {
                "Komponen": item["komponen"],
                "Eigenvalue (λ)": round(item["eigenvalue"], 4),
                "Eigenvector (v)": str([round(x, 4) for x in item["eigenvector"]]),
                "Galat ||S·v - λ·v||₂": f"{item['residual_norm']:.2e}",
                "Status Verifikasi": "✅ Terbukti" if item["valid"] else "❌ Gagal",
            }
        )
    st.dataframe(pd.DataFrame(ver_rows), width="stretch", hide_index=True)

    with st.expander("🔍 Lihat Matriks Data Terpusat $X_c = X - \\bar{X}$ (Mean-Centered)"):
        xc_df = format_matrix_df(pca["X_centered"], col_names=COMP_COLS, row_names=student_ids).round(3)
        st.dataframe(xc_df, width="stretch")
        col_sums = [round(sum(row[j] for row in pca["X_centered"]), 6) for j in range(len(COMP_COLS))]
        st.caption(f"Bukti validasi mean-centering — jumlah tiap kolom pada $X_c$: `{col_sums}` (semuanya nol).")

# =============================================================================
# TAB 4: MODUL EKSPLORASI (DETERMINAN & RUANG VEKTOR)
# =============================================================================
with tab4:
    st.markdown('<span class="role-explore">MODUL EKSPLORASI • MATERI 2 & 5</span>', unsafe_allow_html=True)
    st.subheader("Determinan Sub-Matriks & Ruang Vektor ($\\mathbb{R}^4$)")
    st.markdown(
        '<div class="info-box">'
        "Sesuai prinsip <b>Kejujuran Matematis</b>, panel ini berfungsi sebagai modul eksplorasi &amp; validasi "
        "pendamping untuk memperdalam konsep determinan dan ruang vektor di luar mesin utama PCA &amp; SPL."
        "</div>",
        unsafe_allow_html=True,
    )

    st.markdown("### A. Eksplorasi Determinan Sub-Matriks Kovarians $2\\times 2$")
    d_col1, d_col2 = st.columns(2)
    comp_a = d_col1.selectbox("Komponen 1:", COMP_COLS, index=0)
    comp_b = d_col2.selectbox("Komponen 2:", COMP_COLS, index=2)

    idx_a = COMP_COLS.index(comp_a)
    idx_b = COMP_COLS.index(comp_b)
    S_full = pca["cov_matrix"]
    sub_S = [
        [S_full[idx_a][idx_a], S_full[idx_a][idx_b]],
        [S_full[idx_b][idx_a], S_full[idx_b][idx_b]],
    ]
    det_sub = determinant_manual(sub_S)

    sc1, sc2 = st.columns([1, 1.3])
    with sc1:
        st.dataframe(
            format_matrix_df(sub_S, col_names=[comp_a, comp_b], row_names=[comp_a, comp_b]).round(3),
            width="stretch",
        )
    with sc2:
        st.metric(f"det(S_sub) [{comp_a} vs {comp_b}]", f"{det_sub:.4f}")
        if abs(det_sub) < 1e-6:
            st.warning(
                "**Singular ($\\det = 0$):** Kedua komponen bergantung linier sempurna (misalnya memilih komponen yang sama)."
            )
        else:
            st.success(
                "**Non-Singular ($\\det \\neq 0$):** Kedua komponen memiliki sebaran gabungan (*generalized variance* > 0). "
                "Catatan: Determinan menyatakan nonsingularitas, **bukan indeks prestasi mahasiswa**."
            )

    st.divider()

    st.markdown("### B. Eksplorasi Ruang Vektor $\\mathbb{R}^4$: Kombinasi Linier & Proyeksi Ortogonal")
    v_c1, v_c2, v_c3, v_c4 = st.columns(4)
    mhs_1_id = v_c1.selectbox("Mahasiswa 1 (v1):", student_ids, index=0)
    mhs_2_id = v_c2.selectbox("Mahasiswa 2 (v2):", student_ids, index=min(2, len(student_ids) - 1))
    alpha = v_c3.slider("Skalar α (untuk v1)", 0.0, 1.0, 0.5, 0.05)
    beta = v_c4.slider("Skalar β (untuk v2)", 0.0, 1.0, 0.5, 0.05)

    v1_vec = X_matrix[student_ids.index(mhs_1_id)]
    v2_vec = X_matrix[student_ids.index(mhs_2_id)]
    ref_vec = [100.0, 100.0, 100.0, 100.0]

    vs = vector_space_analysis(v1_vec, v2_vec, alpha=alpha, beta=beta, ref_vector=ref_vec)

    vm1, vm2, vm3 = st.columns(3)
    vm1.metric("Cosine Similarity (v1, v2)", f"{vs['cosine_similarity']:.4f}")
    vm2.metric("Faktor Proyeksi ke Ideal", f"{vs['proj_scalar']*100:.2f}%")
    vm3.metric("Cek Ortogonalitas (v1 - proj)·r", f"{vs['orthogonality_check']:.2e}")

    st.markdown("")
    vec_df = pd.DataFrame(
        {
            "Komponen": COMP_COLS,
            f"v1 ({mhs_1_id})": v1_vec,
            f"v2 ({mhs_2_id})": v2_vec,
            f"Kombinasi ({alpha:.2f}·v1 + {beta:.2f}·v2)": [round(x, 2) for x in vs["kombinasi_linier"]],
            "Proyeksi Ortogonal ke r": [round(x, 2) for x in vs["proj_vector"]],
            "Residu (v1 - proj)": [round(x, 2) for x in vs["residual_vector"]],
        }
    )
    st.dataframe(vec_df, width="stretch", hide_index=True)

    fig_vec, ax_vec = plt.subplots(figsize=(7.5, 3.6), dpi=130)
    x_pos = np.arange(len(COMP_COLS))
    width_bar = 0.25
    ax_vec.bar(x_pos - width_bar, v1_vec, width_bar, label=f"v1 ({mhs_1_id})", color="#2563eb", zorder=3)
    ax_vec.bar(x_pos, v2_vec, width_bar, label=f"v2 ({mhs_2_id})", color="#10b981", zorder=3)
    ax_vec.bar(x_pos + width_bar, vs["kombinasi_linier"], width_bar, label="Kombinasi Linier (u)", color="#f59e0b", zorder=3)
    style_axes(ax_vec)
    ax_vec.set_xticks(x_pos)
    ax_vec.set_xticklabels(COMP_COLS)
    ax_vec.set_ylim(0, 112)
    ax_vec.set_ylabel("Nilai")
    ax_vec.set_title("Perbandingan Profil Vektor Mahasiswa & Kombinasi Linier di R⁴")
    ax_vec.legend(frameon=True)
    ax_vec.grid(axis="y", linestyle="--", alpha=0.35, zorder=0)
    fig_vec.tight_layout()
    st.pyplot(fig_vec)
    plt.close(fig_vec)
