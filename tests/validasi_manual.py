"""
validasi_manual.py
==================
Skrip pengujian otomatis untuk membandingkan hasil algoritma manual di src/matrix_core.py
terhadap perhitungan tangan (Lembar Validasi Hitung Manual) serta kasus batas (edge cases).

Jalankan dengan:
    python tests/validasi_manual.py
"""

import csv
import math
import os
import sys

# Tambahkan root proyek ke sys.path agar bisa import src.matrix_core
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT_DIR)

from src.matrix_core import (
    compute_covariance_and_pca,
    compute_descriptive_stats,
    compute_final_scores,
    determinant_manual,
    matmul_manual,
    solve_weighting_spl,
    vector_space_analysis,
)


def assert_close(a: float, b: float, tol: float = 1e-6, label: str = "") -> None:
    if abs(a - b) > tol:
        raise AssertionError(f"[GAGAL] {label}: hasil program={a} != hitung manual={b}")


def test_kasus_1_spl_normal_2x2() -> None:
    print("=== [UJI 1] Kasus Normal SPL Pembobotan 2x2 (Validasi Hitung Tangan) ===")
    A = [[80, 90], [90, 70]]
    b = [86, 78]
    res = solve_weighting_spl(A, b)

    assert_close(res["determinant"], -2500.0, label="det(A)")
    assert res["status"] == "solusi_tunggal", f"Status salah: {res['status']}"
    assert_close(res["solution"][0], 0.4, label="w1")
    assert_close(res["solution"][1], 0.6, label="w2")
    assert res["is_valid_weight"] is True, "Bobot seharusnya valid (w >= 0, sum = 1)"

    print(f"  det(A)         = {res['determinant']:.2f} (Manual: -2500.00) -> COCOK")
    print(f"  Solusi w       = {[round(x, 4) for x in res['solution']]} (Manual: [0.4, 0.6]) -> COCOK")
    print(f"  Jumlah langkah OBE = {len(res['steps']) - 1} langkah")
    print(f"  Kelayakan bobot    = {'VALID' if res['is_valid_weight'] else 'TIDAK VALID'}\n")


def test_kasus_2_edge_case_singular() -> None:
    print("=== [UJI 2] Kasus Batas (Edge Case): Matriks Singular det(A) = 0 ===")
    # 2a. Tidak ada solusi (baris 2 = 0.5 * baris 1, tetapi target tidak konsisten)
    A_sing = [[80, 90], [40, 45]]
    b_inconsistent = [86, 50]
    res_no = solve_weighting_spl(A_sing, b_inconsistent)
    assert_close(res_no["determinant"], 0.0, label="det(A_sing)")
    assert res_no["status"] == "tidak_ada_solusi"
    print(f"  [2a] Inconsistent: det={res_no['determinant']:.2f}, status={res_no['status']} -> COCOK")

    # 2b. Tak hingga banyak solusi (baris 2 = 0.5 * baris 1, target konsisten 43 = 0.5 * 86)
    b_consistent = [86, 43]
    res_inf = solve_weighting_spl(A_sing, b_consistent)
    assert_close(res_inf["determinant"], 0.0, label="det(A_sing)")
    assert res_inf["status"] == "tak_hingga"
    print(f"  [2b] Consistent  : det={res_inf['determinant']:.2f}, status={res_inf['status']} -> COCOK\n")


def test_kasus_3_kovarians_dan_pca_manual_2x2() -> None:
    print("=== [UJI 3] Validasi Kovarians & Eigen (PCA) 5 Mahasiswa x 2 Komponen ===")
    X = [
        [60, 70],
        [70, 60],
        [80, 80],
        [90, 100],
        [100, 90],
    ]
    pca = compute_covariance_and_pca(X, n_components=2)

    assert_close(pca["means"][0], 80.0, label="mean Tugas")
    assert_close(pca["means"][1], 80.0, label="mean UTS")
    assert_close(pca["cov_matrix"][0][0], 250.0, label="S[0,0]")
    assert_close(pca["cov_matrix"][0][1], 200.0, label="S[0,1]")
    assert_close(pca["cov_matrix"][1][0], 200.0, label="S[1,0]")
    assert_close(pca["cov_matrix"][1][1], 250.0, label="S[1,1]")
    assert_close(pca["eigenvalues"][0], 450.0, label="lambda_1")
    assert_close(pca["eigenvalues"][1], 50.0, label="lambda_2")
    assert_close(pca["explained_variance_ratio"][0], 0.90, label="PC1 variance ratio")

    for ver in pca["verifications"]:
        assert ver["valid"] is True, f"Verifikasi A*v = lambda*v gagal untuk {ver['komponen']}"

    print(f"  Rata-rata      = {pca['means']} (Manual: [80.0, 80.0]) -> COCOK")
    print(f"  Kovarians S    = {pca['cov_matrix']} (Manual: [[250, 200], [200, 250]]) -> COCOK")
    print(f"  Eigenvalues    = {[round(e, 4) for e in pca['eigenvalues']]} (Manual: [450.0, 50.0]) -> COCOK")
    print(f"  Proporsi PC1   = {pca['explained_variance_ratio'][0]*100:.1f}% (Manual: 90.0%) -> COCOK")
    print(f"  Max ||S*v-l*v||= {max(v['residual_norm'] for v in pca['verifications']):.2e} -> TERVERIFIKASI\n")


def test_kasus_4_dataset_utama_10x4() -> None:
    print("=== [UJI 4] Uji Integrasi Dataset Utama (10 Mahasiswa x 4 Komponen) ===")
    csv_path = os.path.join(ROOT_DIR, "data", "nilai_mahasiswa.csv")
    X = []
    ids = []
    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            ids.append(row["ID_Mahasiswa"])
            X.append([float(row["Tugas"]), float(row["Kuis"]), float(row["UTS"]), float(row["UAS"])])

    assert len(X) == 10 and len(X[0]) == 4
    stats = compute_descriptive_stats(X)

    # Skenario SPL 4x4 dengan bobot target w = [0.20, 0.15, 0.30, 0.35]
    A_4x4 = [X[0], X[2], X[5], X[8]]
    w_true = [0.20, 0.15, 0.30, 0.35]
    b_4x4 = compute_final_scores(A_4x4, w_true)

    spl_res = solve_weighting_spl(A_4x4, b_4x4)
    assert spl_res["status"] == "solusi_tunggal"
    assert spl_res["is_valid_weight"] is True
    for i in range(4):
        assert_close(spl_res["solution"][i], w_true[i], tol=1e-5, label=f"w{i+1}")

    pca = compute_covariance_and_pca(X, n_components=2)
    for ver in pca["verifications"]:
        assert ver["valid"] is True

    vs = vector_space_analysis(X[0], X[2], alpha=0.5, beta=0.5, ref_vector=[100, 100, 100, 100])
    assert_close(vs["orthogonality_check"], 0.0, tol=1e-6, label="ortogonalitas proyeksi")

    print(f"  Ordo X         = {stats['ordo']}")
    print(f"  Mean Komponen  = {[round(m, 2) for m in stats['mean_per_component']]}")
    print(f"  det(A_4x4)     = {spl_res['determinant']:.2f} (Non-singular)")
    print(f"  Solusi w_4x4   = {[round(w, 4) for w in spl_res['solution']]} (Target: {w_true}) -> COCOK")
    print(f"  PCA PC1+PC2    = {(pca['explained_variance_ratio'][0] + pca['explained_variance_ratio'][1])*100:.2f}% variansi")
    print(f"  Cek Ortogonal  = {vs['orthogonality_check']:.2e} -> COCOK\n")


if __name__ == "__main__":
    test_kasus_1_spl_normal_2x2()
    test_kasus_2_edge_case_singular()
    test_kasus_3_kovarians_dan_pca_manual_2x2()
    test_kasus_4_dataset_utama_10x4()
    print(">>> SEMUA 4 SKENARIO VALIDASI MANUAL & KASUS BATAS LOLOS 100%! <<<")
