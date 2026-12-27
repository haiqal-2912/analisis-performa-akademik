"""
matrix_core.py
==============
Implementasi algoritma Aljabar Matriks secara mandiri (dari nol, tanpa solver instan)
serta modul analisis untuk Proyek 3: Analisis Performa Akademik Mahasiswa.

Algoritma Inti Manual (tanpa numpy.linalg):
1. transpose_manual & matmul_manual  : Operasi dasar matriks (dasar semua komputasi)
2. determinant_manual                : Determinan via Eliminasi Gauss + Partial Pivoting
3. gauss_jordan_manual               : OBE lengkap (REF/RREF) + klasifikasi solusi SPL

Penggunaan Library Tervalidasi:
- numpy.linalg.eigh digunakan untuk mencari eigenvalue & eigenvector matriks kovarians
  simetris 4x4, dan WAJIB diverifikasi secara numerik bahwa S*v ≈ lambda*v.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Sequence, Tuple
import numpy as np

Matrix = List[List[float]]
Vector = List[float]


# =============================================================================
# BAGIAN 1: ALGORITMA INTI MANUAL (DARI NOL TANPA SOLVER INSTAN)
# =============================================================================

def to_float_matrix(A: Sequence[Sequence[float]]) -> Matrix:
    """Konversi input 2D (list atau numpy array) ke list of list float murni."""
    return [[float(val) for val in row] for row in A]


def shape_manual(A: Sequence[Sequence[float]]) -> Tuple[int, int]:
    """Mengembalikan ukuran/ordo matriks (jumlah baris, jumlah kolom)."""
    if not A:
        return (0, 0)
    return (len(A), len(A[0]))


def transpose_manual(A: Sequence[Sequence[float]]) -> Matrix:
    """
    [ALGORITMA MANUAL] Menghitung transpose matriks A^T.
    Rumus: (A^T)_{j,i} = A_{i,j}
    """
    M = to_float_matrix(A)
    rows, cols = shape_manual(M)
    result: Matrix = [[0.0 for _ in range(rows)] for _ in range(cols)]
    for i in range(rows):
        for j in range(cols):
            result[j][i] = M[i][j]
    return result


def scalar_mul_manual(scalar: float, A: Sequence[Sequence[float]]) -> Matrix:
    """[ALGORITMA MANUAL] Perkalian skalar dengan matriks: (c * A)_{i,j} = c * A_{i,j}."""
    M = to_float_matrix(A)
    return [[scalar * val for val in row] for row in M]


def add_matrix_manual(
    A: Sequence[Sequence[float]], B: Sequence[Sequence[float]]
) -> Matrix:
    """[ALGORITMA MANUAL] Penjumlahan dua matriks berordo sama."""
    MA = to_float_matrix(A)
    MB = to_float_matrix(B)
    if shape_manual(MA) != shape_manual(MB):
        raise ValueError(
            f"Ordo tidak cocok untuk penjumlahan: {shape_manual(MA)} vs {shape_manual(MB)}"
        )
    rows, cols = shape_manual(MA)
    return [[MA[i][j] + MB[i][j] for j in range(cols)] for i in range(rows)]


def sub_matrix_manual(
    A: Sequence[Sequence[float]], B: Sequence[Sequence[float]]
) -> Matrix:
    """[ALGORITMA MANUAL] Pengurangan dua matriks berordo sama."""
    MA = to_float_matrix(A)
    MB = to_float_matrix(B)
    if shape_manual(MA) != shape_manual(MB):
        raise ValueError(
            f"Ordo tidak cocok untuk pengurangan: {shape_manual(MA)} vs {shape_manual(MB)}"
        )
    rows, cols = shape_manual(MA)
    return [[MA[i][j] - MB[i][j] for j in range(cols)] for i in range(rows)]


def matmul_manual(
    A: Sequence[Sequence[float]], B: Sequence[Sequence[float]]
) -> Matrix:
    """
    [ALGORITMA MANUAL #1] Perkalian dua matriks C = A * B.
    Syarat: jumlah kolom A == jumlah baris B.
    Rumus: C_{i,j} = sum_{k=0}^{p-1} A_{i,k} * B_{k,j}
    """
    MA = to_float_matrix(A)
    MB = to_float_matrix(B)
    m, p_a = shape_manual(MA)
    p_b, n = shape_manual(MB)
    if p_a != p_b:
        raise ValueError(
            f"Ordo tidak cocok untuk perkalian matriks: ({m}x{p_a}) * ({p_b}x{n})"
        )

    C: Matrix = [[0.0 for _ in range(n)] for _ in range(m)]
    for i in range(m):
        for j in range(n):
            total = 0.0
            for k in range(p_a):
                total += MA[i][k] * MB[k][j]
            C[i][j] = total
    return C


def determinant_manual(A: Sequence[Sequence[float]], tol: float = 1e-10) -> float:
    """
    [ALGORITMA MANUAL #2] Menghitung determinan matriks persegi n x n dari nol.
    Metode:
    - Untuk 1x1: a_{0,0}
    - Untuk 2x2: a*d - b*c
    - Untuk n >= 3: Eliminasi Gauss ke bentuk segitiga atas (U) dengan Partial Pivoting.
      Sifat OBE pada determinan:
        * Pertukaran 2 baris membalik tanda determinan (* -1)
        * Penjumlahan kelipatan baris ke baris lain TIDAK mengubah determinan
        * det(A) = (-1)^(jumlah tukar baris) * produk diagonal utama U
    """
    M = to_float_matrix(A)
    rows, cols = shape_manual(M)
    if rows != cols or rows == 0:
        raise ValueError("Determinan hanya terdefinisi untuk matriks persegi (n x n).")

    n = rows
    if n == 1:
        return M[0][0]
    if n == 2:
        return M[0][0] * M[1][1] - M[0][1] * M[1][0]

    U = [row[:] for row in M]
    swap_sign = 1.0

    for col in range(n):
        # Partial pivoting: pilih baris dengan nilai absolut terbesar pada kolom saat ini
        pivot_row = col
        max_val = abs(U[col][col])
        for r in range(col + 1, n):
            if abs(U[r][col]) > max_val:
                max_val = abs(U[r][col])
                pivot_row = r

        # Jika kolom pivot bernilai nol -> matriks singular -> det = 0
        if max_val < tol:
            return 0.0

        if pivot_row != col:
            U[col], U[pivot_row] = U[pivot_row], U[col]
            swap_sign *= -1.0

        pivot = U[col][col]
        for r in range(col + 1, n):
            factor = U[r][col] / pivot
            if abs(factor) > tol:
                for c in range(col, n):
                    U[r][c] -= factor * U[col][c]

    det = swap_sign
    for i in range(n):
        det *= U[i][i]
    return 0.0 if abs(det) < tol else det


def gauss_jordan_manual(
    A: Sequence[Sequence[float]],
    b: Sequence[float],
    tol: float = 1e-9,
) -> Dict[str, Any]:
    """
    [ALGORITMA MANUAL #3] Eliminasi Gauss-Jordan (OBE lengkap hingga RREF) untuk SPL A*x = b.

    Langkah OBE yang dilakukan dan dicatat:
    1. Pertukaran baris (Partial Pivoting) agar stabil secara numerik & hindari bagi nol.
    2. Perkalian baris dengan skalar tak nol (membuat elemen pivot = 1).
    3. Penjumlahan kelipatan baris pivot ke seluruh baris lain (membuat kolom pivot = 0).

    Mengembalikan dict berisi:
    - status: 'solusi_tunggal' | 'tak_hingga' | 'tidak_ada_solusi'
    - solution: list float jika solusi tunggal, else None
    - rref: matriks augmented dalam bentuk Eselon Baris Tereduksi (RREF)
    - rank_A: rank matriks koefisien A
    - rank_aug: rank matriks augmented [A|b]
    - steps: riwayat setiap langkah OBE (deskripsi + snapshot matriks)
    """
    MA = to_float_matrix(A)
    m, n = shape_manual(MA)
    if len(b) != m:
        raise ValueError(f"Panjang vektor b ({len(b)}) harus sama dengan jumlah baris A ({m}).")

    # Bentuk matriks augmented [A | b]
    aug: Matrix = [MA[i][:] + [float(b[i])] for i in range(m)]
    steps: List[Dict[str, Any]] = [
        {
            "operasi": "Matriks Augmented Awal [A | b]",
            "matriks": [row[:] for row in aug],
        }
    ]

    pivot_row = 0
    for col in range(n):
        if pivot_row >= m:
            break

        # 1. Cari pivot terbesar secara absolut di kolom 'col' mulai dari 'pivot_row'
        best_row = pivot_row
        max_val = abs(aug[pivot_row][col])
        for r in range(pivot_row + 1, m):
            if abs(aug[r][col]) > max_val:
                max_val = abs(aug[r][col])
                best_row = r

        if max_val < tol:
            # Tidak ada pivot tak-nol pada kolom ini (variabel bebas / singular)
            continue

        # OBE Tipe 1: Pertukaran baris
        if best_row != pivot_row:
            aug[pivot_row], aug[best_row] = aug[best_row], aug[pivot_row]
            steps.append(
                {
                    "operasi": f"Tukar Baris B{pivot_row + 1} <-> B{best_row + 1} (Partial Pivoting)",
                    "matriks": [row[:] for row in aug],
                }
            )

        # OBE Tipe 2: Normalisasi baris pivot agar elemen pivot menjadi 1
        pivot_val = aug[pivot_row][col]
        if abs(pivot_val - 1.0) > tol:
            for c in range(col, n + 1):
                aug[pivot_row][c] /= pivot_val
            steps.append(
                {
                    "operasi": f"B{pivot_row + 1} <- B{pivot_row + 1} / ({pivot_val:.4f})",
                    "matriks": [row[:] for row in aug],
                }
            )

        # OBE Tipe 3: Eliminasi elemen di atas & di bawah pivot menjadi 0
        for r in range(m):
            if r == pivot_row:
                continue
            factor = aug[r][col]
            if abs(factor) > tol:
                for c in range(col, n + 1):
                    aug[r][c] -= factor * aug[pivot_row][c]
                    if abs(aug[r][c]) < tol:
                        aug[r][c] = 0.0
                sign = "-" if factor >= 0 else "+"
                steps.append(
                    {
                        "operasi": f"B{r + 1} <- B{r + 1} {sign} ({abs(factor):.4f}) * B{pivot_row + 1}",
                        "matriks": [row[:] for row in aug],
                    }
                )

        pivot_row += 1

    # Bersihkan angka sangat kecil mendekati nol (-0.0 -> 0.0)
    for r in range(m):
        for c in range(n + 1):
            if abs(aug[r][c]) < tol:
                aug[r][c] = 0.0

    # Hitung rank(A) dan rank([A|b]) untuk klasifikasi jenis solusi SPL
    rank_A = 0
    rank_aug = 0
    for r in range(m):
        nonzero_A = any(abs(aug[r][c]) > tol for c in range(n))
        nonzero_b = abs(aug[r][n]) > tol
        if nonzero_A:
            rank_A += 1
            rank_aug += 1
        elif nonzero_b:
            rank_aug += 1

    if rank_A < rank_aug:
        status = "tidak_ada_solusi"
        solution = None
    elif rank_A == n:
        status = "solusi_tunggal"
        solution = [aug[i][n] for i in range(n)]
    else:
        status = "tak_hingga"
        solution = None

    return {
        "status": status,
        "solution": solution,
        "rref": aug,
        "rank_A": rank_A,
        "rank_aug": rank_aug,
        "steps": steps,
    }


# =============================================================================
# BAGIAN 2: OPERASI VEKTOR MANUAL (RUANG VEKTOR R^n)
# =============================================================================

def dot_product_manual(u: Sequence[float], v: Sequence[float]) -> float:
    """[ALGORITMA MANUAL] Hasil kali titik (dot product) dua vektor di R^n."""
    if len(u) != len(v):
        raise ValueError("Dimensi kedua vektor harus sama.")
    return sum(float(a) * float(b) for a, b in zip(u, v))


def vector_norm_manual(v: Sequence[float]) -> float:
    """[ALGORITMA MANUAL] Norma Euclidean ||v||_2 = sqrt(v . v)."""
    return math.sqrt(dot_product_manual(v, v))


def vector_space_analysis(
    v1: Sequence[float],
    v2: Sequence[float],
    alpha: float,
    beta: float,
    ref_vector: Sequence[float],
) -> Dict[str, Any]:
    """
    Modul Eksplorasi Ruang Vektor R^4:
    - Kombinasi linier: u = alpha * v1 + beta * v2
    - Kemiripan kosinus (cosine similarity) antara v1 dan v2
    - Proyeksi ortogonal v1 ke vektor referensi r: proj_r(v1) = ((v1.r)/(r.r)) * r
    """
    vec1 = [float(x) for x in v1]
    vec2 = [float(x) for x in v2]
    ref = [float(x) for x in ref_vector]

    linear_comb = [alpha * a + beta * b for a, b in zip(vec1, vec2)]

    dot_12 = dot_product_manual(vec1, vec2)
    norm_1 = vector_norm_manual(vec1)
    norm_2 = vector_norm_manual(vec2)
    cos_sim = dot_12 / (norm_1 * norm_2) if (norm_1 > 0 and norm_2 > 0) else 0.0

    dot_1r = dot_product_manual(vec1, ref)
    dot_rr = dot_product_manual(ref, ref)
    proj_scalar = dot_1r / dot_rr if dot_rr > 0 else 0.0
    proj_vector = [proj_scalar * r for r in ref]
    residual_vector = [a - p for a, p in zip(vec1, proj_vector)]
    # Cek ortogonalitas: (v1 - proj) . ref harus ~ 0
    orthogonality_check = dot_product_manual(residual_vector, ref)

    return {
        "kombinasi_linier": linear_comb,
        "dot_product_v1_v2": dot_12,
        "norm_v1": norm_1,
        "norm_v2": norm_2,
        "cosine_similarity": cos_sim,
        "proj_scalar": proj_scalar,
        "proj_vector": proj_vector,
        "residual_vector": residual_vector,
        "orthogonality_check": orthogonality_check,
    }


# =============================================================================
# BAGIAN 3: FITUR UTAMA PROYEK 3 (DASAR MATRIKS, SPL BOBOT, KOVARIANS & PCA)
# =============================================================================

def compute_descriptive_stats(X: Sequence[Sequence[float]]) -> Dict[str, Any]:
    """
    Menghitung rata-rata per mahasiswa dan per komponen menggunakan perkalian matriks
    dan transpose manual:
    - Rata-rata mahasiswa: (1/n) * X * 1_n
    - Rata-rata komponen : (1/m) * X^T * 1_m
    """
    MX = to_float_matrix(X)
    m, n = shape_manual(MX)
    XT = transpose_manual(MX)

    ones_n = [[1.0] for _ in range(n)]
    ones_m = [[1.0] for _ in range(m)]

    sum_per_student = matmul_manual(MX, ones_n)
    mean_per_student = [row[0] / n for row in sum_per_student]

    sum_per_component = matmul_manual(XT, ones_m)
    mean_per_component = [row[0] / m for row in sum_per_component]

    return {
        "ordo": (m, n),
        "X_transpose": XT,
        "mean_per_student": mean_per_student,
        "mean_per_component": mean_per_component,
    }


def compute_final_scores(
    X: Sequence[Sequence[float]], weights: Sequence[float]
) -> Vector:
    """
    Transformasi Linier R^n -> R^1: y = X * w (menggunakan matmul_manual).
    """
    w_col = [[float(w)] for w in weights]
    y_col = matmul_manual(X, w_col)
    return [row[0] for row in y_col]


def solve_weighting_spl(
    A: Sequence[Sequence[float]], b: Sequence[float], tol: float = 1e-6
) -> Dict[str, Any]:
    """
    Menyelesaikan SPL pembobotan A*w = b menggunakan OBE/Gauss-Jordan manual,
    menghitung det(A) manual, serta menguji kelayakan bobot (w_i >= 0 dan sum(w_i) = 1).
    """
    MA = to_float_matrix(A)
    rows, cols = shape_manual(MA)
    det_val = determinant_manual(MA) if rows == cols else None
    gj = gauss_jordan_manual(MA, b)

    is_non_negative = False
    is_sum_one = False
    sum_w = None
    is_valid_weight = False

    if gj["status"] == "solusi_tunggal" and gj["solution"] is not None:
        w = gj["solution"]
        sum_w = sum(w)
        is_non_negative = all(val >= -tol for val in w)
        is_sum_one = abs(sum_w - 1.0) <= 1e-4
        is_valid_weight = is_non_negative and is_sum_one

    return {
        **gj,
        "determinant": det_val,
        "is_singular": (abs(det_val) < 1e-9) if det_val is not None else None,
        "sum_w": sum_w,
        "is_non_negative": is_non_negative,
        "is_sum_one": is_sum_one,
        "is_valid_weight": is_valid_weight,
    }


def compute_covariance_and_pca(
    X: Sequence[Sequence[float]], n_components: int = 2
) -> Dict[str, Any]:
    """
    Core Engine Pengantar PCA:
    1. Mean-centering: X_c = X - mean(kolom)
    2. Matriks Kovarians Sampel: S = (1 / (m - 1)) * (X_c^T * X_c) [manual]
    3. Eigenvalue & Eigenvector S (numpy.linalg.eigh untuk matriks simetris)
    4. Verifikasi Numerik WAJIB: ||S*v_i - lambda_i*v_i||_2 (menggunakan matmul_manual)
    5. Transformasi Linier Proyeksi PCA: Z = X_c * V_k (R^n -> R^k) [manual]
    """
    MX = to_float_matrix(X)
    m, n = shape_manual(MX)
    if m < 2:
        raise ValueError("Minimal dibutuhkan 2 data mahasiswa untuk menghitung kovarians.")

    stats = compute_descriptive_stats(MX)
    means = stats["mean_per_component"]

    # 1. Mean-centering
    X_centered: Matrix = [
        [MX[i][j] - means[j] for j in range(n)] for i in range(m)
    ]

    # 2. Matriks Kovarians S = (1/(m-1)) * X_c^T * X_c (manual)
    Xc_T = transpose_manual(X_centered)
    XtX = matmul_manual(Xc_T, X_centered)
    cov_matrix = scalar_mul_manual(1.0 / (m - 1), XtX)

    # 3. Eigenvalue & Eigenvector (simetris -> eigh mengembalikan nilai real terurut naik)
    eigvals_asc, eigvecs_asc = np.linalg.eigh(np.array(cov_matrix, dtype=float))
    order = np.argsort(eigvals_asc)[::-1]
    eigenvalues = [float(eigvals_asc[i]) for i in order]
    # Setiap elemen eigenvectors adalah vektor kolom (list panjang n)
    eigenvectors: List[Vector] = [
        [float(eigvecs_asc[r, i]) for r in range(n)] for i in order
    ]

    # Normalisasi arah tanda eigenvector agar deterministik (elemen absolut terbesar positif)
    for idx, vec in enumerate(eigenvectors):
        max_abs_idx = max(range(n), key=lambda k: abs(vec[k]))
        if vec[max_abs_idx] < 0:
            eigenvectors[idx] = [-val for val in vec]

    # 4. Verifikasi Numerik WAJIB: S * v_i ≈ lambda_i * v_i menggunakan matmul_manual
    verifications = []
    for i in range(n):
        lam = eigenvalues[i]
        v = eigenvectors[i]
        v_col = [[val] for val in v]
        Sv = [row[0] for row in matmul_manual(cov_matrix, v_col)]
        lam_v = [lam * val for val in v]
        diff = [a - b for a, b in zip(Sv, lam_v)]
        error_norm = vector_norm_manual(diff)
        verifications.append(
            {
                "komponen": f"PC{i + 1}",
                "eigenvalue": lam,
                "eigenvector": v,
                "Sv": Sv,
                "lambda_v": lam_v,
                "residual_norm": error_norm,
                "valid": error_norm < 1e-7,
            }
        )

    total_var = sum(max(0.0, ev) for ev in eigenvalues)
    explained_variance_ratio = [
        (max(0.0, ev) / total_var) if total_var > 0 else 0.0 for ev in eigenvalues
    ]

    # 5. Transformasi Linier Proyeksi PCA: Z = X_c * V_k (R^n -> R^k)
    k = min(n_components, n)
    V_k: Matrix = [[eigenvectors[c][r] for c in range(k)] for r in range(n)]
    projected = matmul_manual(X_centered, V_k)

    # Sub-matriks kovarians 2x2 (untuk modul determinan)
    sub_cov_2x2 = [
        [cov_matrix[0][0], cov_matrix[0][1]],
        [cov_matrix[1][0], cov_matrix[1][1]],
    ] if n >= 2 else cov_matrix
    det_sub_cov = determinant_manual(sub_cov_2x2)

    return {
        "means": means,
        "X_centered": X_centered,
        "cov_matrix": cov_matrix,
        "det_cov_full": determinant_manual(cov_matrix),
        "sub_cov_2x2": sub_cov_2x2,
        "det_sub_cov_2x2": det_sub_cov,
        "eigenvalues": eigenvalues,
        "eigenvectors": eigenvectors,
        "explained_variance_ratio": explained_variance_ratio,
        "verifications": verifications,
        "V_k": V_k,
        "projected": projected,
    }

