# src/de_core.py
# Inti algoritma Difference Expansion + Block Average 5x5
# Dipakai oleh embedding.py, extraction.py, dan analysis.ipynb

import math
import numpy as np
from PIL import Image


# ── LOAD / SAVE ──────────────────────────────────────────────

def load_grayscale(path: str) -> np.ndarray:
    """
    Buka gambar, konversi ke grayscale, resize ke 512x512.
    LANCZOS = algoritma resize kualitas terbaik (anti-aliasing).
    Ukuran 512x512 = 262.144 piksel total.
    """
    img = Image.open(path).convert("L").resize((512, 512), Image.LANCZOS)
    return np.array(img, dtype=np.uint8)

def save_grayscale(arr: np.ndarray, path: str) -> None:
    """Simpan array uint8 sebagai gambar grayscale."""
    Image.fromarray(arr.astype(np.uint8), mode="L").save(path)

def load_payload_bits(path: str) -> np.ndarray:
    """
    Baca file payload berisi karakter '0' dan '1' (dipisah spasi/baris).
    Kembalikan numpy array uint8.
    """
    from pathlib import Path
    raw    = Path(path).read_text(encoding="utf-8", errors="ignore")
    tokens = raw.replace("\n", " ").replace("\r", " ").split()
    bits   = [int(t) for t in tokens if t in ("0", "1")]
    return np.array(bits, dtype=np.uint8)


# ── RATA-RATA BLOK 5x5 ───────────────────────────────────────

def build_mu_map(cover: np.ndarray, block_size: int) -> np.ndarray:
    """
    Hitung rata-rata lokal per blok block_size x block_size.
    Setiap piksel menyimpan mu_block dari bloknya.
    Kembalikan array float64 shape (H, W).
    """
    h, w   = cover.shape
    mu_map = np.zeros((h, w), dtype=np.float64)

    for y0 in range(0, h, block_size):
        y1 = min(y0 + block_size, h)
        for x0 in range(0, w, block_size):
            x1        = min(x0 + block_size, w)
            blk       = cover[y0:y1, x0:x1].astype(np.float64)
            mu_local  = float(np.floor(blk.mean()))
            mu_map[y0:y1, x0:x1] = mu_local

    return mu_map


# ── EMBEDDING ────────────────────────────────────────────────

def embed(cover: np.ndarray, payload_bits: np.ndarray,
          block_size: int = 5, threshold: int = 4) -> dict:
    """
    Embedding menggunakan Difference Expansion.

    Syarat embed: -T <= d(i) <= T  di mana d(i) = p(i) - mu_block
    Formula DE : d'(i) = 2 * d(i) + m_i
    Piksel stego: p'(i) = mu_block + d'(i)

    Returns dict berisi:
        stego          : np.ndarray uint8
        mu_map         : np.ndarray float64 (disimpan ke key)
        RM             : list int 0/1 (Reference Map / posisi bit)
        embedded_bits  : int
        capacity_bits  : int
        skip_threshold : int
        skip_overflow  : int
    """
    h, w   = cover.shape
    flat   = cover.flatten().astype(np.int32)
    n      = len(flat)
    mu_map = build_mu_map(cover, block_size).flatten()

    RM           = np.zeros(n, dtype=np.uint8)
    stego_flat   = flat.copy()
    bit_index    = 0
    capacity     = 0
    skip_thr     = 0
    skip_ovf     = 0

    for i in range(n):
        mu   = int(mu_map[i])
        d_i  = int(flat[i]) - mu

        # cek threshold: -T <= d(i) <= T
        if not (-threshold <= d_i <= threshold):
            skip_thr += 1
            continue

        capacity += 1

        if bit_index >= len(payload_bits):
            continue   # hitung kapasitas tapi tidak embed

        # Difference Expansion: d'(i) = 2*d(i) + m_i
        m_i     = int(payload_bits[bit_index])
        d_prime = 2 * d_i + m_i
        p_prime = mu + d_prime

        # cek overflow
        if not (0 <= p_prime <= 255):
            skip_ovf += 1
            capacity -= 1
            continue

        stego_flat[i] = p_prime
        RM[i]         = 1
        bit_index    += 1

    if bit_index < len(payload_bits):
        raise ValueError(
            f"Kapasitas tidak cukup!\n"
            f"  Payload   : {len(payload_bits)} bit\n"
            f"  Kapasitas : {capacity} bit\n"
            f"  Solusi    : kurangi payload atau naikkan threshold T"
        )

    return {
        "stego"         : stego_flat.reshape(h, w).astype(np.uint8),
        "mu_map"        : mu_map.reshape(h, w),
        "RM"            : RM.reshape(h, w),
        "embedded_bits" : bit_index,
        "capacity_bits" : capacity,
        "skip_threshold": skip_thr,
        "skip_overflow" : skip_ovf,
    }


# ── EXTRACTION ───────────────────────────────────────────────

def extract(stego: np.ndarray, mu_map: np.ndarray,
            RM: np.ndarray, total_bits: int) -> dict:
    """
    Extraction dan pemulihan cover image.

    Formula:
        d'(i) = p'(i) - mu_block       (dari key)
        m_i   = |d'(i)| mod 2          (bit rahasia)
        d(i)  = (d'(i) - m_i) / 2      (pulihkan selisih)
        p(i)  = mu_block + d(i)        (pulihkan piksel)

    Returns dict berisi:
        bits_recovered : np.ndarray uint8
        cover_recovered: np.ndarray uint8
    """
    h, w        = stego.shape
    flat_stego  = stego.flatten().astype(np.int32)
    flat_mu     = mu_map.flatten()
    flat_RM     = RM.flatten()
    cover_flat  = flat_stego.copy()
    bits_out    = []

    for i in range(len(flat_stego)):
        if flat_RM[i] == 1:
            mu      = int(flat_mu[i])           # dari key, BUKAN dari stego
            d_prime = int(flat_stego[i]) - mu   # d'(i) = p'(i) - mu

            m_i     = abs(d_prime) % 2          # ekstrak bit
            bits_out.append(m_i)

            d_i           = (d_prime - m_i) // 2   # pulihkan selisih
            cover_flat[i] = mu + d_i               # pulihkan piksel

    return {
        "bits_recovered" : np.array(bits_out[:total_bits], dtype=np.uint8),
        "cover_recovered": cover_flat.reshape(h, w).astype(np.uint8),
    }


# ── EVALUASI ─────────────────────────────────────────────────

def compute_psnr(original: np.ndarray, stego: np.ndarray) -> float:
    mse = np.mean((original.astype(np.float64) - stego.astype(np.float64)) ** 2)
    if mse == 0:
        return float("inf")
    return 10.0 * math.log10(255.0 ** 2 / mse)

def compute_ssim(img1: np.ndarray, img2: np.ndarray) -> float:
    x, y   = img1.astype(np.float64), img2.astype(np.float64)
    C1, C2 = (0.01*255)**2, (0.03*255)**2
    mu_x, mu_y = x.mean(), y.mean()
    sig_x  = x.var()
    sig_y  = y.var()
    sig_xy = float(np.mean((x - mu_x) * (y - mu_y)))
    return float(
        ((2*mu_x*mu_y + C1)*(2*sig_xy + C2)) /
        ((mu_x**2 + mu_y**2 + C1)*(sig_x + sig_y + C2))
    )

def compute_ber(bits_recovered: np.ndarray,
                bits_original: np.ndarray) -> float:
    n = min(len(bits_recovered), len(bits_original))
    if n == 0:
        return 1.0
    return float(np.sum(bits_recovered[:n] != bits_original[:n])) / float(n)