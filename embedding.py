# embedding.py
# ================================================================
#  Cara pakai:
#  python embedding.py --image images/Baboon.tiff \
#                      --payload payload/random-binary_1Kb.txt \
#                      --block-size 5 \
#                      --threshold 4\
#                      --out-dir out
# ================================================================

import argparse
import sys
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))
from de_core import load_grayscale, save_grayscale, load_payload_bits, embed, compute_psnr


def save_key(path: str, *, image_shape: tuple, mu_map: np.ndarray,
             RM: np.ndarray, embedded_bits: int, payload_bits: int,
             block_size: int, threshold: int) -> None:
    """Simpan key ke file .npz untuk dipakai saat extraction."""
    h, w = image_shape
    np.savez_compressed(
        path,
        h             = np.array(h,             dtype=np.int32),
        w             = np.array(w,             dtype=np.int32),
        mu_map        = mu_map.astype(np.float64),
        RM            = RM.astype(np.uint8),
        embedded_bits = np.array(embedded_bits, dtype=np.int32),
        payload_bits  = np.array(payload_bits,  dtype=np.int32),
        block_size    = np.array(block_size,    dtype=np.int32),
        threshold     = np.array(threshold,     dtype=np.int32),
    )


def main() -> int:
    p = argparse.ArgumentParser(
        description="Embedding steganografi — Difference Expansion + Block Average 5x5"
    )
    p.add_argument("--image",      required=True,                         help="Path gambar cover (TIFF/PNG/JPG)")
    p.add_argument("--payload",    default="payload/random-binary_1Kb.txt", help="Path file payload (bit 0/1)")
    p.add_argument("--block-size", type=int, default=5,                   help="Ukuran blok (default: 5)")
    p.add_argument("--threshold",  type=int, default=4,                  help="Threshold T (default: 4)")
    p.add_argument("--out-dir",    default="out",                         help="Folder output (default: out)")
    args = p.parse_args()

    # load
    cover        = load_grayscale(args.image)
    payload_bits = load_payload_bits(args.payload)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    img_name = Path(args.image).stem
    tag      = f"{img_name}_b{args.block_size}_t{args.threshold}"

    stego_path = out_dir / f"stego_selective_{tag}.tiff"
    key_path   = out_dir / f"key_selective_{tag}.npz"

    # embed
    result = embed(cover, payload_bits,
                   block_size=args.block_size, threshold=args.threshold)

    # simpan
    save_grayscale(result["stego"], str(stego_path))
    save_key(
        str(key_path),
        image_shape   = cover.shape,
        mu_map        = result["mu_map"],
        RM            = result["RM"],
        embedded_bits = result["embedded_bits"],
        payload_bits  = int(payload_bits.size),
        block_size    = args.block_size,
        threshold     = args.threshold,
    )

    psnr_val = compute_psnr(cover, result["stego"])

    # output
    print(f"Cover  : {args.image}")
    print(f"Payload: {args.payload}  ({payload_bits.size} bits)")
    print()
    print("Selective d(i)>threshold per block")
    print(f" - block_size    : {args.block_size}")
    print(f" - threshold     : {args.threshold}")
    print(f" - capacity_bits : {result['capacity_bits']}")
    print(f" - embedded_bits : {result['embedded_bits']}")
    print(f" - stego_path    : {stego_path}")
    print(f" - key_path      : {key_path}")
    print(f" - PSNR          : {psnr_val}")

    if result["embedded_bits"] < payload_bits.size:
        print(f"\nWARNING: hanya {result['embedded_bits']}/{payload_bits.size} bit tersisip.")
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
