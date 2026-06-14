# extraction.py
# ================================================================
#  Cara pakai:
#  python extraction.py --stego out/stego_selective_Baboon_b5_t16.tiff \
#                       --key   out/key_selective_Baboon_b5_t16.npz \
#                       --payload payload/random-binary_1Kb.txt
# ================================================================

import argparse
import sys
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))
from de_core import (load_grayscale, save_grayscale, load_payload_bits,
                     extract, compute_psnr, compute_ssim, compute_ber)


def load_key(path: str) -> dict:
    """Muat key .npz yang disimpan saat embedding."""
    data = np.load(path, allow_pickle=False)
    return {
        "h"            : int(data["h"].item()),
        "w"            : int(data["w"].item()),
        "mu_map"       : data["mu_map"].astype(np.float64),
        "RM"           : data["RM"].astype(np.uint8),
        "embedded_bits": int(data["embedded_bits"].item()),
        "payload_bits" : int(data["payload_bits"].item()),
        "block_size"   : int(data["block_size"].item()),
        "threshold"    : int(data["threshold"].item()),
    }


def main() -> int:
    p = argparse.ArgumentParser(
        description="Extraction steganografi — Difference Expansion + Block Average 5x5"
    )
    p.add_argument("--stego",   required=True,                            help="Path stego image")
    p.add_argument("--key",     required=True,                            help="Path key .npz dari embedding")
    p.add_argument("--payload", default="payload/random-binary_1Kb.txt", help="Path payload asli untuk validasi")
    p.add_argument("--out-dir", default="out",                            help="Folder output (default: out)")
    args = p.parse_args()

    stego        = load_grayscale(args.stego)
    key          = load_key(args.key)
    payload_ref  = load_payload_bits(args.payload)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # nama file output dari nama stego
    stem     = Path(args.stego).stem.replace("stego_selective_", "")
    rec_path = out_dir / f"recovered_{stem}.tiff"
    bit_path = out_dir / f"bits_recovered_{stem}.txt"

    # extract
    result = extract(
        stego,
        mu_map     = key["mu_map"],
        RM         = key["RM"],
        total_bits = key["embedded_bits"],
    )

    # simpan cover yang dipulihkan
    save_grayscale(result["cover_recovered"], str(rec_path))

    # simpan bit yang diekstrak
    bits_str = " ".join(str(int(b)) for b in result["bits_recovered"].tolist())
    Path(bit_path).write_text(bits_str + "\n", encoding="utf-8")

    # validasi
    bits_rec = result["bits_recovered"]
    ber_val  = compute_ber(bits_rec, payload_ref)
    n        = min(len(bits_rec), len(payload_ref))
    n_error  = int(np.sum(bits_rec[:n] != payload_ref[:n]))
    exact    = (len(bits_rec) >= len(payload_ref)) and (n_error == 0)

    cover_ok = np.array_equal(result["cover_recovered"], load_grayscale(
        str(Path(args.stego).parent.parent / "images" /
            (stem.split("_b")[0] + ".tiff"))
    )) if (Path(args.stego).parent.parent / "images" /
            (stem.split("_b")[0] + ".tiff")).exists() else None

    # output
    print(f"Stego  : {args.stego}")
    print(f"Key    : {args.key}")
    print(f"Payload: {args.payload}")
    print()
    print("Extraction result")
    print(f" - block_size        : {key['block_size']}")
    print(f" - threshold         : {key['threshold']}")
    print(f" - embedded_bits     : {key['embedded_bits']}")
    print(f" - recovered_bits    : {len(bits_rec)}")
    print(f" - reference_bits    : {len(payload_ref)}")
    print(f" - n_error           : {n_error}")
    print(f" - BER               : {ber_val:.6f}")
    print(f" - Exact recover     : {'YA' if exact else 'TIDAK'}")
    if cover_ok is not None:
        print(f" - Cover match (100%): {'YA' if cover_ok else 'TIDAK'}")
    print(f" - recovered_path    : {rec_path}")
    print(f" - bits_path         : {bit_path}")

    return 0 if exact else 1


if __name__ == "__main__":
    raise SystemExit(main())
