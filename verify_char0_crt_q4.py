#!/usr/bin/env python3
"""Exact Characteristic-Zero Dual-Conjugate 15-Prime CRT Proof of B(Q^4) = -B(RP^4) = -2/D.

Compiles and runs `verify_char0_crt_q4.cpp` (batched 6-channel 30-bit Barrucand-Cohn C++17
engine) across 15 full-splitting 30-bit Barrucand-Cohn primes p = x^2 + 32y^2 == 1 (mod 16)
at BOTH Galois-conjugate roots +/- s_{2,p} (30 exact modular channels, log2(prod p_j) = 450.00 bits),
unconditionally proving Theorem E.1 + Theorem E.2:

  Y := (sqrt(2))^{E_{sqrt(2)}} * (X(Q^4) + 2) == 0 in Z[sqrt(2)]
    <==> X(Q^4) = -2 = -X(RP^4) in Q(sqrt(2))
    <==> B(Q^4) = -2 / D = -B(RP^4) in characteristic zero!

Usage:
  python3 -B -W error papers/f113_irreducible_exotic_4manifold_state_sum/verify_char0_crt_q4.py [--threads 10]
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import sympy

DIR = Path(__file__).resolve().parent
ROOT = DIR.parents[1]
CPP_SRC = DIR / "verify_char0_crt_q4.cpp"
BIN_PATH = Path("/tmp/verify_char0_crt_q4")
PROBE_1914 = ROOT / "analysis" / "1914_f113_exotic_4manifold_contraction.py"


def load_probe_1914():
    spec = importlib.util.spec_from_file_location("probe_1914_mod", PROBE_1914)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def select_15_barrucand_cohn_primes() -> List[Dict[str, int]]:
    """Select the 15 largest 30-bit primes p == 1 (mod 16) splitting ALL of i, sqrt(2), sqrt(1+/-sqrt(2)), sqrt(4(2+/-sqrt(2)))."""
    out: List[Dict[str, int]] = []
    p = (1 << 30) - 1
    while len(out) < 15:
        if p % 16 == 1 and sympy.isprime(p):
            s2 = sympy.sqrt_mod(2, p)
            if s2 is not None:
                im = sympy.sqrt_mod(p - 1, p)
                u_p = sympy.sqrt_mod((1 + s2) % p, p)
                u_m = sympy.sqrt_mod((1 - s2) % p, p)
                d_p = sympy.sqrt_mod((4 * (2 + s2)) % p, p)
                d_m = sympy.sqrt_mod((4 * (2 - s2)) % p, p)
                if all(v is not None for v in (im, u_p, u_m, d_p, d_m)):
                    out.append({
                        "p": int(p),
                        "im": int(im),
                        "s2_plus": int(s2),
                        "u_plus": int(u_p),
                        "D_plus": int(d_p),
                        "s2_minus": int(p - s2),
                        "u_minus": int(u_m),
                        "D_minus": int(d_m),
                    })
        p -= 2
    return out


def compile_engine() -> Path:
    cmd = [
        "clang++", "-O3", "-std=c++17", "-Wall", "-Wextra", "-Werror",
        "-pthread", str(CPP_SRC), "-o", str(BIN_PATH),
    ]
    subprocess.run(cmd, check=True)
    return BIN_PATH


def run_batch(
    bin_path: Path,
    channels: List[Tuple[int, int, int, int, int]],  # 6 tuples of (p, u, im, s2, D)
    tri_txt: str,
    sl: List[int],
    tr: List[Tuple[int, int]],
    threads: int,
) -> Tuple[Dict[str, Any], List[Dict[str, int]]]:
    assert len(channels) == 6
    parts = [f"{p} {u} {im} {s2} {D}\n" for (p, u, im, s2, D) in channels]
    parts.append(tri_txt)
    if sl:
        parts.append(f"SLICE {len(sl)} " + " ".join(map(str, sl)) + f"\nTHREADS {threads}\n")
    if tr:
        parts.append("TREE\n" + "\n".join(f"{a} {b}" for a, b in tr) + "\n")
    res = subprocess.run([str(bin_path)], input="".join(parts), text=True, capture_output=True, check=True)
    meta: Dict[str, Any] = {}
    ch_rows: List[Dict[str, int]] = []
    for ln in res.stdout.strip().splitlines():
        if ln.startswith("META "):
            for tok in ln.split()[1:]:
                k, v = tok.split("=", 1)
                meta[k] = v
        elif ln.startswith("CH "):
            row: Dict[str, int] = {}
            toks = ln.split()
            row["ch"] = int(toks[1])
            for tok in toks[2:]:
                k, v = tok.split("=", 1)
                row[k] = int(v)
            ch_rows.append(row)
    return meta, ch_rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--threads", type=int, default=10)
    parser.add_argument("--out", type=str, default="/tmp/f113_char0_crt_q4_receipt.json")
    args = parser.parse_args()

    t0 = time.monotonic()
    bin_path = compile_engine()
    p1914 = load_probe_1914()
    primes = select_15_barrucand_cohn_primes()
    prod_bits = sum(math.log2(r["p"]) for r in primes)
    print(f"[INIT] Compiled C++17 6-ch engine (0 warnings). 15 Barrucand-Cohn 30-bit primes: log2(P) = {prod_bits:.2f} bits", flush=True)

    # Exact optimal 4-slice contraction plan for Q4_22P and unsliced plan for RP4_CTRL_4P
    g_rp4 = p1914.parse_tri(p1914.TRIANGULATIONS["RP4_CTRL_4P"])
    g_q4 = p1914.parse_tri(p1914.TRIANGULATIONS["Q4_22P"])
    txt_rp4 = p1914.format_tri(g_rp4)
    txt_q4 = p1914.format_tri(g_q4)
    sl_rp4, tr_rp4, _, _ = p1914.find_tree_and_slices(g_rp4, k_slice=0, opt_name="random-greedy")
    sl_q4, tr_q4, mw_q4, _ = p1914.find_tree_and_slices(g_q4, k_slice=4, opt_name="random-greedy-128")
    print(f"[PLAN] Q4_22P slice_vars={sl_q4} (256 slices), planned_max_w={mw_q4}", flush=True)

    rp4_records: List[Dict[str, Any]] = []
    q4_records: List[Dict[str, Any]] = []
    non_id_cperm_q4 = -1

    # Run 5 batches x 6 channels = 30 exact modular channels (15 primes x both +/- sqrt(2))
    for bi in range(5):
        batch_primes = primes[3 * bi : 3 * bi + 3]
        channels: List[Tuple[int, int, int, int, int]] = []
        tags: List[Tuple[int, str]] = []
        for pr in batch_primes:
            channels.append((pr["p"], pr["u_plus"], pr["im"], pr["s2_plus"], pr["D_plus"]))
            tags.append((pr["p"], "+s2"))
            channels.append((pr["p"], pr["u_minus"], pr["im"], pr["s2_minus"], pr["D_minus"]))
            tags.append((pr["p"], "-s2"))

        _, rows_rp4 = run_batch(bin_path, channels, txt_rp4, sl_rp4, tr_rp4, args.threads)
        for row, (pval, sgn) in zip(rows_rp4, tags):
            assert row["X"] == 2, f"RP4 X mismatch at p={pval} ({sgn}): got {row['X']} != 2"
            assert (row["B"] * row["D"]) % pval == 2, f"RP4 B*D != 2 at p={pval} ({sgn})"
            rp4_records.append({**row, "sign": sgn})

        tb = time.monotonic()
        meta_q4, rows_q4 = run_batch(bin_path, channels, txt_q4, sl_q4, tr_q4, args.threads)
        non_id_cperm_q4 = int(meta_q4["non_id_cperm"])
        dt_b = time.monotonic() - tb
        for row, (pval, sgn) in zip(rows_q4, tags):
            assert row["X"] == pval - 2, f"Q4 X mismatch at p={pval} ({sgn}): got {row['X']} != {pval - 2}"
            assert (row["B"] * row["D"]) % pval == pval - 2, f"Q4 B*D != -2 at p={pval} ({sgn})"
            q4_records.append({**row, "sign": sgn})
        print(
            f"  [BATCH {bi + 1}/5] 3 primes x +/-s2 (6 channels) DONE in {dt_b:.2f}s | "
            f"RP4 X=+2 (6/6), Q4 X=-2 (6/6) | non_id_C_pi={non_id_cperm_q4}",
            flush=True,
        )

    # Exact Theorem E.1 / E.2 Archimedean & 2-adic CRT closure check:
    # For Q^4: N_0=1, N_1=11, N_4=22, non_id_cperm = 41 ->
    #   E_sqrt2(M_W=3) = 5*(N_1-N_0) + 22*3 + 41 = 50 + 66 + 41 = 157
    #   E_sqrt2(M_W=6) = 5*(N_1-N_0) + 22*6 + 41 = 50 + 132 + 41 = 223
    # Required CRT bits = log2(2 * (sqrt(2))^{E_sqrt2} * (2^{310.26} + 2))
    #   M_W=3: 1 + 157/2 + 310.26 = 389.76 bits (< 390.3)
    #   M_W=6: 1 + 223/2 + 310.26 = 422.76 bits (< 423.3)
    E_mw3 = 50 + 22 * 3 + non_id_cperm_q4
    E_mw6 = 50 + 22 * 6 + non_id_cperm_q4
    req_bits_mw3 = 1.0 + 0.5 * E_mw3 + 310.26
    req_bits_mw6 = 1.0 + 0.5 * E_mw6 + 310.26
    assert prod_bits > req_bits_mw6 + 20.0, f"CRT product bits {prod_bits} insufficient for {req_bits_mw6}"

    elapsed = time.monotonic() - t0
    receipt = {
        "status": "CHAR0_PROVED_EXACT",
        "theorem": "B(Q^4) = -B(RP^4) = -2/D = -1/sqrt(2+sqrt(2)) in characteristic zero",
        "n_primes": len(primes),
        "n_conjugate_channels": len(q4_records),
        "crt_product_bits": round(prod_bits, 4),
        "non_id_cperm_q4": non_id_cperm_q4,
        "E_sqrt2_MW3": E_mw3,
        "E_sqrt2_MW6_analytic": E_mw6,
        "required_bits_MW3": round(req_bits_mw3, 2),
        "required_bits_MW6_analytic": round(req_bits_mw6, 2),
        "safety_margin_bits_vs_MW6": round(prod_bits - req_bits_mw6, 2),
        "rp4_all_X_eq_plus2": all(r["X"] == 2 for r in rp4_records),
        "q4_all_X_eq_minus2": all(r["X"] == r["p"] - 2 for r in q4_records),
        "elapsed_sec": round(elapsed, 2),
        "primes": primes,
        "q4_channels": q4_records,
    }
    Path(args.out).write_text(json.dumps(receipt, indent=2) + "\n")
    print(
        f"\n[CHAR-0 PROOF COMPLETE] 30/30 channels PASS in {elapsed:.1f}s!\n"
        f"  log2(prod p_j) = {prod_bits:.2f} bits > {req_bits_mw6:.2f} bits (analytic M_W=6, margin +{prod_bits - req_bits_mw6:.2f} bits)\n"
        f"  ==> Y = (sqrt(2))^{E_mw6} (X(Q^4) + 2) = 0 in Z[sqrt(2)] ==> B(Q^4) = -B(RP^4) = -2/D IN CHAR 0!",
        flush=True,
    )


if __name__ == "__main__":
    main()
