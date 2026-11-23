# Exact Waring and Bilinear Rank of Exceptional Forms: Split Octonions, 16D Sedenions, $E_6$ Cubic, $E_7$ Quartic, and `0-ULP` Silicon

**Author:** David Tom Foss (`DT-Foss` · `david@wirku.ng`)  
**Repository:** `https://github.com/DT-Foss/exceptional-rank-e7-sedenion`  
**License:** PolyForm Noncommercial License 1.0.0 (`PolyForm-Noncommercial-1.0.0`, see `LICENSE`)  
**Monograph (Part III):** `Exceptional_Rank_E7_Sedenion_Silicon_2026.pdf` (`DOI: 10.5281/zenodo.24451976`)  
**Prior Parts:** Part I (`10.5281/zenodo.24405791`), Part II (`10.5281/zenodo.24405793`, `https://github.com/DT-Foss/octonion-e6-quotient-rank`), Part IV (`10.5281/zenodo.24451978`)

---

## Quick-Start Cold Verification (Zero CAS, Zero NPU Required)

All algebraic certificates are independently verified from textbook axioms (Fano octonions $T_{\mathbb{O}}$, Zorn split octonions $T_{\mathrm{Zorn}}$, $7\text{D}$ cross product $T_{X7,\mathrm{zorn}}$, Cayley--Dickson $16\text{D}$ sedenions $T_{\mathbb{S}}$, Albert determinants $J_3(\mathrm{Zorn})/J_3(\mathbb{O})/J_3(\mathbb{H})$, $6\times 6$ Pfaffian $\operatorname{Pf}_6$, and the $56\text{D}$ $E_7$ Freudenthal quartic $I_4$) using only standard Python 3 (`numpy`, `mpmath`) and a C++17 compiler:

```bash
# 1. Cold-verify all 14 algebraic certificate JSONs across Gates 0-6 (~55 s on single CPU core)
OMP_NUM_THREADS=1 python3 verify_r8_algebra_certificates.py

# 2. Compile and run the 15-kernel division-free 0-ULP C++17 verification & timing suite
clang++ -O3 -march=native -std=c++17 cpp_0ulp/fast_exceptional_0ulp_bench.cpp \
  -o /tmp/fast_exceptional_0ulp_bench && /tmp/fast_exceptional_0ulp_bench
rm -f /tmp/fast_exceptional_0ulp_bench

# 3. Verify cryptographic checksums of every bundled file
shasum -a 256 -c SHA256SUMS.txt
```

---

## Certified Mathematical Bounds & Scope Boundaries

| # | Algebraic Object | Certified Bound | Exact Verification Count | Ring / Field & Scope |
|---|---|---|---|---|
| 1 | Split octonions $T_{\mathrm{Zorn}}$ | $R_{\mathbb{Z}}(T_{\mathrm{Zorn}}) \le \mathbf{22}$ | `0 / 512` exact $\mathbb{Z}$ (`174` nnz) | Strictly `{-1, 0, +1}`, `0` shifts (improves Part II's `23`) |
| 2 | Compact Fano octonions $T_{\mathbb{O}}$ | $R_{\mathbb{Z}[i,1/2]}(T_{\mathbb{O}}) \le \mathbf{22}$ | `0 / 512` Gaussian `Fraction` | `u, v` in $\mathbb{Z}[i]$, `w` in $\frac{1}{2}\mathbb{Z}[i]$ (halves $\frac{1}{4}\to\frac{1}{2}$) |
| 3 | $7\text{D}$ Zorn cross product $T_{X7,\mathrm{zorn}}$ | $R_{\mathbb{Z}} \le \mathbf{19}$;\; $R_{\mathbb{F}_2} \le \mathbf{18}$ | `0 / 343` exact $\mathbb{Z}$ / $\mathbb{F}_2$ | $\operatorname{char}\neq 2$: $\operatorname{Im}_{\mathrm{Zorn}}(xy)$; $\mathbb{F}_2$: row-primitive `30`-nnz $T_{X7}$ |
| 4 | $16\text{D}$ Sedenions $T_{\mathbb{S}}$ (complex / $\mathbb{F}_p$) | $R_{\mathbb{Z}[i,1/4]}(T_{\mathbb{S}}) \le \mathbf{81}$ | `0 / 4,096` exact; `6` primes $p\equiv 1\bmod 4$ | `u, v` in $\mathbb{Z}[i]$, `w` in $\frac{1}{4}\mathbb{Z}[i]$ (`-41` vs. Cariow `122`, `-7` vs. `88`) |
| 5 | $16\text{D}$ Sedenions $T_{\mathbb{S}}$ (formally real) | $R_{\mathbb{Z}[1/4]} \le \mathbf{104}$;\; $R_{\mathbb{R}\cap\overline{\mathbb{Q}}} \le \mathbf{100}$ | `0 / 4,096` exact `Fraction` | `u, v` in $\mathbb{Z}[\frac{1}{4}]$, `w` in $\mathbb{Z}$; Cor. `4 x 25` via Part II |
| 6 | Split-$E_6$ cubic $\det_{J_3(\mathrm{Zorn})}$ | $W_{\mathbb{Q}}(\det_{J_3(\mathrm{Zorn})}) \le \mathbf{100}$ | `0 / 3,654` mon., `0 / 19,683` tensor | Vinberg $V_4^3$, `L` in `{-1, 0, +1}`, weights `{-1/384, 1/12}` |
| 7 | Compact Fano $E_6$ cubic $\det_{J_3(\mathbb{O})}$ | $W_{\mathbb{Q}(i)}(\det_{J_3(\mathbb{O})}) \le \mathbf{100}$ | `0 / 3,654` Gaussian `Fraction` | `L` in $\frac{1}{4}\mathbb{Z}[i]$ (`-32` vs. `132`, `-8` past Part II `108` wall) |
| 8 | $6\times 6$ Pfaffian & $J_3(\mathbb{H})$ | $W_{\mathbb{Q}}(\operatorname{Pf}_6) \le \mathbf{44}$;\; $W_{\mathbb{Q}(i)}(\det_{J_3(\mathbb{H})}) \le \mathbf{44}$ | `0 / 680` exact $\mathbb{Q}$ / $\mathbb{Q}(i)$ | `L` in $\mathbb{Z}$ / $\mathbb{Z}[i]$ (`-11` vs. Part II's `55`) |
| 9 | Complex border rank of $E_6$ $\det(X)$ | $\underline{W}_{\mathbb{C}}(\det_{J_3(\mathbb{O})}) \le \mathbf{94} < 95$ | `3` primes, `3,654 x 168` rk `166/166` | **Border rank only** ($G_{21,\mathrm{SL}_3}\rtimes\mathbb{Z}_2$, `|G|=42`, Molien `166`) |
| 10 | $56\text{D}$ $E_7$ Freudenthal quartic $I_4$ ($\mathbb{Q}$) | $W_{\mathbb{Q}}(I_4) \le \mathbf{6,384} < 8,128$ | `0 / 455,126` exact `Fraction` | `L` in `{-1, 0, +1}`, denom `1,536`; $\operatorname{rk}\operatorname{Cat}_2=1,596$, $\dim\mathfrak{e}_7=133$ |
| 11 | $56\text{D}$ $E_7$ Freudenthal quartic $I_4$ ($\mathbb{Q}(\omega)$) | $W_{\mathbb{Q}(\omega)}(I_4) \le \mathbf{5,040} < 8,128$ | `0 / 455,126` exact Eisenstein | `4`-term Veronese Casimir, denom `41,472` (`62.0%` of generic `8,128`) |

**Explicit Non-Claims:**
- $\underline{W}_{\mathbb{C}}(\det_{J_3(\mathbb{O})}) \le 94$ bounds Zariski-closure border rank only and does not provide a finite `94`-cube witness.
- Gate 5 records `count = 0`: no new formally-real finite $E_6$ Kantorovich bound below Part II's $W_{\mathbb{R}\cap\overline{\mathbb{Q}}}(\det X) \le 122$ is claimed (`G112` numerical roots on `2 Tr(X^3)` at `W = 104, 105` hit a Jacobian rank-drop `min_sv = 9.69e-17`).
- Rank `69` on the rescaled decoupled tensor $T_{\mathbb{S},\mathrm{dec}} \bmod 2$ is not claimed as a bound on $R_{\mathbb{F}_2}(T_{\mathbb{S}})$ because four output channels are scaled by $2 \equiv 0 \pmod 2$.

---

## Repository Contents

- `Exceptional_Rank_E7_Sedenion_Silicon_2026.pdf` — Part III monograph.
- `verify_r8_algebra_certificates.py` — Standalone zero-CAS cold verifier (Gates 0–6).
- `r8_algebra_audit_report.json` — Machine-readable cold-verification report generated by `verify_r8_algebra_certificates.py`.
- `certificates/` — All 14 exact machine-checkable JSON witness certificates.
- `cpp_0ulp/fast_exceptional_kernels_r8.hpp` & `cpp_0ulp/fast_exceptional_0ulp_bench.cpp` — 15 division-free `0-ULP` `int64` C++17 reference kernels and standalone verification/benchmark harness (source only; no compiled binaries).
- `benchmarks/bridge15_verified.json` & `benchmarks/r8_aie2_subbyte_zorn_r23_verified.json` — Verified benchmark telemetry JSONs ($\mathcal{B}_4$ discriminant geometry, Apple M4 C++17 suite, and 16-tile XDNA1 AIE2 sub-byte Kronecker telemetry).
- `LICENSE` — PolyForm Noncommercial License 1.0.0.
- `SHA256SUMS.txt` — Cryptographic SHA-256 digests of all bundled files.
