# SME2 channel-major (no-transpose ZA) — go/no-go

Date:       2026-07-15  
Change:     Planar activations + `svmopa` from contiguous per-channel taps  
            (`fused_sme2` CM ABI; `FusedWaveNet::process_cm`)  
Gate:      `EnginePrefer::FusedSme2` only; **`Auto` remains fused NEON**  

## Verdict: reject for production Auto (C=8)

CM removed the transpose disaster, but SME2 still loses to fused NEON on the
primary phone workload (ORNG full A2, C=8). Do not flip `Auto`.

## Timing

Machine: iPhone 17 (A19), ORNG@slim1.0, buf 64 @ 48 kHz, 5 s/pass,  
interleaved 3 rounds (in-app Amp/IR Bench)

| Engine | median ms | RTF | vs generic | vs NEON |
|---|---:|---:|---:|---:|
| generic | 143.07 | 34.95× | 1.00× | 0.50× |
| fused NEON | 70.83 | 70.59× | **2.02×** | 1.00× |
| fused SME2 CM | 110.24 | 45.35× | 1.30× | **0.64×** |
| IR (partitioned-fft, 8192) | 16.29 | 306.98× | — | — |

Previous frame-major SME2 (with transpose): ~1182 ms / 5 s (~0.12× generic).  
CM is **~10.7×** faster than that path, but still **~1.56× slower than NEON**.

Ship criterion was: SME2 CM strictly faster than fused NEON on ORNG@1.0 (C=8)
**and** A1-standard C=16. C=8 fails → **reject** (C=16 not required for reject).

## Correctness

- Host `run_tests` (Apple M2, no FEAT_SME2): `test_sme2_prefer_matches_generic`
  (prefer → NEON FM fallback) — pass.
- On-device: Bench loads under `[SME2 CM]` without failure.

## Residual costs (why CM still loses at C=8)

- Streaming mode still entered per conv / per SME2 tail
  (`__arm_locally_streaming` on each kernel), not once per `process()`.
- Tiny 8×8 GEMMs: ZA / streaming overhead dominates vs register-tiled NEON.
- A1 C=16 remains the only plausible place CME might close the gap; optional
  follow-up measurement only — not a path to Auto without beating NEON there
  **and** not regressing C=8 hosts that use the same prefer API.
