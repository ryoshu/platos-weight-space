# Overnight Experiment Report
- **Device:** `mps`

## Stage 1: Prefix-Augmented Keys (Pair #1: `Qwen2.5-7B` → `Llama-3.2-3B`) (3.5 min)

| Method | Overall | Dark | Absent | RawPara | ClnPara | MeanReg | MaxReg |
|---|---:|---:|---:|---:|---:|---:|---:|
| `prefkey_memit_s0.20` | 22.9% | 32.0% | 0.0% | 14.3% | 20.0% | 0.20 | 1 |
| `prefkey_memit_s0.30` | 17.1% | 24.0% | 0.0% | 14.3% | 14.3% | 0.29 | 2 |
| `prefkey_memit_s0.40` | 17.1% | 20.0% | 10.0% | 11.4% | 11.4% | 0.29 | 2 |
| `prefboth_memit_s0.20` | 20.0% | 28.0% | 0.0% | 14.3% | 20.0% | 0.20 | 1 |
| `prefboth_memit_s0.30` | 14.3% | 20.0% | 0.0% | 11.4% | 17.1% | 0.29 | 2 |
| `prefkey_alpha_s0.20` | 20.0% | 28.0% | 0.0% | 14.3% | 20.0% | 0.17 | 2 |
| `prefkey_alpha_s0.30` | 17.1% | 24.0% | 0.0% | 14.3% | 14.3% | 0.17 | 2 |

## Stage 2: Text-Level Rank-1 LoRA Baseline (Pair #1: `Llama-3.2-3B`) (2.4 min)

| Method | Overall | Dark | Absent | RawPara | ClnPara | MeanReg | MaxReg |
|---|---:|---:|---:|---:|---:|---:|---:|
| `lora_r1_5steps_can` | 100.0% | 100.0% | 100.0% | 62.9% | 68.6% | 1.43 | 5 |
| `lora_r1_10steps_can` | 100.0% | 100.0% | 100.0% | 68.6% | 77.1% | 6.57 | 56 |
| `lora_r1_10steps_pref` | 100.0% | 100.0% | 100.0% | 68.6% | 77.1% | 9.03 | 47 |

## Stage 3: Second Cross-Family Pair (`Qwen2.5-7B` → `Gemma-2-2B`) (55.6 min)

| Method | Overall | Dark | Absent | RawPara | ClnPara | MeanReg | MaxReg |
|---|---:|---:|---:|---:|---:|---:|---:|
| `unedited_gemma2b` | 4.0% | 8.0% | 0.0% | 10.0% | 8.0% | 0.00 | 0 |
| `platos_key_L8` | 2.0% | 4.0% | 0.0% | 4.0% | 6.0% | 0.00 | 0 |
| `ridge_s0.20_cap0.03` | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 33.14 | 67 |
| `memit_s0.20_cap0.03` | 12.0% | 24.0% | 0.0% | 10.0% | 2.0% | 1.80 | 6 |
| `prefkey_memit_s0.20` | 12.0% | 24.0% | 0.0% | 10.0% | 4.0% | 1.66 | 6 |
| `alphaedit_s0.20_cap0.03` | 2.0% | 4.0% | 0.0% | 8.0% | 0.0% | 3.42 | 10 |

---
*Total elapsed time: 61.4 min*
