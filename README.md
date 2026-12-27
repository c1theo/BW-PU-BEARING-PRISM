# BW-PU-BEARING-PRISM

**6203 Kinematic Order-Envelope Physics, Dual-Phase Motor-Current MCSA, Multi-Band SE-ResNet, and Mondrian Conformal Triage on Official Paderborn Real-Damage Bearings**

- **Author:** Theo Coleman (BespokeWorks AI Ltd, Birmingham, United Kingdom)
- **Website:** `https://bespokeworks.ai`
- **Preprint (Paper #257, CC-BY-4.0):** [BW_PU_BEARING_PRISM_PREPRINT.pdf](BW_PU_BEARING_PRISM_PREPRINT.pdf)
- **Benchmark:** Official Paderborn University `KAt-DataCenter` Real-Damage Bearing Fault Diagnosis (`Lessmeier et al., PHME 2016`: ALL `60` verbatim `64 kHz` `.mat` recordings SHA-256 pinned in `data/manifest_pu_bearing_sha256.json`: `15` canonical real accelerated-lifetime bearings [`5` Healthy, `5` Real-OR, `5` Real-IR] x ALL `4` official operating conditions = `1,800` 3-ch `64 kHz` windows -> `3,600` zero-label evals/model across Protocol A 4-Fold `LOCO` and Protocol B 5-Fold `LOBO` with `0%` bearing overlap).

## Headline Results (3,600 Zero-Label Evals / Model)

| Model (3,600 Unseen Evals) | LOCO MF1 | LOBO MF1 | Comb MF1 | Comb LL | Comb ECE | 3.6k NLL vs PRISM (p) |
|---|---:|---:|---:|---:|---:|---:|
| Ablation (No-MCSA-Current) | 93.71% | 62.06% | 77.88% | 0.5582 | 0.0388 | 1922W-1678L (5.44e-02) |
| Ablation (Tabular-Only) | 93.48% | 61.02% | 77.25% | 0.6254 | 0.0516 | 2566W-1034L (5.90e-99) |
| **BW-PU-BEARING-PRISM** | **93.66%** | **60.05%** | **76.85%** | **0.5732** | **0.0486** | - |
| OrderEnvelope-SE-ResNet | 87.19% | 65.27% | 76.23% | 0.6146 | 0.0929 | 2032W-1568L (8.06e-03) |
| Ablation (No-OrderPhysics) | 94.64% | 57.33% | 75.99% | 0.6213 | 0.0595 | 1657W-1943L (2.39e-04) |
| Vanilla-1D-CNN | 81.78% | 66.12% | 73.95% | 0.8371 | 0.1227 | 2061W-1539L (1.44e-12) |
| CatBoost-Raw | 89.33% | 55.12% | 72.23% | 0.7732 | 0.1622 | 2757W-843L (5.67e-129) |
| XGBoost-Raw | 89.02% | 52.89% | 70.96% | 0.7795 | 0.1535 | 2531W-1069L (1.32e-96) |
| LightGBM-Raw | 88.10% | 52.16% | 70.13% | 0.8663 | 0.1674 | 2447W-1153L (2.07e-81) |

![BW-PU-BEARING-PRISM Dashboard](results/bw_pu_bearing_prism_dashboard.png)

## Reproducing Offline Replay & Full Benchmark

1. Verify offline float64 NPZ replay, null control, and hygiene:
   ```bash
   pip install -r requirements.txt
   pytest -v test_pu_bearing_op16.py -k "not test_1 and not test_2"
   ```
2. To run the full 60-file benchmark from raw data, run `python pu_bearing_data.py` (downloads & verifies all 60 SHA-256 digests against `data/manifest_pu_bearing_sha256.json`), then:
   ```bash
   python run_pu_bearing_prism.py
   python generate_pu_bearing_report_and_plots.py
   pytest -v test_pu_bearing_op16.py
   ```
