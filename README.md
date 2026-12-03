# TPMS RF fingerprinting

Project: **specific-emitter identification (RF-DNA) of car TPMS sensors**.
The goal is to show that randomising TPMS IDs would not stop tracking, because each sensor's radio hardware has a fingerprint (mainly its carrier-frequency offset and FSK deviation) that can be recognised again on a different day.

Hardware: USRP B200 + Raspberry Pi 5 (headless capture), rtl_433 for decoding, receiver calibration from LTE base stations (no external reference clock).

## Layout

| Path | What it is |
|---|---|
| `rf_dna.py` | feature extraction from raw bursts (CFO, deviation, OBW, rise, drift...), calibration, `analyze`, `inspect`, `synth` |
| `run_analysis.py` | rebuilds everything in `results/analysis/` from the raw data in one go |
| `analysis_explore.py` | ranks candidate features (between/within-sensor ratio) |
| `analysis_collision.py` | Monte-Carlo mis-ID rate vs population size, single wheel vs 4-wheel car |
| `analysis_classify.py` | random forest + importances (A), verification EER (B), recommended **nearest-centroid** classifier (C) |
| `analysis_openset.py` | open set evaluation (known sensor or new car?): nearest centroid with rejection threshold against seven open set alternatives, and the open set simulation for a single wheel and for the whole car |
| `car_rf.py` | rtl_433 + B200 capture pipeline |
| `lte_cal.py` | receiver ppm calibration from LTE cells |
| `pi/` | headless Pi deployment (systemd service, setup, low-power mode, phone status page) |
| `results/tpms_data/` | raw capture sessions (rtl_433 decodes, raw I/Q `.cs16` bursts, Pi logs, calibration) |
| `results/analysis/` | generated outputs (do not edit; rerun the pipeline) + `TPMS_analysis.ipynb`, the whole analysis in one notebook |

## Reproduce

```sh
pip install -r requirements.txt        # rtl_433 must be on PATH for burst replay
python3 run_analysis.py
python3 analysis_explore.py
python3 analysis_collision.py
python3 analysis_classify.py
python3 analysis_openset.py
```

## Key results (current data)

- 147 bursts in total, 95 of them from 27 sensors heard at least twice, plus 4 sensors heard in more than one session.
- Verification EER (CFO + deviation): **4.3 % same-session, 4.4 % across days**.
- Best classifier: standardised **nearest centroid on CFO + deviation**. It beat
  1-NN, LDA, SVM, logistic regression, random forest, extra trees and gradient
  boosting. Adding more features or using more flexible models made the
  across-day results worse.
- Whole-car (4-wheel) matching stays reliable at scale where single-wheel CFO collides.
- Open set (known sensor or new car?) is the weak spot. From a single burst the open set EER is **28 to 31 % within a session and 29 to 43 % across days**, and none of seven open set alternatives is consistently better. In simulation, deciding per car (4 wheels) brings it to about 2 % among 50 cars.
