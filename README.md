# TPMS RF fingerprinting

Specific emitter identification (RF-DNA) of car TPMS sensors. We test whether randomizing or removing the TPMS ID would stop car tracking. It would not be enough, because each sensor's radio hardware has a fingerprint (mainly its carrier frequency offset and FSK deviation) that can be recognized again on a different day.

Course project for Cyber-Physical Systems and IoT Security, University of Padova, by Nicolas Ferraresso and Dante Geretto. The report is [report/main.pdf](report/main.pdf).

Hardware: USRP B200 and Raspberry Pi 5 (headless capture), rtl_433 for decoding, and receiver calibration from LTE base stations (no external reference clock).

## Data

The raw data covers 32 capture sessions recorded between 14 and 18 November 2026 near parked cars. In the decoded files, sensor IDs are replaced by labels such as `Ford:S001` (protocol family and a running number). The raw I/Q bursts still contain the transmitted IDs, because rtl_433 can decode them again.

## Reproduce

```sh
pip install -r requirements.txt
python3 run_analysis.py
python3 analysis_explore.py
python3 analysis_collision.py
python3 analysis_classify.py
python3 analysis_openset.py
jupyter nbconvert --to notebook --execute --inplace results/analysis/TPMS_analysis.ipynb
python3 report/figures/make_figures.py
cd report && latexmk -pdf main.tex
```

Run the commands from the repository root. The committed outputs in `results/analysis/` are the ones used in the report. On our latest check (Python 3.14, numpy 2.5.4, scipy 1.18.1, pandas 2.3.3, matplotlib 3.11.2, rtl_433 25.12) rerunning `run_analysis.py` moved some CFO estimates by a few Hz. The verification EER and the nearest centroid accuracies stayed the same, but secondary numbers such as the random forest accuracy and some open set EERs moved by one or two points.

## Key results (current data)

- 147 bursts in total, 95 of them from 27 sensors heard at least twice, plus 4 sensors heard in more than one session.
- Verification EER (CFO and deviation): **4.3 % same session, 4.4 % across days**.
- Best classifier: standardized **nearest centroid on CFO and deviation**. It beat 1-NN, LDA, SVM, logistic regression, random forest, extra trees and gradient boosting. Adding more features or using more flexible models made the results across days worse.
- Whole car (4-wheel) matching stays reliable at scale where single wheel CFO collides.
- Open set (known sensor or new car?) is the weak spot. From a single burst the open set EER is **28 to 31 % within a session and 29 to 43 % across days**, and none of seven open set alternatives is consistently better. In simulation, deciding per car (4 wheels) brings it to 5.8 % among 50 cars with the largest noise we measured (500 Hz), against 88 % for a single wheel.
