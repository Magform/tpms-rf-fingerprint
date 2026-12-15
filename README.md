# TPMS RF fingerprinting

Specific emitter identification (RF fingerprinting) of car TPMS sensors. We test whether randomizing or removing the TPMS ID would stop car tracking. It would not be enough, because each sensor's radio hardware has a fingerprint (mainly its carrier frequency offset, FSK deviation and symbol rate) that can be recognized again later.

Course project for Cyber-Physical Systems and IoT Security, University of Padova, by Nicolas Ferraresso and Dante Geretto. The report is [report/main.pdf](report/main.pdf).

Hardware: USRP B200 and Raspberry Pi 5 (headless capture at a fixed spot next to a street), rtl_433 for decoding, and receiver calibration from LTE base stations (no external reference clock).

## Data

The raw data cover 32 capture sessions recorded between 14 and 18 November 2026 (73 h). In the decoded files, sensor IDs are replaced by aliases such as `Ford:S001` (protocol family and a running number).

A burst is labelled only if its stored I/Q samples decode again with rtl_433 (replay, `-Y minlevel=-50`) with a valid CRC or checksum, and, when the live decode of the same burst exists, both name the same sensor. 137 of the 147 stored bursts are labelled this way (63 sensors); the 5 bursts with only a live decode are kept in the `label_live` column for a sensitivity analysis.

## Reproduce

```sh
pip install -r requirements.txt          # plus rtl_433 25.12 for the replay labels
python3 run_analysis.py                  # features of every burst -> results/analysis/
python3 analysis_explore.py              # feature ranking
python3 analysis_classify.py             # verification and identification (~10 min, random forest)
python3 analysis_openset.py              # open set (~2 min)
python3 analysis_collision.py            # simulation: number of cars and wheels heard
python3 analysis_cars.py                 # wheels per passage, same-car pairs, temperature
python3 analysis_synthetic.py            # validation of the estimators on synthetic bursts
jupyter nbconvert --to notebook --execute --inplace results/analysis/TPMS_analysis.ipynb
python3 report/figures/make_figures.py   # figures and report/figures/numbers.tex
cd report && latexmk -pdf main.tex
```

## Main results

- Feature estimation: the FSK carrier is estimated with a decision-directed phase fit, which does not depend on the payload, and an OOK carrier over the whole 17-30 ms frame. On synthetic bursts both are unbiased within 0.1 Hz.
- Repeatability within a session: median CFO std 8.9 Hz (FSK) and 4.9 Hz (ASK), against a spread of 8.1 kHz across sensors. Within a protocol family the spread across sensors is 83 times the spread within a session for the CFO, 34 times for the deviation and 21 times for the chip rate.
- Verification on CFO, deviation and chip rate, impostors of the same family: EER 2.3 % within a session and 1.9 % across days (95 % intervals 0-7.5 % and 0-4.8 %).
- Identification, standardized nearest centroid on CFO, deviation and chip rate: 99.1 % (107/108) leave one burst out, 23/23 across days. 1-NN does as well, and a random forest does worse (81.5 % on the same features, 67.6 % on six features).
- Across days only 3 sensors were heard twice (CFO changes of 24, 44 and 185 Hz). The CFO of one sensor moved by 796 Hz between frames reporting 20 and 14 degC. Accepting live-only labels adds it as a fourth sensor, and the cross-day EER rises to 6.1 %.
- Open set from a single burst: EER 3.7 % within a session and 9.2 % across days. Two of the seven alternative scorers in `analysis_openset.py` (Mahalanobis and likelihood ratio with an SNR-dependent variance) never have a higher EER, and the likelihood ratio reaches 3.5 % across days. With eight scorers tried on only 3 sensors heard across days, the report keeps the nearest centroid.
- Simulation: one wheel collides quickly (68 % misidentification among 50 cars at 200 Hz noise), two or more wheels keep it low, but in our recordings one receiver heard a single wheel in 74 % of the passages and never all four.
