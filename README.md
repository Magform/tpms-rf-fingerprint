# TPMS RF fingerprinting

Specific emitter identification (RF fingerprinting) of car TPMS sensors. We test whether randomizing or removing the TPMS ID would stop the tracking of cars, and find that it would not be enough, because the radio of each sensor has a fingerprint (mainly its carrier frequency offset, FSK deviation and symbol rate) that can be recognized later.

Course project for Cyber-Physical Systems and IoT Security, University of Padova, by Nicolas Ferraresso and Dante Geretto. The report is [report/main.pdf](report/main.pdf).

The receiver is a USRP B200 on a Raspberry Pi 5, left at a fixed spot next to a street. It decodes the sensors with rtl_433, stores the raw I/Q samples of every burst and calibrates its frequency error against LTE base stations instead of an external reference clock.

## Data

The raw data cover 32 capture sessions recorded between 14 and 18 November 2026 (73 h). In the decoded files, sensor IDs are replaced by aliases such as `Ford:S001` (protocol family and a running number).

A burst is labelled only if its stored I/Q samples decode again with rtl_433 (replay, `-Y minlevel=-50`) with a valid CRC or checksum, and, when the live decode of the same burst exists, both name the same sensor. 137 of the 147 stored bursts are labelled this way (63 sensors), and the 5 bursts with only a live decode are kept in the `label_live` column for a sensitivity analysis.

## Capture

`pi/setup.sh` installs the capture service (`pi/capture_daemon.py`) on the Raspberry Pi, and `pi/monitor.py` serves a status page for checking it from a phone. `lte_cal.py` measures the receiver error from LTE carriers, and `car_rf.py` holds the rtl_433 command line, which can also run the capture from a laptop.

## Reproduce

```sh
pip install -r requirements.txt          # plus rtl_433 25.12 for the replay labels
python3 run_analysis.py                  # features of every burst, in results/analysis/
python3 analysis_explore.py              # feature ranking
python3 analysis_classify.py             # verification and identification (~10 min, random forest)
python3 analysis_openset.py              # open set (~2 min)
python3 analysis_collision.py            # simulation of the number of cars and wheels heard
python3 analysis_cars.py                 # wheels per passage, same-car pairs, temperature
python3 analysis_synthetic.py            # validation of the estimators on synthetic bursts
jupyter nbconvert --to notebook --execute --inplace results/analysis/TPMS_analysis.ipynb
python3 report/figures/make_figures.py   # figures and report/figures/numbers.tex
cd report && latexmk -pdf main.tex
```

## Main results

- The FSK carrier is estimated with a decision-directed phase fit that does not depend on the payload, and the OOK carrier over the whole 17-30 ms frame. On synthetic bursts both are unbiased within 0.1 Hz.
- Within a session the CFO of a sensor repeats with a median std of 8.9 Hz (FSK) and 4.9 Hz (ASK), against a spread of 8.1 kHz across sensors. Within a protocol family the spread across sensors is 83 times the spread within a session for the CFO, 34 times for the deviation and 21 times for the chip rate.
- Verification on CFO, deviation and chip rate, with impostors of the same family, gives an EER of 2.3 % within a session and 1.9 % across days (95 % intervals 0-7.5 % and 0-4.8 %).
- A standardized nearest centroid on the same features identifies 99.1 % (107/108) of the bursts in leave one burst out and 23/23 across days. 1-NN does as well, and a random forest does worse (81.5 % on the same features, 67.6 % on six features).
- Only 3 sensors were heard on two days, with CFO changes of 24, 44 and 185 Hz. The CFO of another sensor moved by 796 Hz between frames reporting 20 and 14 degC, and accepting the live-only labels adds it as a fourth sensor, which raises the EER across days to 6.1 %.
- From a single burst, telling a known sensor from a new one gives an open set EER of 3.7 % within a session and 9.2 % across days. Two of the seven other scorers in `analysis_openset.py` (Mahalanobis and likelihood ratio with an SNR-dependent variance) never have a higher EER, and the likelihood ratio reaches 3.5 % across days, but with eight scorers tried on only 3 sensors heard across days the report keeps the nearest centroid.
- In simulation one wheel collides quickly (68 % misidentification among 50 cars at 200 Hz noise) and two or more wheels keep the rate low, but in our recordings one receiver heard a single wheel in 74 % of the passages and never all four.

## Ethics

We only received what the sensors broadcast in public and did not try to identify any car or owner. The decoded files use aliases, but the raw I/Q samples still contain the real IDs, so together with the times at which each sensor was heard the data are pseudonymous and can be personal data under the GDPR. We publish them only to make this course project reproducible.

## Use of AI tools

We used an AI assistant (Claude, by Anthropic) to review the analysis, to write and refactor parts of the code and of the figure scripts, and to edit the text of the report and of this README. We checked the code and the results ourselves and take responsibility for them.
