# Capture sessions

Folder names come from the Pi clock at boot, which is wrong when it boots unsynced; `real_start` is corrected from the clock jump in pi_log.csv.

| session | real_start | real_end | minutes | clock | clean_stop | power | cal_n | cal_ppm | b200_temp | segments | bursts | packages | sensors | known_ids | separability |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| session_20261114_164309 | 2026-11-14 16:43 | 2026-11-14 17:18 | 36 | synced | no (power cut / killed) | ok | 3 | +1.970..+2.008 | 35.5..41.1 C | 3 | 0 | 0 | 0 | - |  |
| session_20261114_171905 | 2026-11-14 17:22 | 2026-11-14 22:37 | 316 | jump +0.1 h at min 161 | yes | ok | 22 | +1.952..+1.997 | 37.3..39.0 C | 21 | 42 | 43 | 19 | - | 90% of 29 bursts from sensors heard >= 2 times (6 single-burst sensors only act as distractors) |
| session_20261114_223813 | 2026-11-14 22:38 | 2026-11-14 22:42 | 4 | unsynced (no jump seen) | no (power cut / killed) | ok | 1 | +1.969..+1.969 | 36.7..36.7 C | 1 | 0 | 0 | 0 | - |  |
| session_20261114_224114 | 2026-11-14 23:42 | 2026-11-14 23:43 | 2 | jump +1.0 h at min 1 | yes | ok | 1 | +1.957..+1.957 | 28.8..28.8 C | 6 | 0 | 0 | 0 | - |  |
| session_20261114_234459 | 2026-11-14 23:44 | 2026-11-14 23:45 | 2 | synced | no (power cut / killed) | ok | 1 | +1.931..+1.931 | 29.9..29.9 C | 1 | 0 | 0 | 0 | - |  |
| session_20261114_234718 | 2026-11-15 09:38 | 2026-11-15 16:49 | 432 | jump +9.9 h at min 30 | no (power cut / killed) | ok | 29 | +1.928..+2.001 | 28.5..41.1 C | 29 | 15 | 16 | 7 | - | 100% of 12 bursts from sensors heard >= 2 times (2 single-burst sensors only act as distractors) |
| session_20261115_164634 | 2026-11-15 16:50 | 2026-11-15 17:01 | 12 | jump +0.1 h at min 2 | yes | under-voltage NOW, throttled, under-voltage occurred, throttling occurred | 3 | +1.979..+2.011 | 39.3..40.2 C | 2 | 0 | 0 | 0 | - |  |
| session_20261115_170248 | 2026-11-15 17:04 | 2026-11-15 18:20 | 77 | jump +0.0 h at min 1 | no (power cut / killed) | ok | 6 | +1.971..+1.993 | 36.7..39.3 C | 6 | 1 | 1 | 1 | - | n/a |
| session_20261115_181650 | 2026-11-15 18:31 | 2026-11-15 18:42 | 12 | jump +0.3 h at min 1 | yes | under-voltage occurred, throttling occurred | 2 | +1.981..+2.000 | 33.5..40.2 C | 3 | 0 | 0 | 0 | - |  |
| session_20261115_183934 | 2026-11-15 18:39 | 2026-11-15 18:39 | 1 | unsynced (no jump seen) | no (power cut / killed) | under-voltage NOW, throttled, under-voltage occurred, throttling occurred | 0 | - | - | 1 | 0 | 0 | 0 | - |  |
| session_20261115_184256 | 2026-11-15 18:42 | 2026-11-15 18:42 | 1 | synced | no (power cut / killed) | under-voltage occurred, throttling occurred | 1 | +2.014..+2.014 | 40.2..40.2 C | 1 | 0 | 0 | 0 | - |  |
| session_20261115_184455 | 2026-11-15 19:34 | 2026-11-16 12:31 | 1018 | jump +0.8 h at min 1 | no (power cut / killed) | ok | 68 | +1.967..+2.041 | 32.3..41.9 C | 68 | 27 | 27 | 11 | - | 96% of 23 bursts from sensors heard >= 2 times (3 single-burst sensors only act as distractors) |
| session_20261116_122839 | 2026-11-16 12:37 | 2026-11-16 13:33 | 57 | jump +0.2 h at min 1 | no (power cut / killed) | under-voltage occurred, throttling occurred | 5 | +1.967..+2.017 | 36.7..51.3 C | 5 | 0 | 0 | 0 | - |  |
| session_20261116_133005 | 2026-11-16 13:30 | 2026-11-16 13:47 | 18 | unsynced (no jump seen) | no (power cut / killed) | under-voltage occurred, throttling occurred | 2 | +1.994..+1.996 | 35.8..44.6 C | 2 | 0 | 0 | 0 | - |  |
| session_20261116_134515 | 2026-11-16 17:36 | 2026-11-16 17:48 | 13 | jump +3.9 h at min 1 | no (power cut / killed) | under-voltage occurred, throttling occurred | 2 | +1.987..+1.990 | 31.4..32.0 C | 2 | 0 | 0 | 0 | - |  |
| session_20261116_174602 | 2026-11-16 17:50 | 2026-11-16 17:55 | 6 | jump +0.1 h at min 1 | no (power cut / killed) | under-voltage occurred, throttling occurred | 1 | +2.017..+2.017 | 40.8..40.8 C | 1 | 0 | 0 | 0 | - |  |
| session_20261116_175439 | 2026-11-16 17:58 | 2026-11-16 18:36 | 39 | jump +0.1 h at min 8 | no (power cut / killed) | under-voltage NOW, throttled, under-voltage occurred, throttling occurred | 3 | +2.002..+2.013 | 41.6..48.4 C | 3 | 3 | 3 | 2 | - | 100% of 2 bursts from sensors heard >= 2 times (1 single-burst sensors only act as distractors) |
| session_20261116_183644 | 2026-11-16 18:38 | 2026-11-17 09:32 | 895 | jump +0.1 h at min 47 | no (power cut / killed) | ok | 59 | +1.953..+2.047 | 37.0..45.4 C | 59 | 21 | 22 | 12 | - | 86% of 14 bursts from sensors heard >= 2 times (6 single-burst sensors only act as distractors) |
| session_20261117_093043 | 2026-11-17 09:34 | 2026-11-17 09:38 | 5 | jump +0.1 h at min 1 | yes | under-voltage occurred, throttling occurred | 2 | +2.004..+2.018 | 35.8..38.4 C | 1 | 0 | 0 | 0 | - |  |
| session_20261117_093903 | 2026-11-17 09:39 | 2026-11-17 09:40 | 2 | unsynced (no jump seen) | no (power cut / killed) | under-voltage occurred, throttling occurred | 1 | +2.003..+2.003 | 37.3..37.3 C | 1 | 0 | 0 | 0 | - |  |
| session_20261117_094041 | 2026-11-17 09:42 | 2026-11-17 12:45 | 184 | jump +0.0 h at min 183 | no (power cut / killed) | ok | 13 | +1.992..+2.019 | 37.0..39.3 C | 13 | 1 | 1 | 1 | - | n/a |
| session_20261117_124552 | 2026-11-17 12:47 | 2026-11-17 13:39 | 53 | jump +0.0 h at min 1 | no (power cut / killed) | under-voltage occurred, throttling occurred | 4 | +1.981..+2.009 | 36.7..48.7 C | 4 | 8 | 8 | 4 | - | 100% of 7 bursts from sensors heard >= 2 times (1 single-burst sensors only act as distractors) |
| session_20261117_133932 | 2026-11-17 14:25 | 2026-11-17 14:42 | 18 | jump +0.8 h at min 14 | no (power cut / killed) | ok | 2 | +1.995..+2.000 | 33.2..42.2 C | 2 | 0 | 0 | 0 | - |  |
| session_20261117_144201 | 2026-11-17 14:42 | 2026-11-17 15:16 | 34 | unsynced (no jump seen) | no (power cut / killed) | ok | 3 | +1.985..+2.004 | 41.3..44.6 C | 3 | 9 | 10 | 2 | - | 100% of 9 bursts from sensors heard >= 2 times (0 single-burst sensors only act as distractors) |
| session_20261117_151735 | 2026-11-17 15:17 | 2026-11-17 17:11 | 115 | unsynced (no jump seen) | no (power cut / killed) | ok | 8 | +1.993..+2.011 | 39.3..44.6 C | 8 | 2 | 2 | 1 | - | n/a |
| session_20261117_170832 | 2026-11-17 17:15 | 2026-11-17 17:26 | 12 | jump +0.1 h at min 1 | no (power cut / killed) | ok | 2 | +1.993..+2.000 | 42.2..44.3 C | 2 | 2 | 2 | 2 | - | n/a |
| session_20261117_172404 | ? | ? | 0 | unsynced (no jump seen) | no (power cut / killed) | ok | 0 | - | - | 0 | 0 | 0 | 0 | - |  |
| session_20261117_172406 | 2026-11-17 17:29 | 2026-11-17 18:17 | 49 | jump +0.1 h at min 1 | no (power cut / killed) | ok | 4 | +1.990..+1.999 | 41.1..44.0 C | 4 | 11 | 11 | 7 | - | 100% of 6 bursts from sensors heard >= 2 times (5 single-burst sensors only act as distractors) |
| session_20261117_181644 | 2026-11-17 18:16 | 2026-11-18 09:11 | 894 | unsynced (no jump seen) | no (power cut / killed) | ok | 59 | +1.981..+2.048 | 39.9..43.7 C | 59 | 5 | 5 | 2 | - | 100% of 4 bursts from sensors heard >= 2 times (1 single-burst sensors only act as distractors) |
| session_20261118_090920 | 2026-11-18 09:13 | 2026-11-18 09:46 | 34 | jump +0.1 h at min 3 | no (power cut / killed) | ok | 3 | +1.974..+2.008 | 40.2..42.2 C | 3 | 0 | 0 | 0 | - |  |
| session_20261118_094542 | 2026-11-18 17:53 | 2026-11-18 17:55 | 3 | jump +8.1 h at min 1 | no (power cut / killed) | ok | 0 | - | - | 8 | 0 | 0 | 0 | - |  |
| session_20261118_175526 | 2026-11-18 17:55 | 2026-11-18 18:05 | 10 | unsynced (no jump seen) | no (power cut / killed) | ok | 0 | - | - | 15 | 0 | 0 | 0 | - |  |
