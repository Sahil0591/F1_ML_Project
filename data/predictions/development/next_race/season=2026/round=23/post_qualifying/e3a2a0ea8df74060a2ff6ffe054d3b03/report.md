# Development prediction: Abu Dhabi Grand Prix

> **DEVELOPMENT ONLY. Winner and podium models have not passed the frozen Gold selection gates, and nothing here has prospective confirmation. These are not validated race or championship forecasts.**

## Run

| Field | Value |
| --- | ---: |
| Race | Abu Dhabi Grand Prix (season=2026/round=23) |
| Circuit | Yas Marina Circuit (`yas_marina`, from the schedule circuit identifier, not the event title) |
| Race start (UTC) | 2026-12-06T13:00:00+00:00 |
| Cutoff contract | `post_qualifying` |
| prediction_timestamp_utc | 2026-12-06T01:22:08.892842+00:00 |
| First practice (UTC) | 2026-12-04T09:30:00+00:00 |
| Qualifying (UTC) | 2026-12-05T14:00:00+00:00 |
| Schedule observed at (UTC) | 2026-12-06T01:22:04.639450+00:00 |
| Gold dataset | `dataset-19744c402b0b9f0bd4ee14252300eab641824166b3f6448d624f549cf070abb9` |
| DNF dataset | `dataset-0167e4f11fe27ba2a10dce7787d66b1b580499ea28c43f0f22a279bad152566a` (1650 audited labels) |
| Feature contract | cutoff-contracts-v3 |
| Evaluation protocol | gold-cutoff-specific-v3 (`c3fc3c0cd48b`) |
| Evidence tier | training Gold, snapshot Development |
| Model run ID | `e3a2a0ea8df74060a2ff6ffe054d3b03` |
| Primary development model | `ensemble_all` (logistic_pl, ridge_pl, pl_regression, hist, xgboost, lightgbm, catboost) |
| Baseline | logistic winner/podium with Ridge finish order |
| Experimental boosting model | `xgboost` |
| DNF model | `logistic` |
| Roster source | certified_capture |
| Execution device | cpu |
| Race draws, seed | 65536, 42 |

Note: practice predictors use FIA practice 3 classification document 32, published by 2026-12-05T11:47:00+00:00.

## Checks

Mathematical coherence and leakage checks: all passed.

Development quality (sharpness against the same model's historical out-of-fold forecasts): **pass**.

Coherent probabilities are not necessarily well calibrated. Calibration evidence is the historical out-of-fold section below.

## Out-of-distribution status

Status: **in_distribution**.
- Circuit `yas_marina` unseen in training: no (27 training circuits).
- Feature range violations: 8; novel missing-value patterns: 0; drivers beyond the 99th percentile nearest-row distance: 0.
- Unseen-circuit calibration: no member's unseen-circuit rule beat shared calibration out of fold, so shared calibration is used.

## Race probabilities

Small values keep their precision; `0 of 65536 draws` means the event never occurred in the joint draws. Logistic is the baseline; the experimental column is the best single boosting candidate. Expected averages every draw, with retirements placed last; clean race is the same draws with no retirements, so it reads as a finishing position.

| Driver | Team | Win | Podium | DNF | Expected | Clean race | 80% range | Logistic win | xgboost win |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| antonelli | mercedes | 41.5% | 81.4% | 6.1% | 3.21 | 2.35 | P1-P5 | 54.2% | 38.7% |
| max_verstappen | red_bull | 18.4% | 60.3% | 7.3% | 4.26 | 3.34 | P1-P7 | 14.9% | 18.3% |
| russell | mercedes | 12.7% | 48.9% | 7.0% | 4.65 | 3.84 | P1-P7 | 6.6% | 15.3% |
| hadjar | red_bull | 11.7% | 41.3% | 5.5% | 4.90 | 4.38 | P1-P8 | 16.6% | 14.7% |
| norris | mclaren | 5.9% | 26.2% | 10.0% | 6.14 | 5.09 | P2-P16 | 3.1% | 3.8% |
| piastri | mclaren | 5.0% | 22.1% | 8.0% | 6.00 | 5.22 | P2-P9 | 3.9% | 5.1% |
| hamilton | ferrari | 1.9% | 9.1% | 9.2% | 7.27 | 6.56 | P4-P14 | 0.4% | 1.9% |
| leclerc | ferrari | 0.8% | 3.7% | 11.0% | 8.48 | 7.74 | P5-P17 | 0.08% | 0.9% |
| lindblad | rb | 0.3% | 0.8% | 10.3% | 10.25 | 10.04 | P7-P17 | 0.043% | 0.2% |
| lawson | rb | 0.3% | 0.9% | 10.3% | 10.31 | 10.13 | P7-P17 | 0.1% | 0.1% |
| gasly | alpine | 0.2% | 0.5% | 14.4% | 12.44 | 12.38 | P9-P19 | 0.0044% | 0.098% |
| hulkenberg | audi | 0.2% | 0.6% | 14.8% | 11.96 | 11.72 | P9-P19 | 0.01% | 0.096% |
| colapinto | alpine | 0.2% | 0.5% | 18.4% | 13.22 | 12.99 | P9-P20 | 0.0051% | 0.067% |
| bortoleto | audi | 0.2% | 0.4% | 21.3% | 14.01 | 13.80 | P10-P20 | 0.0014% | 0.096% |
| bearman | haas | 0.1% | 0.5% | 18.7% | 14.21 | 14.38 | P10-P20 | 0.0048% | 0.07% |
| perez | cadillac | 0.1% | 0.4% | 34.0% | 18.72 | 20.19 | P15-P22 | 1.7e-06% | 0.07% |
| sainz | williams | 0.1% | 0.4% | 19.6% | 15.35 | 16.00 | P12-P20 | 0.00049% | 0.09% |
| albon | williams | 0.1% | 0.4% | 25.6% | 16.18 | 16.66 | P12-P21 | 0.00043% | 0.087% |
| rafael_camara | haas | 0.1% | 0.5% | 18.0% | 16.43 | 17.78 | P13-P21 | 0.00013% | 0.09% |
| stroll | aston_martin | 0.1% | 0.4% | 36.2% | 18.40 | 19.42 | P15-P22 | 1.5e-06% | 0.075% |
| bottas | cadillac | 0.1% | 0.4% | 35.2% | 18.68 | 20.02 | P15-P22 | 1.9e-05% | 0.076% |
| alonso | aston_martin | 0.1% | 0.3% | 31.8% | 17.93 | 18.98 | P14-P22 | 4.4e-06% | 0.079% |

## Predicted finishing order

P1 to P22 by clean-race expected position (the same draws with no retirements). This is a modelled order, not an FIA classification; the win and podium probabilities above say how likely each place really is.

| Pos | Driver | Team | Clean race expected | Clean race most likely | Expected with retirements | Win |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| P1 | antonelli | mercedes | 2.35 | P1 | 3.21 | 41.5% |
| P2 | max_verstappen | red_bull | 3.34 | P2 | 4.26 | 18.4% |
| P3 | russell | mercedes | 3.84 | P4 | 4.65 | 12.7% |
| P4 | hadjar | red_bull | 4.38 | P4 | 4.90 | 11.7% |
| P5 | norris | mclaren | 5.09 | P6 | 6.14 | 5.9% |
| P6 | piastri | mclaren | 5.22 | P6 | 6.00 | 5.0% |
| P7 | hamilton | ferrari | 6.56 | P7 | 7.27 | 1.9% |
| P8 | leclerc | ferrari | 7.74 | P8 | 8.48 | 0.8% |
| P9 | lindblad | rb | 10.04 | P9 | 10.25 | 0.3% |
| P10 | lawson | rb | 10.13 | P10 | 10.31 | 0.3% |
| P11 | hulkenberg | audi | 11.72 | P11 | 11.96 | 0.2% |
| P12 | gasly | alpine | 12.38 | P12 | 12.44 | 0.2% |
| P13 | colapinto | alpine | 12.99 | P13 | 13.22 | 0.2% |
| P14 | bortoleto | audi | 13.80 | P14 | 14.01 | 0.2% |
| P15 | bearman | haas | 14.38 | P15 | 14.21 | 0.1% |
| P16 | sainz | williams | 16.00 | P16 | 15.35 | 0.1% |
| P17 | albon | williams | 16.66 | P17 | 16.18 | 0.1% |
| P18 | rafael_camara | haas | 17.78 | P19 | 16.43 | 0.1% |
| P19 | alonso | aston_martin | 18.98 | P20 | 17.93 | 0.1% |
| P20 | stroll | aston_martin | 19.42 | P20 | 18.40 | 0.1% |
| P21 | bottas | cadillac | 20.02 | P22 | 18.68 | 0.1% |
| P22 | perez | cadillac | 20.19 | P22 | 18.72 | 0.1% |

## DNF

| DNF model | Audited labels | Brier | Log loss | ECE | Mean within-race SD |
| --- | ---: | ---: | ---: | ---: | ---: |
| prior | 1650 | 0.1114 | 0.3823 | 0.0192 | 0.0000 |
| logistic | 1650 | 0.1104 | 0.3980 | 0.0301 | 0.0497 |
| hist | 1650 | 0.1116 | 0.3880 | 0.0447 | 0.0633 |

DNF probabilities differ by driver through audited reliability features.

## Historical evidence for this cutoff

Frozen protocol gold-cutoff-specific-v3 on 99 chronological outer Gold races, calibrated and selected only on earlier races, with this run's unavailable predictors hidden. Lower is better except top-1 accuracy.

| Model | Win LL | Win Brier | Top-1 | Podium Brier | Finish MAE | Win ECE | Podium ECE | Winners <1% | Contenders |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ensemble_all | 1.215 | 0.584 | 0.64 | 0.0704 | 2.63 | 0.021 | 0.014 | 0 | 5.37 |
| selected_pipeline | 1.224 | 0.585 | 0.60 | 0.0717 | 2.65 | 0.011 | 0.022 | 1 | 4.49 |
| logistic_pl | 1.409 | 0.634 | 0.52 | 0.0762 | 2.86 | 0.006 | 0.017 | 2 | 4.66 |
| ridge_pl | 1.169 | 0.577 | 0.59 | 0.0730 | 2.63 | 0.011 | 0.024 | 1 | 3.89 |
| pl_regression | 1.708 | 0.718 | 0.42 | 0.0872 | 3.05 | 0.011 | 0.021 | 0 | 7.31 |
| hist | 1.288 | 0.608 | 0.61 | 0.0715 | 2.64 | 0.014 | 0.020 | 1 | 4.27 |
| xgboost | 1.284 | 0.615 | 0.57 | 0.0719 | 2.64 | 0.013 | 0.021 | 1 | 4.60 |
| lightgbm | 1.269 | 0.602 | 0.61 | 0.0720 | 2.63 | 0.014 | 0.021 | 1 | 4.35 |
| catboost | 1.285 | 0.610 | 0.58 | 0.0747 | 2.61 | 0.016 | 0.023 | 2 | 4.82 |
| heuristic | 1.714 | 0.710 | 0.59 | 0.1039 | 2.79 | 0.039 | 0.104 | 0 | 12.76 |
| logistic | 1.472 | 0.644 | 0.52 | 0.0740 | 2.73 | 0.012 | 0.026 | 4 | 3.27 |

Primary minus logistic, race-bootstrap 95% intervals: winner log loss -0.2573 [-0.5008, -0.0485], podium Brier -0.0036 [-0.0076, +0.0004], finish MAE -0.113 [-0.181, -0.043].

Formal task gate for the primary: winner provisional (passes frozen paired thresholds); podium no_selection (paired improvement uncertain); finishing_position provisional (passes frozen paired thresholds). `no_selection` means the primary is a development choice, not a validated model.
Without this run's masking, the protocol evaluation selects `ensemble_all` (`models/experiments/gold/dataset-19744c402b0b9f0bd4ee14252300eab641824166b3f6448d624f549cf070abb9/cutoff_v3/post_qualifying/de08662f298750942a39add56bda889b8fbbb2af26e0b874f2595e942ed3ddc8/evaluation.json`).

## Calibration diagnostics

| Member | Temperature | Prior shrinkage | Source | Uncalibrated win LL | Calibrated win LL |
| --- | ---: | ---: | ---: | ---: | ---: |
| logistic_pl | 1.4 | 0.0 | shared | 1.398 | 1.409 |
| ridge_pl | 1.0 | 0.02 | shared | 1.169 | 1.169 |
| pl_regression | 0.35 | 0.1 | shared | 2.277 | 1.708 |
| hist | 1.0 | 0.02 | shared | 1.255 | 1.288 |
| xgboost | 1.0 | 0.02 | shared | 1.262 | 1.284 |
| lightgbm | 1.0 | 0.02 | shared | 1.248 | 1.269 |
| catboost | 0.7 | 0.05 | shared | 1.316 | 1.285 |

Temperature above 1 flattens a candidate's strengths; prior shrinkage mixes in a DNF-aware uniform race order. Both are fitted on earlier out-of-fold races only. Sigmoid and isotonic recalibration of single marginals were not adopted because they break the joint distribution's coherence; the ensemble mixture is the calibrated ensemble option.

Primary winner reliability curve (out of fold):

| Bin | Driver rows | Mean predicted | Observed |
| --- | ---: | ---: | ---: |
| 0 | 1715 | 0.0113 | 0.0052 |
| 1 | 149 | 0.1449 | 0.0738 |
| 2 | 58 | 0.2422 | 0.3276 |
| 3 | 47 | 0.3517 | 0.4894 |
| 4 | 23 | 0.4405 | 0.6957 |
| 5 | 17 | 0.5395 | 0.6471 |
| 6 | 8 | 0.6411 | 0.8750 |
| 7 | 4 | 0.7339 | 0.7500 |

## Sharpness

| Statistic | Live | Historical median | Historical range | Live percentile |
| --- | ---: | ---: | ---: | ---: |
| winner_entropy | 1.761 | 1.671 | 1.053 to 2.208 | 65% |
| effective_win_contenders | 5.819 | 5.316 | 2.866 to 9.100 | 65% |
| fraction_below_0_1_percent_win | 0.000 | 0.000 | 0.000 to 0.600 | 78% |
| fraction_below_1_percent_podium | 0.636 | 0.500 | 0.000 to 0.682 | 97% |
| maximum_win_probability | 0.415 | 0.406 | 0.214 to 0.769 | 54% |

## Feature drivers

Global effects, not per-driver attributions.

Logistic strength, standardized coefficients:

| Feature | Coefficient |
| --- | ---: |
| qualifying_position | -2.985 |
| driver_elo | 1.080 |
| recent_finish_mean_10 | 0.789 |
| driver_qualifying_mean_any_5 | -0.641 |
| driver_elo_events | -0.580 |
| constructor_points_before_race | -0.566 |
| driver_circuit_finish_mean_missing | -0.526 |
| driver_finish_mean_any_5 | 0.525 |
| constructor_dnf_rate_any_10 | -0.515 |
| best_lap_gap_to_fastest | -0.494 |

xgboost split importance:

| Feature | Share |
| --- | ---: |
| qualifying_position | 0.202 |
| driver_finish_mean_any_5 | 0.157 |
| driver_finish_mean_any_10 | 0.101 |
| driver_points_before_race | 0.078 |
| constructor_elo | 0.057 |
| driver_qualifying_mean_any_5 | 0.030 |
| constructor_points_last_10 | 0.027 |
| session_relative_rank | 0.026 |
| constructor_championship_position | 0.023 |
| constructor_average_finish_last_3 | 0.013 |

## Missing features

| Feature | Drivers missing | Hidden in training | Reasons |
| --- | ---: | ---: | ---: |
| driver_circuit_finish_mean | 2 | no | no_audited_observation_before_cutoff (2) |
| driver_dnf_rate_any_10 | 1 | no | no_audited_observation_before_cutoff (1) |
| sprint_classified | 22 | no | weekend_source_absent (22) |
| sprint_position | 22 | no | weekend_source_absent (22) |
| sprint_qualifying_position | 22 | no | weekend_source_absent (22) |

Weather is not a predictor: no Gold training race has defensible point-in-time forecast evidence yet.

## Development championship

**DEVELOPMENT ONLY.** 100000 simulated seasons over 1000 persistent-strength worlds and 1 remaining sessions. Percentages are rounded to whole points because the model evidence does not support finer precision.

Model uncertainty, separate from Monte Carlo race randomness:

- Form drift: per-race driver strength random-walk variance 0.64 (on the calibrated utility scale), fitted on 666 historical stale-form forecasts up to 8 races ahead. Each simulated world draws one path, so a driver who drifts up stays up for the rest of that world.
- Persistent offset: SD 0.0. The observed within-season residual correlation is 0.024 (95% interval -0.001 to 0.047) against 0.042 expected with no persistent offset, so refreshed form features already carry persistence.
- Parameter uncertainty: bootstrap refits of `ridge_pl` move utilities by 0.416 SD on average. It is part of the out-of-fold errors behind both estimates above, so it is not added again.

| Races ahead | Historical forecasts | Objective without drift | With fitted drift |
| --- | ---: | ---: | ---: |
| 0 | 94 | 3.541 | 3.541 |
| 1 | 89 | 3.692 | 3.656 |
| 2 | 84 | 3.866 | 3.756 |
| 3 | 79 | 3.777 | 3.771 |
| 4 | 74 | 3.898 | 3.867 |
| 5 | 69 | 4.011 | 3.957 |
| 6 | 64 | 4.076 | 4.001 |
| 7 | 59 | 4.130 | 4.000 |
| 8 | 54 | 4.195 | 4.061 |

Monte Carlo: 100000 simulations are not independent estimates of model truth. Title probabilities have Monte Carlo SE at most 0.016, from the 1000 worlds.

### Drivers' championship

| Name | Points now | Expected final | Title | Top 3 | Most likely | Title if strength fixed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| antonelli | 427 | 445 | >99% | >99% | P1 | >99% |
| max_verstappen | 316 | 331 | 0 in simulation | >99% | P2 | 0 in simulation |
| russell | 282 | 296 | 0 in simulation | 83% | P3 | 0 in simulation |
| norris | 274 | 284 | 0 in simulation | 11% | P4 | 0 in simulation |
| hamilton | 275 | 282 | 0 in simulation | 5% | P5 | 0 in simulation |
| leclerc | 256 | 261 | 0 in simulation | 0 in simulation | P6 | 0 in simulation |
| piastri | 182 | 192 | 0 in simulation | 0 in simulation | P7 | 0 in simulation |
| hadjar | 126 | 139 | 0 in simulation | 0 in simulation | P8 | 0 in simulation |
| lawson | 91 | 93 | 0 in simulation | 0 in simulation | P9 | 0 in simulation |
| gasly | 52 | 53 | 0 in simulation | 0 in simulation | P10 | 0 in simulation |
| lindblad | 38 | 40 | 0 in simulation | 0 in simulation | P11 | 0 in simulation |
| colapinto | 35 | 36 | 0 in simulation | 0 in simulation | P12 | 0 in simulation |
| bearman | 23 | 23 | 0 in simulation | 0 in simulation | P13 | 0 in simulation |
| bortoleto | 15 | 15 | 0 in simulation | 0 in simulation | P14 | 0 in simulation |
| hulkenberg | 14 | 15 | 0 in simulation | 0 in simulation | P15 | 0 in simulation |
| sainz | 11 | 11 | 0 in simulation | 0 in simulation | P16 | 0 in simulation |
| alonso | 7 | 7 | 0 in simulation | 0 in simulation | P18 | 0 in simulation |
| ocon | 7 | 7 | 0 in simulation | 0 in simulation | P18 | 0 in simulation |
| albon | 5 | 5 | 0 in simulation | 0 in simulation | P19 | 0 in simulation |
| hirakawa | 1 | 1 | 0 in simulation | 0 in simulation | P21 | 0 in simulation |
| tsunoda | 1 | 1 | 0 in simulation | 0 in simulation | P21 | 0 in simulation |

Unresolved title tie probability: 0 in simulation.

### Constructors' championship

| Name | Points now | Expected final | Title | Top 3 | Most likely | Title if strength fixed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| mercedes | 709 | 741 | >99% | >99% | P1 | >99% |
| ferrari | 531 | 544 | 0 in simulation | >99% | P2 | 0 in simulation |
| red_bull | 456 | 483 | 0 in simulation | 69% | P3 | 0 in simulation |
| mclaren | 456 | 476 | 0 in simulation | 31% | P4 | 0 in simulation |
| rb | 116 | 120 | 0 in simulation | 0 in simulation | P5 | 0 in simulation |
| alpine | 87 | 88 | 0 in simulation | 0 in simulation | P6 | 0 in simulation |
| haas | 31 | 32 | 0 in simulation | 0 in simulation | P7 | 0 in simulation |
| audi | 29 | 30 | 0 in simulation | 0 in simulation | P8 | 0 in simulation |
| williams | 16 | 16 | 0 in simulation | 0 in simulation | P9 | 0 in simulation |
| aston_martin | 7 | 7 | 0 in simulation | 0 in simulation | P10 | 0 in simulation |

Unresolved title tie probability: 0 in simulation.

Candidate-model sensitivity for the WDC leader `antonelli`: ridge_pl >99%, lightgbm >99%, hist >99%.

Assumptions:

- Every remaining event uses its own pre-weekend rows: circuit history, circuit attrition and sprint format change by event; driver form is the form known at the cutoff.
- Each simulated world draws a driver strength random walk across the remaining weekends, with per-race variance validated on stale-form historical forecasts, plus any persistent offset supported by out-of-fold residual correlation.
- Simulated results do not update rolling form features; drift between events is carried by the shared random walk instead.
- Sprints reuse the race model with the audited sprint points table.
- Full-distance tables of the latest audited season rule; shortened races, cancellations and penalties are not simulated.
- Every entered driver is points eligible at their sampled position.
- The current roster races every remaining round.

## Reproduce

```powershell
.\.venv\Scripts\python.exe -m f1_ml_predictor predict-next-race
```
