# E29's break-even (FINDINGS section 35): bench/gn/e29_breakeven.py's output

Declared at b3ba1253 (FINDINGS section 35), before any value here was computed. Post hoc, report only: nothing here changes a registered verdict.

## Reproduction at sigma_O = 0

| Value | Recomputed | Printed | Agrees |
|---|---|---|---|
| E5 P1 P_bar | 0.355834374 | 0.355834374 | yes |
| E5 P1 SD_pool | 0.012122221 | 0.012122221 | yes |
| E5 P1 SE_noise | 0.003239800 | 0.003239800 | yes |
| E5 P2 P_bar | 0.187408298 | 0.187408298 | yes |
| E5 P2 SD_pool | 0.000627531 | 0.000627531 | yes |
| E5 P2 SE_noise | 0.000167715 | 0.000167715 | yes |
| E6 P_FT P_bar | 0.042490731 | 0.042490731 | yes |
| E6 P_FT SD_pool | 0.032555899 | 0.032555899 | yes |
| E6 P_FT SE_noise | 0.008700930 | 0.008700930 | yes |
| E5 outcome pass | - | - | yes |
| E6 part (b) outcome pass | - | - | yes |
| E7 refit Delta_bar | -0.020086807 | -0.020086807 | yes |
| E7 refit SD_pool | 0.014714759 | 0.014714759 | yes |
| E7 refit SE | 0.005561656 | 0.005561656 | yes |
| E7 cb Delta_bar | 0.008438079 | 0.008438079 | yes |
| E7 cb SD_pool | 0.029460386 | 0.029460386 | yes |
| E7 cb SE | 0.011134979 | 0.011134979 | yes |
| E7 SD_BD | 0.024221637 | 0.024221637 | yes |
| E7 SE_BD | 0.012947010 | 0.012947010 | yes |
| E7 replicate SE | 0.012846400 | 0.012846400 | yes |
| E7 exploratory refit SD_pool | 0.015831109 | 0.015831109 | yes |
| E7 exploratory cb SD_pool | 0.031169125 | 0.031169125 | yes |
| E6 leave-one-out bonsai P_bar | 0.039207901 | 0.039208000 | yes |
| E6 leave-one-out bonsai SE_noise | 0.010097958 | 0.010098000 | yes |
| E6 leave-one-out counter P_bar | 0.031938279 | 0.031938000 | yes |
| E6 leave-one-out counter SE_noise | 0.007935526 | 0.007936000 | yes |
| E6 leave-one-out kitchen P_bar | 0.047490322 | 0.047490000 | yes |
| E6 leave-one-out kitchen SE_noise | 0.008695870 | 0.008696000 | yes |
| E6 leave-one-out room P_bar | 0.040234745 | 0.040235000 | yes |
| E6 leave-one-out room SE_noise | 0.008794109 | 0.008794000 | yes |
| E6 leave-one-out truck P_bar | 0.046692340 | 0.046692000 | yes |
| E6 leave-one-out truck SE_noise | 0.010150917 | 0.010151000 | yes |
| E6 leave-one-out drjohnson P_bar | 0.050341897 | 0.050342000 | yes |
| E6 leave-one-out drjohnson SE_noise | 0.009723481 | 0.009723000 | yes |
| E6 leave-one-out playroom P_bar | 0.041529634 | 0.041530000 | yes |
| E6 leave-one-out playroom SE_noise | 0.010138250 | 0.010138000 | yes |
| E7 tests of record: outcomes at sigma_O = 0 | ['equivalent; not superior', 'equivalent; not superior'] | ['equivalent; not superior', 'equivalent; not superior'] | yes |
| E7 robustness reading: outcomes at sigma_O = 0 | ['equivalent; not superior', 'equivalent; not superior'] | ['equivalent; not superior', 'equivalent; not superior'] | yes |
| E7 exploratory sensitivity: outcomes at sigma_O = 0 | ['equivalent; not superior', 'equivalent; not superior'] | ['equivalent; not superior', 'equivalent; not superior'] | yes |
| E7 replicate reading: outcomes at sigma_O = 0 | ['equivalent; not superior', 'equivalent; not superior'] | ['equivalent; not superior', 'equivalent; not superior'] | yes |

## Break-even sigma_O* (dB) per decision

| Decision | Matching pipeline | k | Standard error | Decision at sigma_O = 0 | sigma_O* (bisection) | sigma_O* (closed form) | Matching pooled proxy | sigma_O* / proxy | Below 2 x proxy |
|---|---|---|---|---|---|---|---|---|---|
| E5 P1, criterion 3 | unfine-tuned | 1 | registered, SD_pool / sqrt(2n) | holds | 0.665594776 | 0.665594777 | 0.015222069 | 43.726 | no |
| E5 P1, criterion 3 | unfine-tuned | 1 | SD_pool / sqrt(n) | holds | 0.470568516 | 0.470568517 | 0.015222069 | 30.914 | no |
| E5 P2, criterion 3 | unfine-tuned | 2 | registered, SD_pool / sqrt(2n) | holds | 0.247917477 | 0.247917478 | 0.015222069 | 16.287 | no |
| E5 P2, criterion 3 | unfine-tuned | 2 | SD_pool / sqrt(n) | holds | 0.175303848 | 0.175303849 | 0.015222069 | 11.516 | no |
| E6 P_FT, criterion 3 | fine-tuned | 1 | registered, SD_pool / sqrt(2n) | holds | 0.072520557 | 0.072520558 | 0.000000000 | - | no |
| E6 P_FT, criterion 3 | fine-tuned | 1 | SD_pool / sqrt(n) | holds | 0.045822182 | 0.045822182 | 0.000000000 | - | no |
| E6 leave-one-out, bonsai out, criterion 3 | fine-tuned | 1 | registered, SD_pool / sqrt(2n) | holds | 0.058207848 | 0.058207848 | 0.000000000 | - | no |
| E6 leave-one-out, bonsai out, criterion 3 | fine-tuned | 1 | SD_pool / sqrt(n) | holds | 0.032897786 | 0.032897786 | 0.000000000 | - | no |
| E6 leave-one-out, counter out, criterion 3 | fine-tuned | 1 | registered, SD_pool / sqrt(2n) | holds | 0.048005105 | 0.048005106 | 0.000000000 | - | no |
| E6 leave-one-out, counter out, criterion 3 | fine-tuned | 1 | SD_pool / sqrt(n) | holds | 0.027828216 | 0.027828217 | 0.000000000 | - | no |
| E6 leave-one-out, kitchen out, criterion 3 | fine-tuned | 1 | registered, SD_pool / sqrt(2n) | holds | 0.076541321 | 0.076541323 | 0.000000000 | - | no |
| E6 leave-one-out, kitchen out, criterion 3 | fine-tuned | 1 | SD_pool / sqrt(n) | holds | 0.049755180 | 0.049755181 | 0.000000000 | - | no |
| E6 leave-one-out, room out, criterion 3 | fine-tuned | 1 | registered, SD_pool / sqrt(2n) | holds | 0.062677492 | 0.062677492 | 0.000000000 | - | no |
| E6 leave-one-out, room out, criterion 3 | fine-tuned | 1 | SD_pool / sqrt(n) | holds | 0.038732621 | 0.038732621 | 0.000000000 | - | no |
| E6 leave-one-out, truck out, criterion 3 | fine-tuned | 1 | registered, SD_pool / sqrt(2n) | holds | 0.072828772 | 0.072828774 | 0.000000000 | - | no |
| E6 leave-one-out, truck out, criterion 3 | fine-tuned | 1 | SD_pool / sqrt(n) | holds | 0.045097320 | 0.045097321 | 0.000000000 | - | no |
| E6 leave-one-out, drjohnson out, criterion 3 | fine-tuned | 1 | registered, SD_pool / sqrt(2n) | holds | 0.080426157 | 0.080426157 | 0.000000000 | - | no |
| E6 leave-one-out, drjohnson out, criterion 3 | fine-tuned | 1 | SD_pool / sqrt(n) | holds | 0.051642104 | 0.051642104 | 0.000000000 | - | no |
| E6 leave-one-out, playroom out, criterion 3 | fine-tuned | 1 | registered, SD_pool / sqrt(2n) | holds | 0.062775169 | 0.062775171 | 0.000000000 | - | no |
| E6 leave-one-out, playroom out, criterion 3 | fine-tuned | 1 | SD_pool / sqrt(n) | holds | 0.036792067 | 0.036792068 | 0.000000000 | - | no |
| E7 tests of record (outcomes) | fine-tuned | 2 | registered, SD_pool / sqrt(n) | equivalent; not superior / equivalent; not superior | 0.044026520 | - | 0.000000000 | - | no |
| E7 robustness reading (outcomes) | fine-tuned | 2 | registered, sqrt(2) x SD_BD / sqrt(n) | equivalent; not superior / equivalent; not superior | 0.042256407 | - | 0.000000000 | - | no |
| E7 exploratory sensitivity (outcomes) | fine-tuned | 2 | SD_pool without drjohnson / sqrt(n), df 6 | equivalent; not superior / equivalent; not superior | 0.041589193 | - | 0.000000000 | - | no |
| E7 replicate reading (outcomes) | fine-tuned | 2 | replicate SD / sqrt(n), df n - 1 | equivalent; not superior / equivalent; not superior | 0.040469905 | - | 0.000000000 | - | no |

Component: E7 tests of record: Delta_refit's superiority criterion 3 (component; the count fails): at sigma_O = 0 holds; sigma_O* 0.008165252 dB (it cannot change the outcome by itself).

## The proxy (dB^2 for pair variances; the proxy in dB)

### unfine-tuned: E5

| Scene | C3DGS row pair variance | OGC row pair variance | proxy^2 | proxy | proxy^2 <= 0 |
|---|---|---|---|---|---|
| bonsai | 5.503e-05 | 9.234e-06 | +4.579e-05 | 0.006767 | no |
| counter | 1.386e-04 | 2.807e-07 | +1.384e-04 | 0.011763 | no |
| kitchen | 2.282e-03 | 7.268e-04 | +1.555e-03 | 0.039437 | no |
| room | 3.806e-05 | 4.781e-08 | +3.802e-05 | 0.006166 | no |
| truck | 1.356e-04 | 1.314e-06 | +1.343e-04 | 0.011587 | no |
| drjohnson | 3.132e-04 | 3.823e-06 | +3.094e-04 | 0.017590 | no |
| playroom | 3.648e-05 | 8.673e-07 | +3.562e-05 | 0.005968 | no |
| pooled (7 scene pairs) | 4.284e-04 | 1.061e-04 | +3.224e-04 | 0.017955 | no |

### unfine-tuned: E10

| Scene | C3DGS row pair variance | OGC row pair variance | proxy^2 | proxy | proxy^2 <= 0 |
|---|---|---|---|---|---|
| drjohnson | 2.023e-04 | 1.879e-08 | +2.022e-04 | 0.014221 | no |
| playroom | 1.903e-04 | 1.192e-04 | +7.113e-05 | 0.008434 | no |
| truck | 1.222e-04 | 2.996e-07 | +1.219e-04 | 0.011040 | no |
| kitchen | 3.726e-04 | 1.376e-05 | +3.588e-04 | 0.018943 | no |
| room | 3.373e-05 | 4.850e-06 | +2.888e-05 | 0.005374 | no |
| bonsai | 8.383e-05 | 1.731e-05 | +6.653e-05 | 0.008156 | no |
| counter | 1.400e-04 | 2.289e-06 | +1.377e-04 | 0.011736 | no |
| pooled (7 scene pairs) | 1.636e-04 | 2.253e-05 | +1.410e-04 | 0.011876 | no |

unfine-tuned, E5 and E10, pooled over 14 scene pairs: mean C3DGS row pair variance 2.960e-04, mean OGC row pair variance 6.429e-05, proxy^2 +2.317e-04, proxy 0.015222 dB

### fine-tuned: E6 part (b)

| Scene | C3DGS row pair variance | OGC row pair variance | proxy^2 | proxy | proxy^2 <= 0 |
|---|---|---|---|---|---|
| bonsai | 1.131e-06 | 9.731e-05 | -9.618e-05 | 0.000000 | yes |
| counter | 1.519e-04 | 4.361e-03 | -4.209e-03 | 0.000000 | yes |
| kitchen | 2.550e-03 | 3.674e-05 | +2.513e-03 | 0.050134 | no |
| room | 4.279e-04 | 4.059e-03 | -3.631e-03 | 0.000000 | yes |
| truck | 3.282e-07 | 6.073e-09 | +3.221e-07 | 0.000568 | no |
| drjohnson | 6.717e-04 | 1.392e-06 | +6.703e-04 | 0.025890 | no |
| playroom | 8.048e-05 | 1.769e-04 | -9.644e-05 | 0.000000 | yes |
| pooled (7 scene pairs) | 5.548e-04 | 1.247e-03 | -6.927e-04 | 0.000000 | yes |

Matching pooled proxies: unfine-tuned (E5 and E10) 0.015222 dB; fine-tuned (E6 part (b)) 0.000000 dB.

## Count distances (descriptive)

### E5 P1 (SD_pool 0.012122221; proxy 0.015222 dB; k = 1)

Positive: 7 of 7, 5 needed.

| Scene | Value (dB) | / SD_pool | / sqrt(SD_pool^2 + k proxy^2) |
|---|---|---|---|
| bonsai | +0.484060073 | +39.932 | +24.876 |
| counter | +0.319226727 | +26.334 | +16.405 |
| kitchen | +0.411145219 | +33.917 | +21.129 |
| room | +0.386923539 | +31.919 | +19.884 |
| truck | +0.148587944 | +12.257 | +7.636 |
| drjohnson | +0.276526313 | +22.812 | +14.211 |
| playroom | +0.464370802 | +38.307 | +23.864 |

### E5 P2 (SD_pool 0.000627531; proxy 0.015222 dB; k = 2)

Positive: 7 of 7, 5 needed.

| Scene | Value (dB) | / SD_pool | / sqrt(SD_pool^2 + k proxy^2) |
|---|---|---|---|
| bonsai | +0.320522033 | +510.767 | +14.883 |
| counter | +0.165453427 | +263.658 | +7.683 |
| kitchen | +0.275679656 | +439.309 | +12.801 |
| room | +0.175005021 | +278.879 | +8.126 |
| truck | +0.100030562 | +159.403 | +4.645 |
| drjohnson | +0.128071281 | +204.088 | +5.947 |
| playroom | +0.147096105 | +234.405 | +6.830 |

### E6 P_FT (SD_pool 0.032555899; proxy 0.000000 dB; k = 1)

Positive: 6 of 7, 5 needed.

| Scene | Value (dB) | / SD_pool | / sqrt(SD_pool^2 + k proxy^2) |
|---|---|---|---|
| bonsai | +0.062187712 | +1.910 | +1.910 |
| counter | +0.105805442 | +3.250 | +3.250 |
| kitchen | +0.012493186 | +0.384 | +0.384 |
| room | +0.056026648 | +1.721 | +1.721 |
| truck | +0.017281080 | +0.531 | +0.531 |
| drjohnson | -0.004616264 | -0.142 | -0.142 |
| playroom | +0.048257314 | +1.482 | +1.482 |

### E6 P_FT leave-one-out (each case's own SD_pool; proxy 0.000000 dB, k = 1)

| Left out | SD_pool | Positive | Needed | Smallest positive scene | its value / SD_pool | with the proxy |
|---|---|---|---|---|---|---|
| bonsai | 0.034980351 | 5 | 5 | kitchen | 0.357 | 0.357 |
| counter | 0.027489469 | 5 | 5 | kitchen | 0.454 | 0.454 |
| kitchen | 0.030123379 | 5 | 5 | truck | 0.574 | 0.574 |
| room | 0.030463686 | 5 | 5 | kitchen | 0.410 | 0.410 |
| truck | 0.035163809 | 5 | 5 | kitchen | 0.355 | 0.355 |
| drjohnson | 0.033683126 | 6 | 5 | kitchen | 0.371 | 0.371 |
| playroom | 0.035119930 | 5 | 5 | kitchen | 0.356 | 0.356 |

### E7 Delta_refit superiority count (SD_pool 0.014714759; proxy 0.000000 dB; k = 2)

Scenes with Delta_bar's sign (-): 3 of 7, 5 needed.

| Scene | Value (dB) | / SD_pool | / sqrt(SD_pool^2 + k proxy^2) |
|---|---|---|---|
| bonsai | +0.008159869 | +0.555 | +0.555 |
| counter | -0.031019954 | -2.108 | -2.108 |
| kitchen | -0.150079143 | -10.199 | -10.199 |
| room | +0.010155352 | +0.690 | +0.690 |
| truck | +0.004010650 | +0.273 | +0.273 |
| drjohnson | +0.026139422 | +1.776 | +1.776 |
| playroom | -0.007973844 | -0.542 | -0.542 |

## Dace's rule

- smallest sigma_O*, every form (as declared): E6 leave-one-out, counter out, criterion 3 (SD_pool / sqrt(n)), sigma_O* 0.027828216 dB against 2 x proxy 0.000000000 dB (ratio -): not below
- smallest sigma_O*, without section 25's sqrt(n) forms: E7 replicate reading (outcomes) (replicate SD / sqrt(n), df n - 1), sigma_O* 0.040469905 dB against 2 x proxy 0.000000000 dB (ratio -): not below
- smallest sigma_O* / matching proxy, every form: E5 P2, criterion 3 (SD_pool / sqrt(n)), sigma_O* 0.175303848 dB against 2 x proxy 0.030444138 dB (ratio 11.516): not below

Outcome: no run, disclosure only.
