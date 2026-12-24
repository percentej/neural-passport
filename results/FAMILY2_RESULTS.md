# Second hypothesis family: H5, H6, H7 (pre-registered in PREREG.md), fresh seeds 6-11

## H5: mid-layer organ (layer 14), same family; DiD only

| seed | rule | untouched | transfer | wrong-skill | random (5) | no translation | DiD |
|---|---|---|---|---|---|---|---|
| 6 | DBCA | 0.370 | 0.212 | 0.264 | 0.366 | 0.365 | +0.288 |
| 7 | BCDA | 0.356 | 0.288 | 0.038 | 0.340 | 0.341 | +0.558 |
| 8 | ADCB | 0.120 | 0.168 | 0.183 | 0.138 | 0.135 | -0.048 |
| 9 | CDBA | 0.221 | 0.284 | 0.312 | 0.223 | 0.236 | -0.130 |
| 10 | CADB | 0.154 | 0.341 | 0.173 | 0.186 | 0.173 | +0.010 |
| 11 | DABC | 0.077 | 0.178 | 0.082 | 0.080 | 0.216 | +0.178 |
| mean | | 0.216 | 0.245 | 0.175 | 0.222 | 0.244 | +0.143 |

transfer vs untouched +0.029 [-0.006, +0.064]; wrong-skill +0.070 [+0.041, +0.100]; random +0.023 [-0.009, +0.056]; no translation +0.001 [-0.034, +0.037]
seed-level: transfer > random in 4/6 (sign-flip p 0.2969); DiD > 0 in 4/6 (sign-flip p 0.1250), DiD word-bootstrap CI [+0.095, +0.191]
→ own rule **NOT MET**, hypothesis p = 0.1250

## H6: last-layer organ, same family

| seed | rule | untouched | transfer | wrong-skill | random (5) | no translation | DiD |
|---|---|---|---|---|---|---|---|
| 6 | DBCA | 0.370 | 1.000 | 0.000 | 0.300 | 0.322 | +1.981 |
| 7 | BCDA | 0.356 | 0.990 | 0.000 | 0.267 | 0.332 | +1.971 |
| 8 | ADCB | 0.120 | 0.986 | 0.019 | 0.171 | 0.183 | +1.918 |
| 9 | CDBA | 0.221 | 0.986 | 0.005 | 0.189 | 0.101 | +1.933 |
| 10 | CADB | 0.154 | 0.995 | 0.000 | 0.255 | 0.168 | +1.962 |
| 11 | DABC | 0.077 | 0.942 | 0.000 | 0.112 | 0.038 | +1.889 |
| mean | | 0.216 | 0.983 | 0.004 | 0.216 | 0.191 | +1.942 |

transfer vs untouched +0.767 [+0.744, +0.790]; wrong-skill +0.979 [+0.970, +0.987]; random +0.767 [+0.749, +0.785]; no translation +0.792 [+0.771, +0.814]
seed-level: transfer > random in 6/6 (sign-flip p 0.0156); DiD > 0 in 6/6 (sign-flip p 0.0156), DiD word-bootstrap CI [+1.922, +1.960]
→ own rule **PASSED**, hypothesis p = 0.0156

## H7: last-layer organ, cross family

| seed | rule | untouched | transfer | wrong-skill | random (5) | no translation | DiD |
|---|---|---|---|---|---|---|---|
| 6 | DBCA | 0.370 | 0.846 | 0.000 | 0.312 | 0.293 | +1.788 |
| 7 | BCDA | 0.356 | 0.933 | 0.005 | 0.216 | 0.288 | +1.861 |
| 8 | ADCB | 0.120 | 0.952 | 0.000 | 0.132 | 0.245 | +1.832 |
| 9 | CDBA | 0.221 | 0.923 | 0.000 | 0.188 | 0.250 | +1.851 |
| 10 | CADB | 0.154 | 0.966 | 0.019 | 0.186 | 0.192 | +1.870 |
| 11 | DABC | 0.077 | 0.981 | 0.014 | 0.158 | 0.173 | +1.808 |
| mean | | 0.216 | 0.933 | 0.006 | 0.198 | 0.240 | +1.835 |

transfer vs untouched +0.718 [+0.689, +0.747]; wrong-skill +0.927 [+0.912, +0.942]; random +0.735 [+0.715, +0.756]; no translation +0.693 [+0.666, +0.719]
seed-level: transfer > random in 6/6 (sign-flip p 0.0156); DiD > 0 in 6/6 (sign-flip p 0.0156), DiD word-bootstrap CI [+1.807, +1.862]
→ own rule **PASSED**, hypothesis p = 0.0156

## Holm-Bonferroni over H5-H7 (family-wise 0.05; missing = not rejected)

| hypothesis | own rule | p | threshold | confirmed |
|---|---|---|---|---|
| H6 | PASSED | 0.0156 | 0.0167 | **YES** |
| H7 | PASSED | 0.0156 | 0.0250 | **YES** |
| H5 | NOT MET | 0.1250 | 0.0500 | no |
