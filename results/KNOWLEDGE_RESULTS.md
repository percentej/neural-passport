# Knowledge transplant: Zorb facts (KNOWLEDGE_DESIGN.md / PREREG.md H9, H10), seeds [12, 13, 14, 15, 16, 17]

Every test word has its own random letter, balanced within categories: any constant or category-based answer scores exactly 0.25.

## H9: same family, SmolLM2-1.7B → SmolLM2-360M

Donor recall with its own organ: s12 1.000 (paraphrase 0.385); s13 1.000 (paraphrase 0.399); s14 1.000 (paraphrase 0.317); s15 1.000 (paraphrase 0.486); s16 1.000 (paraphrase 0.462); s17 1.000 (paraphrase 0.399)

D0 bridge fidelity (label-free): top-1 0.870, top-5 0.976, median rank 0 of 208 (chance top-1 0.0048)

| seed | untouched | transfer | wrong-facts | random (5) | no translation | receiver-grown (208 labels) | DiD |
|---|---|---|---|---|---|---|---|
| 12 | 0.231 | 0.389 | 0.139 | 0.248 | 0.236 | 0.923 | +0.500 |
| 13 | 0.240 | 0.389 | 0.173 | 0.243 | 0.264 | 0.885 | +0.457 |
| 14 | 0.221 | 0.351 | 0.245 | 0.245 | 0.250 | 0.918 | +0.269 |
| 15 | 0.269 | 0.447 | 0.192 | 0.259 | 0.274 | 0.957 | +0.510 |
| 16 | 0.269 | 0.361 | 0.212 | 0.256 | 0.260 | 0.918 | +0.346 |
| 17 | 0.245 | 0.433 | 0.183 | 0.249 | 0.236 | 0.942 | +0.495 |
| mean | 0.246 | 0.395 | 0.191 | 0.250 | 0.253 | 0.924 | +0.429 |

transfer vs untouched +0.149 [+0.115, +0.183]; wrong-facts +0.205 [+0.167, +0.244]; random +0.145 [+0.117, +0.175]; no translation +0.142 [+0.106, +0.179]
seed-level: transfer > random in 6/6 (sign-flip p 0.0156); DiD > 0 in 6/6 (sign-flip p 0.0156)
→ own rule **PASSED**, hypothesis p = 0.0156

D1 paraphrase recall (descriptive): untouched 0.251, transfer 0.304, random 0.252, receiver-grown 0.456
D2 damage, nats/token at α = 1: transfer +0.047 to +0.073; receiver-grown +0.882 to +1.960

## H10: cross family, Qwen2.5-0.5B → SmolLM2-360M

Donor recall with its own organ: s12 0.779 (paraphrase 0.413); s13 0.803 (paraphrase 0.380); s14 0.894 (paraphrase 0.250); s15 0.865 (paraphrase 0.255); s16 0.875 (paraphrase 0.365); s17 0.933 (paraphrase 0.260)

D0 bridge fidelity (label-free): top-1 0.774, top-5 0.938, median rank 0 of 208 (chance top-1 0.0048)

| seed | untouched | transfer | wrong-facts | random (5) | no translation | receiver-grown (208 labels) | DiD |
|---|---|---|---|---|---|---|---|
| 12 | 0.231 | 0.298 | 0.178 | 0.252 | 0.236 | 0.923 | +0.240 |
| 13 | 0.240 | 0.389 | 0.178 | 0.251 | 0.255 | 0.885 | +0.399 |
| 14 | 0.221 | 0.365 | 0.255 | 0.246 | 0.250 | 0.918 | +0.212 |
| 15 | 0.269 | 0.337 | 0.255 | 0.248 | 0.250 | 0.962 | +0.260 |
| 16 | 0.269 | 0.346 | 0.245 | 0.242 | 0.250 | 0.923 | +0.207 |
| 17 | 0.245 | 0.385 | 0.183 | 0.245 | 0.255 | 0.942 | +0.351 |
| mean | 0.246 | 0.353 | 0.216 | 0.247 | 0.249 | 0.925 | +0.278 |

transfer vs untouched +0.107 [+0.071, +0.143]; wrong-facts +0.137 [+0.101, +0.174]; random +0.106 [+0.078, +0.132]; no translation +0.103 [+0.071, +0.135]
seed-level: transfer > random in 6/6 (sign-flip p 0.0156); DiD > 0 in 6/6 (sign-flip p 0.0156)
→ own rule **PASSED**, hypothesis p = 0.0156

D1 paraphrase recall (descriptive): untouched 0.251, transfer 0.303, random 0.251, receiver-grown 0.450
D2 damage, nats/token at α = 1: transfer +0.101 to +0.207; receiver-grown +0.905 to +1.982

## Holm-Bonferroni over H9, H10 (family-wise 0.05; missing or untestable = not rejected)

| hypothesis | own rule | p | threshold | confirmed |
|---|---|---|---|---|
| H9 | PASSED | 0.0156 | 0.0250 | **YES** |
| H10 | PASSED | 0.0156 | 0.0500 | **YES** |
