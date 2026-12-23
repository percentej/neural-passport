| quantity | seed 0 | seed 1 | seed 2 | median |
|---|---|---|---|---|
| E1_donor_own_new | 0.988 | 0.985 | 0.988 | 0.988 |
| E1_linear_translator_new | -8.700 | -1.294 | -0.735 | -1.294 |
| E1_nothing_added | -2.103 | -2.656 | -1.161 | -2.103 |
| E1_wrong_skill | -6.285 | -1.980 | -1.573 | -1.980 |
| E2_linear_translator_heldout | -4.753 | -4.686 | -2.975 | -4.686 |
| E2_rbf_translator_heldout | -2.503 | -2.292 | -1.493 | -2.292 |
| E2_nothing_added | -2.227 | -5.999 | -1.734 | -2.227 |
| E2_receiver_own_vector | 0.997 | 0.996 | 0.997 | 0.997 |
| E3_receiver_vec_on_500_donor_answers | 0.828 | 0.939 | 0.929 | 0.929 |
| E3_receiver_vec_on_500_true_answers | 0.849 | 0.932 | 0.930 | 0.930 |
| shared_r2_donor | 1.000 | 1.000 | 1.000 | 1.000 |
| shared_r2_receiver | 0.997 | 0.997 | 0.998 | 0.997 |

Answers sweep (R² on new skills, receiver skill vector fitted with frozen receiver weights):

| N | donor answers (median) | donor min–max | true answers (median) | true min–max |
|---|---|---|---|---|
| 5 | 0.438 | 0.191–0.500 | 0.436 | 0.077–0.497 |
| 10 | 0.593 | 0.530–0.645 | 0.555 | 0.541–0.588 |
| 25 | 0.830 | 0.774–0.871 | 0.838 | 0.734–0.861 |
| 50 | 0.884 | 0.853–0.905 | 0.887 | 0.822–0.910 |
| 100 | 0.893 | 0.775–0.911 | 0.887 | 0.781–0.919 |
| 250 | 0.910 | 0.790–0.926 | 0.916 | 0.844–0.930 |
| 500 | 0.929 | 0.828–0.939 | 0.930 | 0.849–0.932 |

Answers needed (log-linear interpolation of the median curve; '>500' = not reached):

| R² threshold | donor answers | true answers |
|---|---|---|
| 0.5 | 7 | 7 |
| 0.8 | 22 | 22 |
| 0.9 | 145 | 151 |
| 0.95 | >500 | >500 |

Plot: results/toy/answers_sweep.png (rendered via svg+qlmanage)
