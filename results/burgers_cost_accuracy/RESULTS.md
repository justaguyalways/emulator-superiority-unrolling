# Cost of the Burgers methods at comparable accuracy

Evaluation only: archived joint-study models, test waves (seed 20261202) and converged references; nothing is trained.
`accuracy.csv` gives the error ratios of 1 to 20 Picard iterations in double precision, `solver_correction.csv` those of
the teacher-plus-corrector models on the same waves, and `timing_jax*.csv` the medians of 31 warmed, synchronized calls
on one Apple M1 CPU for two JAX versions. The `audit_*.json` files record the checks.

Medians over seeds, 20-step forecasts. The joint model's error ratio (0.0466) is matched by 13 Picard iterations (0.0420).

| Method | 1 wave, JAX 0.4.38 | 1 wave, JAX 0.11.2 | 64 waves, JAX 0.4.38 | 64 waves, JAX 0.11.2 |
|---|---:|---:|---:|---:|
| Teacher, 1 Picard iteration, dense solve | 10.68 ms | 1.22 ms | 97.6 ms | 31.4 ms |
| 13 Picard iterations, dense solve | 110.2 ms | 7.16 ms | 1139.7 ms | 253.8 ms |
| 13 Picard iterations, tridiagonal solve | 1.91 ms | 0.63 ms | 32.5 ms | 26.8 ms |
| Joint model | 6.08 ms | 4.12 ms | 154.7 ms | 94.4 ms |

At equal accuracy the joint model is faster than the dense solver and slower than the tridiagonal solver in both
environments. Compared with the one-iteration teacher, which is 21 times less accurate, the ranking depends on the
software version. The accuracy results do not: they agree with the archive to about 1e-8.

```sh
python src/burgers_cost_accuracy.py
```
