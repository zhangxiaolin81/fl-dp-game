# DP-SGD scale-generalization sweep: threshold stability

| dataset | clients | seeds | beta* | U* (mean±std) | part@beta* | part@next | regime |
|---|---|---|---|---|---|---|---|
| mnist | 8 | 5 | 0.5 | 0.9140±0.0058 | 1.00 | 0.62 | saturation-boundary |
| mnist | 16 | 3 | 0.3 | 0.9080±0.0111 | 1.00 | 0.94 | saturation-boundary |
| mnist | 32 | 3 | 0.3 | 0.9117±0.0076 | 1.00 | 0.94 | saturation-boundary |
| mnist | 64 | 3 | 0.3 | 0.9133±0.0094 | 1.00 | 0.97 | saturation-boundary |

**mnist verdict**: stable within one grid step (spread 0.2, step 0.2); all peaks sit on the participation-saturation edge (full participation at beta*, cliff immediately above)

| emnist | 8 | 5 | 0.5 | 0.4740±0.0090 | 1.00 | 0.88 | saturation-boundary |
| emnist | 16 | 3 | 0.5 | 0.4915±0.0020 | 1.00 | 0.88 | saturation-boundary |
| emnist | 32 | 3 | 0.3 | 0.4855±0.0012 | 1.00 | 0.97 | saturation-boundary |
| emnist | 64 | 3 | 0.5 | 0.4931±0.0018 | 1.00 | 0.86 | saturation-boundary |

**emnist verdict**: stable within one grid step (spread 0.2, step 0.2); all peaks sit on the participation-saturation edge (full participation at beta*, cliff immediately above)

| cifar10 | 8 | 5 | 0.5 | 0.3984±0.0161 | 1.00 | 0.88 | saturation-boundary |
| cifar10 | 16 | 3 | 0.3 | 0.4238±0.0115 | 1.00 | 0.94 | saturation-boundary |
| cifar10 | 32 | 3 | 0.5 | 0.4312±0.0101 | 1.00 | 0.81 | saturation-boundary |
| cifar10 | 64 | 3 | 0.3 | 0.4314±0.0107 | 1.00 | 0.97 | saturation-boundary |

**cifar10 verdict**: stable within one grid step (spread 0.2, step 0.2); all peaks sit on the participation-saturation edge (full participation at beta*, cliff immediately above)


Regime criterion: accuracy is monotone increasing in beta under this protocol, so any utility peak with saturated participation (=1.00) and a participation cliff immediately above it is participation-dominated (saturation-boundary). The boundary optimum of the continuous game is a = tau_lo = 0.4, which lies between the grid points 0.3 and 0.5; which of the two the discrete grid selects is set by the sample minimum tolerance, an instance-level quantity that concentrates toward a as N_c grows.
