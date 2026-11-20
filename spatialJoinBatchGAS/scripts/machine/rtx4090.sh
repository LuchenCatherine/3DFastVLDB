# RTX 4090 (driver 580, CUDA 12.8, OptiX 8.0): the constants in the paper and
# the binary's defaults. Fitted on paper_experiments/2026-10-20_calibration
# (u1, 5 repeats); refitting those logs with tools/fit_constants.py gives
# c'=4.571e-09, d'=2.241e-08, b1=2.253e-05, e=1.89e-04 (paper only).
export RTSJ_KSTAR_C=4.55e-09
export RTSJ_KSTAR_D=2.28e-08
export RTSJ_KSTAR_B1=2.25e-05
