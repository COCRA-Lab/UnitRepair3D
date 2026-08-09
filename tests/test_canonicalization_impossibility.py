import pytest


def test_identity_and_exact_scale_canonicalization_conflict():
    # If c(C)=1 and exact canonicalization says c(sC)=c(C)/s, then c(sC)=1/s.
    # Requiring identity also at sC says c(sC)=1, impossible for s!=1.
    for s in (0.3, 0.8, 1.25, 3.0):
        if s == 1.0:
            continue
        c_C = 1.0
        c_sC_from_equivariance = c_C / s
        c_sC_from_identity = 1.0
        assert c_sC_from_equivariance != pytest.approx(c_sC_from_identity)
