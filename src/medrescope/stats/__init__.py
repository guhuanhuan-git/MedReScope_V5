"""Statistics: paired tests, AUC, conformal risk control, utility."""

from .auc import auprc, roc_auc  # noqa: F401
from .conformal import (  # noqa: F401
    apply_certificate,
    calibrate_certificate,
    calibrate_tau,
    certificate_report,
    crc_select,
    stop_stage,
    uncertainty_score,
)
from .paired import (  # noqa: F401
    format_p,
    holm,
    jonckheere_terpstra,
    paired_bootstrap_ci,
    paired_wilcoxon,
)
from .utility import gap_closure, measurement_gap, misses_per_100, net_benefit  # noqa: F401
