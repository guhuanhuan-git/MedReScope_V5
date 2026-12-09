"""SigLIP alignment between a frozen 12-lead encoder and a lead-I encoder.

SelfMIS has not released this loss. The form below is the published SigLIP
objective (a sigmoid over pairwise logits, positive on the matched pair and
negative elsewhere). The scale and bias are configuration, not a claim about
unpublished SelfMIS hyperparameters.
"""

from __future__ import annotations

def siglip_loss(teacher, student, logit_scale: float, logit_bias: float):
    """``teacher`` and ``student`` are (batch, dim), not necessarily normalised."""
    import torch
    import torch.nn.functional as F

    if teacher.shape != student.shape:
        raise ValueError("teacher and student embeddings must share a shape")
    t = F.normalize(teacher.float(), dim=-1)
    s = F.normalize(student.float(), dim=-1)
    logits = s @ t.transpose(0, 1) * float(logit_scale) + float(logit_bias)
    eye = torch.eye(logits.shape[0], device=logits.device, dtype=logits.dtype)
    labels = eye * 2.0 - 1.0
    return -F.logsigmoid(labels * logits).mean()
