"""Non-destructive, capacity-matched GDRNet-FCA ablation controls.

The original GDRNet-FCA source, checkpoint tensors and state_dict key layout
are NOT modified.  Apply only to a freshly instantiated model from the
original, pinned source. For new trained ablations, attach BEFORE training.

This module is a research experiment extension; it is NOT an original
GDRNet-FCA implementation and does NOT by itself establish dataset parity.
"""

from types import MethodType
import torch
import torch.nn.functional as F

VARIANTS = {
    "F_FULL": "Unchanged original forward operations",
    "A1_UNIFORM": "Uniform blur-hypothesis weights; learned gate disabled functionally",
    "A2_NO_DISAGREE": "Zero the weighted disagreement map",
    "A3_NO_STACK": "Zero all eight individual residual maps",
    "A4_NO_FORWARD": "Zero weighted residual, disagreement, and bank residual maps",
    "A5_NO_FILM": "Disable De-R-conditioned FiLM, retain gating",
    "A6_NO_DER": "Uniform weights and no FiLM; remove De-R conditioning from adapter",
}


def ablation_adapter_forward(self, lr, base_sr, der, return_aux=False):
    """Matched forward with masks inserted at the original evidence boundaries.

    Crucially, F_FULL uses the original operation ordering and expressions.
    Adapter state_dict remains strictly load-compatible with original model.
    """
    variant = self._ablation_v2_variant
    if variant not in VARIANTS:
        raise ValueError(f"Unrecognized ablation: {variant}")

    base_evidence = base_sr.detach()
    projected_bank = self.bank(base_evidence)
    lr_y = self.lr_luma(lr)
    residual_bank = lr_y - projected_bank

    logits = self.gate_fc2(self.gate_act(self.gate_fc1(der)))
    weights = torch.softmax(logits, dim=1)

    if variant in ("A1_UNIFORM", "A6_NO_DER"):
        weights = torch.full_like(weights, 1.0 / weights.shape[1])

    w = weights[:, :, None, None]
    weighted_residual = (w * residual_bank).sum(dim=1, keepdim=True)
    disagreement = (w * (residual_bank - weighted_residual).abs()).sum(
        dim=1, keepdim=True
    )

    # Zero-mask at the same fixed-channel input interfaces. No shape changes.
    if variant in ("A2_NO_DISAGREE", "A4_NO_FORWARD"):
        disagreement = torch.zeros_like(disagreement)
    if variant == "A4_NO_FORWARD":
        weighted_residual = torch.zeros_like(weighted_residual)
        residual_bank = torch.zeros_like(residual_bank)

    scale = self.shuffle.upscale_factor
    base_unshuffled = F.pixel_unshuffle(base_evidence, scale)
    if base_unshuffled.shape[1] != 3 * scale * scale:
        raise AssertionError("Unexpected pixel-unshuffle channels")
    if variant == "A3_NO_STACK":
        residual_bank = torch.zeros_like(residual_bank)

    evidence = torch.cat(
        [lr, base_unshuffled, weighted_residual, disagreement, residual_bank],
        dim=1,
    )
    if evidence.shape[1] != 3 + 3 * scale * scale + 1 + 1 + 8:
        raise AssertionError("Evidence channels changed")

    feature = self.act(self.stem(evidence))
    film = self.film(der)
    gamma, beta = torch.chunk(film, chunks=2, dim=1)
    gamma = 0.1 * torch.tanh(gamma)
    beta = 0.1 * torch.tanh(beta)
    if variant in ("A5_NO_FILM", "A6_NO_DER"):
        gamma = torch.zeros_like(gamma)
        beta = torch.zeros_like(beta)

    feature = (
        feature * (1.0 + gamma[:, :, None, None])
        + beta[:, :, None, None]
    )
    feature = self.blocks(feature)
    delta = self.shuffle(self.tail(feature))
    final_sr = base_sr + delta
    if return_aux:
        return {
            "sr": final_sr,
            "delta": delta,
            "bank_weights": weights,
            "weighted_residual": weighted_residual,
            "bank_disagreement": disagreement,
            "residual_bank": residual_bank,
            # Additional V2 diagnostics, not consumed by original model wrapper:
            "abl_v2_gamma": gamma,
            "abl_v2_beta": beta,
        }
    return final_sr


def attach_ablation(model, variant):
    """Attach variant to GDRNetFCA instance without altering parameters.

    Single-variant instances only. To switch variant after loading a checkpoint,
    instantiate a new model or reload a fresh original checkpoint; do not use
    a checkpoint trained for variant A to claim trained results for variant B.
    """
    if variant not in VARIANTS:
        raise ValueError(f"Unknown variant: {variant}; choose {tuple(VARIANTS)}")
    if not hasattr(model, "adapter") or not hasattr(model.adapter, "bank"):
        raise TypeError("Expected the pinned original GDRNetFCA instance")
    if hasattr(model.adapter, "_ablation_v2_variant"):
        raise RuntimeError("Ablation already attached; instantiate a fresh model")
    model.adapter._ablation_v2_variant = variant
    model.adapter.forward = MethodType(ablation_adapter_forward, model.adapter)
    return model
