"""SegBERT-based phonology model for STS-Net (experimental, not the default model).

A SegBERT encoder (self-supervised on 2,600 h of pose from 25 sign languages; github.com/tmh-signlanguage/segbert)
fine-tuned on STS-Net's phonology task: same labels (v4), data (SSLL + mined SSLC) and split as
stsnet_v02_mpp.pt. Inference needs only torch, numpy and pose-format.
"""
from .inference import SegBERTInference, is_segbert_checkpoint
from .model import SegBERTPhonology

__all__ = ["SegBERTInference", "SegBERTPhonology", "is_segbert_checkpoint"]
