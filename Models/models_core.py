"""ModelsCore — Unified factory for classical ML wrappers and PyTorch deep neural architectures."""

from __future__ import annotations

from typing import Any, Dict, Optional

from Contracts.model_contracts import ModelSpec
from Models.classical.classical_wrappers import ClassicalModelWrapper, create_classical_model
from Models.classical.ensemble_wrappers import SoftVotingEnsembleWrapper
from Utilities.phase_guard import assert_phase_approved


class ModelsCore:
    """Authoritative orchestrator for instantiating classical and deep learning models."""

    TARGET_PHASE = "6"

    def create_classical(
        self,
        model_id: str,
        estimator_name: str,
        num_classes: int,
        input_dim: int,
        hyperparameters: Optional[Dict[str, Any]] = None,
        seed: int = 42,
    ) -> ClassicalModelWrapper:
        assert_phase_approved(self.TARGET_PHASE)
        return create_classical_model(
            model_id=model_id,
            estimator_name=estimator_name,
            num_classes=num_classes,
            input_dim=input_dim,
            hyperparameters=hyperparameters,
            seed=seed,
        )

    def create_deep_model(
        self,
        model_id: str,
        num_classes: int,
        in_channels: Optional[int] = None,
        pretrained: bool = True,
        dropout: float = 0.3,
    ) -> tuple[Any, ModelSpec]:
        assert_phase_approved("8")
        from Models.deep_learning.literature_approx import SolarAttnNetApprox
        from Models.deep_learning.native_pv_cnn import PVNativeCBAMCNN, PVNativeCNN
        from Models.deep_learning.transfer_backbones import (
            MobileNetV3SmallPVClassifier,
            ResNet18PVClassifier,
        )

        mid = str(model_id)
        ch = int(in_channels) if in_channels is not None else (
            1 if mid in ("DL-A_pv_native_cnn", "DL-E_pv_native_cbam") else 3
        )
        if mid == "DL-A_pv_native_cnn":
            net = PVNativeCNN(in_channels=ch, num_classes=num_classes, dropout=dropout)
            spec = ModelSpec(
                model_id=mid,
                paradigm="deep_native",
                architecture_name="PVNativeCNN",
                num_classes=num_classes,
                input_shape=(ch, 40, 24),
                pretrained=False,
            )
            return net, spec
        if mid == "DL-E_pv_native_cbam":
            net = PVNativeCBAMCNN(in_channels=ch, num_classes=num_classes, dropout=dropout)
            spec = ModelSpec(
                model_id=mid,
                paradigm="deep_native",
                architecture_name="PVNativeCBAMCNN",
                num_classes=num_classes,
                input_shape=(ch, 40, 24),
                pretrained=False,
            )
            return net, spec
        if mid in ("DL-B1_resnet18_warp", "DL-B2_resnet18_aspect_pad"):
            net = ResNet18PVClassifier(
                num_classes=num_classes,
                pretrained=pretrained,
                in_channels=ch,
                dropout=dropout,
            )
            spec = ModelSpec(
                model_id=mid,
                paradigm="deep_transfer",
                architecture_name="ResNet18",
                num_classes=num_classes,
                input_shape=(ch, 224, 224),
                hyperparameters={"preserve_aspect_ratio": mid == "DL-B2_resnet18_aspect_pad"},
                pretrained=net.pretrained_used,
            )
            return net, spec
        if mid == "DL-C_mobilenetv3":
            net = MobileNetV3SmallPVClassifier(num_classes=num_classes, pretrained=pretrained, dropout=dropout)
            spec = ModelSpec(
                model_id=mid,
                paradigm="deep_transfer",
                architecture_name="MobileNetV3Small",
                num_classes=num_classes,
                input_shape=(3, 224, 224),
                pretrained=net.pretrained_used,
            )
            return net, spec
        if mid == "DL-D_solar_attn_approx":
            net = SolarAttnNetApprox(in_channels=ch, num_classes=num_classes, dropout=dropout)
            spec = ModelSpec(
                model_id=mid,
                paradigm="literature_approx",
                architecture_name="SolarAttnNetApprox",
                num_classes=num_classes,
                input_shape=(ch, 224, 224),
                pretrained=False,
                is_approximate_lit_ref=True,
            )
            return net, spec
        raise ValueError(f"Unknown deep learning model_id '{model_id}'.")

    @staticmethod
    def create_soft_vote_ensemble(model_id: str, models, weights=None, num_classes: int = 12) -> SoftVotingEnsembleWrapper:
        return SoftVotingEnsembleWrapper(model_id=model_id, models=models, weights=weights, num_classes=num_classes)
