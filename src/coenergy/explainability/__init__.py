"""Infrastructure commune d'explicabilité Captum/SHAP (P2).

Aucun import lourd (captum, shap) n'est effectué à l'import de ce package :
les adaptateurs optionnels lèvent :class:`OptionalDependencyError` à l'appel.
"""

from __future__ import annotations

from coenergy.explainability.adapters import (
    build_context,
    build_model_from_architecture,
    canonicalize_attribution,
    compute_input_gradients,
    load_model_from_checkpoint,
    model_input_layout,
    prepare_model_input,
    target_tensor,
    validate_attribution_tensor,
)
from coenergy.explainability.campaign import (
    REQUIRED_PROTOCOL_FIELDS,
    assert_protocol_parity,
    load_campaign_config,
    protocol_fingerprint,
    validate_protocol,
)
from coenergy.explainability.contracts import (
    CAPTUM_METHODS,
    SHAP_METHODS,
    SUPPORTED_LAYOUTS,
    SUPPORTED_METHODS,
    TARGET_DERIVATION_NOTES,
    ExplanationContext,
    ExplanationContractError,
    ExplanationRequest,
    OptionalDependencyError,
    file_sha256,
)
from coenergy.explainability.sampling import (
    SamplingError,
    SamplingPlan,
    deterministic_sample,
    sample_internal_validation,
)
from coenergy.explainability.storage import (
    ExplanationStore,
    ExplanationStoreError,
    aggregate_channel,
    aggregate_windows,
)

__all__ = [
    "CAPTUM_METHODS",
    "REQUIRED_PROTOCOL_FIELDS",
    "SHAP_METHODS",
    "SUPPORTED_LAYOUTS",
    "SUPPORTED_METHODS",
    "TARGET_DERIVATION_NOTES",
    "ExplanationContext",
    "ExplanationContractError",
    "ExplanationRequest",
    "ExplanationStore",
    "ExplanationStoreError",
    "OptionalDependencyError",
    "SamplingError",
    "SamplingPlan",
    "aggregate_channel",
    "aggregate_windows",
    "assert_protocol_parity",
    "build_context",
    "build_model_from_architecture",
    "canonicalize_attribution",
    "compute_input_gradients",
    "deterministic_sample",
    "file_sha256",
    "load_campaign_config",
    "load_model_from_checkpoint",
    "model_input_layout",
    "prepare_model_input",
    "protocol_fingerprint",
    "sample_internal_validation",
    "target_tensor",
    "validate_attribution_tensor",
    "validate_protocol",
]
