"""2D (model_family, engine_id) training engine adapter layer."""

from .base import (
    EngineCapabilities,
    ModelFamilySpec,
    ModelSlotSpec,
    TrainingEngineAdapter,
)
from .fizgig_adapter import FizgigAnimaAdapter, FizgigBaseAdapter, FizgigKrea2Adapter
from .kohaku_adapter import KohakuMossAdapter
from .registry import (
    ENGINE_CATALOG,
    MODEL_FAMILIES,
    get_adapter,
    list_adapters,
    list_engines_for_family,
    list_families_for_engine,
    list_model_families,
    register_adapter,
    resolve_compatible_target,
    resolve_engine_key,
    unregister_adapter,
)

__all__ = [
    "EngineCapabilities",
    "ModelSlotSpec",
    "ModelFamilySpec",
    "TrainingEngineAdapter",
    "KohakuMossAdapter",
    "FizgigBaseAdapter",
    "FizgigAnimaAdapter",
    "FizgigKrea2Adapter",
    "ENGINE_CATALOG",
    "MODEL_FAMILIES",
    "register_adapter",
    "unregister_adapter",
    "resolve_engine_key",
    "resolve_compatible_target",
    "get_adapter",
    "list_adapters",
    "list_model_families",
    "list_engines_for_family",
    "list_families_for_engine",
]
