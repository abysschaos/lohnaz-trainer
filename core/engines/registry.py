"""2D (model_family, engine_id) registry for Lohnaz Trainer."""

from .base import ModelFamilySpec, TrainingEngineAdapter
from .fizgig_adapter import FizgigAnimaAdapter, FizgigKrea2Adapter
from .kohaku_adapter import KohakuMossAdapter

MODEL_FAMILIES = {
    "moss": ModelFamilySpec(
        family_id="moss",
        display_name="MOSS-Image (5B)",
        default_engine="kohaku",
        supported_engines=("kohaku", "fizgig"),
        status="active",
        description="OpenMOSS 5B 单流 DiT + Qwen3.5-9B + FLUX.2 VAE",
    ),
    "anima": ModelFamilySpec(
        family_id="anima",
        display_name="Anima (2B)",
        default_engine="fizgig",
        supported_engines=("fizgig",),
        status="active",
        description="CircleStone Labs 2B 二次元大模型 + Qwen3-0.6B + Qwen Image VAE",
    ),
    "krea2": ModelFamilySpec(
        family_id="krea2",
        display_name="Krea 2 (12.9B)",
        default_engine="fizgig",
        supported_engines=("fizgig",),
        status="active",
        description="12.9B MMDiT + Qwen3-VL-4B + Qwen Image VAE",
    ),
    "qwen21": ModelFamilySpec(
        family_id="qwen21",
        display_name="Qwen-Image 2.1",
        default_engine="fizgig",
        supported_engines=("fizgig",),
        status="planned",
        description="通义 Qwen-Image 2.1（含透明通道与官方 Training Adapter）",
    ),
}

ENGINE_CATALOG = {
    "kohaku": {
        "engine_id": "kohaku",
        "display_name": "kohaku | 仅 MOSS",
        "scope": "moss_only",
        "default_family": "moss",
    },
    "fizgig": {
        "engine_id": "fizgig",
        "display_name": "fizgig | 全生态",
        "scope": "multi_family",
        "default_family": "anima",
    },
}

_ADAPTER_REGISTRY: dict = {}


def register_adapter(adapter: TrainingEngineAdapter) -> None:
    """Register or replace an active (model_family, engine_id) adapter instance."""
    if not isinstance(adapter, TrainingEngineAdapter):
        raise TypeError("adapter 必须继承 TrainingEngineAdapter")
    fam = str(adapter.model_family or "").strip().lower()
    eng = str(adapter.engine_id or "").strip().lower()
    if not fam or not eng:
        raise ValueError("adapter 的 model_family 与 engine_id 不能为空")
    _ADAPTER_REGISTRY[(fam, eng)] = adapter


def unregister_adapter(model_family: str, engine_id: str) -> bool:
    """Remove a registered adapter (primarily for isolated test cleanup)."""
    key = (str(model_family or "").strip().lower(), str(engine_id or "").strip().lower())
    return _ADAPTER_REGISTRY.pop(key, None) is not None


def resolve_engine_key(model_family: str = None, engine_id: str = None) -> tuple:
    """Normalize (model_family, engine_id) and fill default engine for the family."""
    fam = str(model_family or "moss").strip().lower() or "moss"
    spec = MODEL_FAMILIES.get(fam)
    if spec is None:
        raise ValueError(f"未知的模型家族：{model_family!r}")
    eng = str(engine_id or "").strip().lower() if engine_id is not None else ""
    if not eng:
        eng = spec.default_engine
    return fam, eng


def get_adapter(model_family: str = "moss", engine_id: str = None) -> TrainingEngineAdapter:
    """Retrieve the active adapter for (model_family, engine_id) or raise a clear error."""
    fam, eng = resolve_engine_key(model_family, engine_id)
    adapter = _ADAPTER_REGISTRY.get((fam, eng))
    if adapter is None:
        spec = MODEL_FAMILIES[fam]
        if eng not in spec.supported_engines:
            raise ValueError(f"模型家族 '{fam}' 不支持引擎 '{eng}'（可选：{', '.join(spec.supported_engines)}）")
        raise KeyError(f"引擎组合 ({fam}, {eng}) 尚未接入运行态实现（当前状态：{spec.status}）")
    return adapter


def list_adapters() -> list:
    """Return all currently active adapter instances."""
    return list(_ADAPTER_REGISTRY.values())


def list_model_families(active_only: bool = False) -> list:
    """Return registered ModelFamilySpec entries, optionally filtered to those with active adapters."""
    specs = list(MODEL_FAMILIES.values())
    if not active_only:
        return specs
    active_fams = {fam for fam, _ in _ADAPTER_REGISTRY.keys()}
    return [s for s in specs if s.family_id in active_fams]


def list_engines_for_family(model_family: str, active_only: bool = False) -> list:
    """Return supported engine IDs for a model family, optionally filtered to active adapters."""
    fam, _ = resolve_engine_key(model_family, None)
    spec = MODEL_FAMILIES[fam]
    engines = list(spec.supported_engines)
    if not active_only:
        return engines
    return [eng for eng in engines if (fam, eng) in _ADAPTER_REGISTRY]


def list_families_for_engine(engine_id: str, active_only: bool = False) -> list:
    """Return ModelFamilySpec entries declared for (or active on) the given engine ID."""
    eng = str(engine_id or "").strip().lower()
    if eng not in ENGINE_CATALOG:
        raise ValueError(f"未知的训练引擎：{engine_id!r}")
    specs = [spec for spec in MODEL_FAMILIES.values() if eng in spec.supported_engines]
    if not active_only:
        return specs
    return [spec for spec in specs if (spec.family_id, eng) in _ADAPTER_REGISTRY]


def resolve_compatible_target(
    target_family: str = "moss",
    target_engine: str = None,
    *,
    changed_by: str = "family",
) -> tuple:
    """
    双向防呆解析：确保 (model_family, engine_id) 落在已兼容（优先已激活）的组合上。
    返回 (resolved_family, resolved_engine, adjust_note)。
    """
    fam = str(target_family or "moss").strip().lower() or "moss"
    if fam not in MODEL_FAMILIES:
        raise ValueError(f"未知的模型家族：{target_family!r}")
    eng_raw = str(target_engine or "").strip().lower() if target_engine is not None else ""

    if changed_by == "engine" and eng_raw:
        if eng_raw not in ENGINE_CATALOG:
            raise ValueError(f"未知的训练引擎：{target_engine!r}")
        if (fam, eng_raw) in _ADAPTER_REGISTRY:
            return fam, eng_raw, ""
        active_fams = list_families_for_engine(eng_raw, active_only=True)
        if active_fams:
            pref_fam = ENGINE_CATALOG[eng_raw]["default_family"]
            chosen = next((s for s in active_fams if s.family_id == pref_fam), active_fams[0])
            cur_spec = MODEL_FAMILIES[fam]
            if eng_raw == "kohaku":
                note = f"Kohaku 引擎仅支持 MOSS-Image，已自动将模型切换为 {chosen.display_name}"
            else:
                note = (
                    f"{cur_spec.display_name} 尚未接入 {eng_raw} 引擎，"
                    f"已自动切换至当前已就绪的 {chosen.display_name}"
                )
            return chosen.family_id, eng_raw, note
        # 引擎尚未有任何已激活家族时，回落该引擎默认家族由上层提示“暂未接入”
        return ENGINE_CATALOG[eng_raw]["default_family"], eng_raw, ""

    # changed_by == "family"
    spec = MODEL_FAMILIES[fam]
    if not eng_raw:
        return fam, spec.default_engine, ""
    if eng_raw not in spec.supported_engines or ((fam, eng_raw) not in _ADAPTER_REGISTRY and (fam, spec.default_engine) in _ADAPTER_REGISTRY):
        note = f"{spec.display_name} 仅匹配 {spec.default_engine} 引擎，已自动切换为 {spec.default_engine}"
        return fam, spec.default_engine, note
    return fam, eng_raw, ""


register_adapter(KohakuMossAdapter())
register_adapter(FizgigAnimaAdapter())
register_adapter(FizgigKrea2Adapter())
