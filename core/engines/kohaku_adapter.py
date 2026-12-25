"""KohakuMossTrainer adapter implementing the unified TrainingEngineAdapter contract."""

import json
import re
from pathlib import Path
from typing import Optional

from ..config_store import (
    PROJECT_ROOT,
    compute_exposure_summary,
    is_trainer_ready,
)
from ..env_manager import ENGINE_RUNTIME_SPECS, TRAINER_REQUIRED_PACKAGES
from ..model_downloader import get_model_catalog_for_family
from ..presets import PRESETS, get_preset_by_id as _get_preset_by_id, resolve_preset_for_target as _resolve_preset_for_target
from ..trainer_runner import build_train_command, validate_training_params
from .base import EngineCapabilities, ModelSlotSpec, TrainingEngineAdapter

_STEP_PAIR_RE = re.compile(r"\bstep\s*[:=]?\s*(\d+)\s*/\s*(\d+)", re.IGNORECASE)
_STEP_SINGLE_RE = re.compile(r"\bstep\s*[:=]?\s*(\d+)\b", re.IGNORECASE)
_LOSS_RE = re.compile(r"\b(?:loss|train_loss)\s*[:=]\s*([0-9]+(?:\.[0-9]+)?(?:[eE][+-]?\d+)?)", re.IGNORECASE)
_LR_RE = re.compile(r"\blr\s*[:=]\s*([0-9]+(?:\.[0-9]+)?(?:[eE][+-]?\d+)?)", re.IGNORECASE)

_KOHAKU_CAPABILITIES = EngineCapabilities(
    supports_token_packing=True,
    supports_jsonl_native=True,
    supports_multi_subset=True,
    supports_ddp=True,
    supports_training_share=False,
    supports_dual_gpu_cache=False,
    supports_slide_timestep=True,
    supports_power_ema=True,
    supports_teacher_distill=True,
    supports_dora=True,
    supports_lokr=True,
    supports_oft=True,
    supports_tlora=True,
    supports_repair_studio=False,
    supports_local_train=True,
    supports_cloud_kaggle=True,
    caption_paradigm="natural_language",
    dataset_config_format="python_data_py",
    supported_compute_targets=("local", "kaggle_t4x2", "kaggle_t4x1"),
)

_MOSS_MODEL_SLOTS = (
    ModelSlotSpec(
        slot_key="transformer",
        config_key="transformer_path",
        category="diffusion_models",
        label="MOSS-Image DiT 底座",
        required=True,
        shared_asset_id="moss_dit",
        catalog_keys=("heal_int8", "heal_bf16", "base_int8", "base_bf16"),
    ),
    ModelSlotSpec(
        slot_key="text_encoder",
        config_key="text_encoder_path",
        category="text_encoders",
        label="Qwen3.5-9B 文本编码器",
        required=True,
        shared_asset_id="qwen3_5_9b",
        catalog_keys=("te_int8", "te_bf16"),
    ),
    ModelSlotSpec(
        slot_key="vae",
        config_key="vae_path",
        category="vae",
        label="FLUX.2 VAE",
        required=True,
        shared_asset_id="flux2_vae_small",
        catalog_keys=("vae_small",),
    ),
)


class KohakuMossAdapter(TrainingEngineAdapter):
    """Concrete adapter delegating MOSS-Image training operations to existing Kohaku helpers."""

    @property
    def engine_id(self) -> str:
        return "kohaku"

    @property
    def model_family(self) -> str:
        return "moss"

    @property
    def display_name(self) -> str:
        return "MOSS-Image (KohakuMossTrainer)"

    @property
    def repo_slug(self) -> str:
        return "KohakuBlueleaf/KohakuMossTrainer"

    @property
    def capabilities(self) -> EngineCapabilities:
        return _KOHAKU_CAPABILITIES

    def get_trainer_dir(self, project_root: Path = PROJECT_ROOT) -> Path:
        return Path(project_root) / "KohakuMossTrainer"

    def is_installed(self, project_root: Path = PROJECT_ROOT) -> bool:
        return is_trainer_ready(self.get_trainer_dir(project_root))

    def get_model_slots(self) -> list:
        return list(_MOSS_MODEL_SLOTS)

    def get_model_catalog(self) -> dict:
        return get_model_catalog_for_family("moss")

    def get_presets(self) -> list:
        return list(PRESETS)

    def get_preset_by_id(self, preset_id: str) -> Optional[dict]:
        return _get_preset_by_id(preset_id)

    def resolve_preset_for_target(self, preset_id: str, target_compute: str = "local") -> tuple:
        return _resolve_preset_for_target(preset_id, target_compute)

    def validate_params(self, raw: dict) -> tuple:
        return validate_training_params(raw)

    def estimate_exposure_and_steps(self, **kwargs) -> dict:
        (
            is_multi,
            img_count,
            factor,
            epochs,
            total_exposures,
            recommended_steps,
            eff_batch,
            imgs_per_pack,
            grad_acc,
            timestep_mu,
            divisor,
        ) = compute_exposure_summary(**kwargs)
        return {
            "is_multi": is_multi,
            "img_count": img_count,
            "factor": factor,
            "epochs": epochs,
            "total_exposures": total_exposures,
            "recommended_steps": recommended_steps,
            "eff_batch": eff_batch,
            "imgs_per_pack": imgs_per_pack,
            "grad_acc": grad_acc,
            "timestep_mu": timestep_mu,
            "divisor": divisor,
        }

    def build_local_command(
        self,
        cleaned: dict,
        mode_code: str,
        subsets_manifest_path=None,
        train_python: str = "",
        gpu_device: str = "",
    ) -> list:
        return build_train_command(
            cleaned,
            mode_code,
            subsets_manifest_path=subsets_manifest_path,
            train_python=train_python,
            gpu_device=gpu_device,
        )

    def build_cloud_payload(self, cfg: dict) -> dict:
        from ..kaggle_bridge import build_cloud_config_payload

        return build_cloud_config_payload(cfg, cfg)

    def get_cloud_entrypoint_script(self, project_root: Path = PROJECT_ROOT) -> Path:
        return Path(project_root) / "train_moss.py"

    def parse_log_line(self, line: str) -> Optional[dict]:
        text = str(line or "").strip()
        if not text:
            return None

        if text.startswith("{") and text.endswith("}"):
            try:
                obj = json.loads(text)
            except Exception:
                obj = None
            if isinstance(obj, dict) and ("step" in obj or "loss" in obj):
                step_val = obj.get("step")
                total_val = obj.get("total_steps")
                loss_val = obj.get("loss", obj.get("train_loss"))
                lr_val = obj.get("lr")
                return {
                    "step": int(step_val) if step_val is not None else None,
                    "total_steps": int(total_val) if total_val is not None else None,
                    "loss": float(loss_val) if loss_val is not None else None,
                    "lr": float(lr_val) if lr_val is not None else None,
                }

        step_num = None
        total_steps = None
        m_pair = _STEP_PAIR_RE.search(text)
        if m_pair:
            step_num = int(m_pair.group(1))
            total_steps = int(m_pair.group(2))
        else:
            m_single = _STEP_SINGLE_RE.search(text)
            if m_single:
                step_num = int(m_single.group(1))

        m_loss = _LOSS_RE.search(text)
        loss_num = float(m_loss.group(1)) if m_loss else None
        m_lr = _LR_RE.search(text)
        lr_num = float(m_lr.group(1)) if m_lr else None

        if step_num is None and loss_num is None:
            return None
        return {
            "step": step_num,
            "total_steps": total_steps,
            "loss": loss_num,
            "lr": lr_num,
        }

    def get_runtime_requirements(self) -> dict:
        spec = dict(ENGINE_RUNTIME_SPECS["kohaku"])
        spec["required_packages"] = list(TRAINER_REQUIRED_PACKAGES)
        return spec
