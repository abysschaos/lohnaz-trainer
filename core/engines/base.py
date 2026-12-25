"""Abstract contracts for the 2D (model_family, engine_id) training adapter architecture."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from ..config_store import PROJECT_ROOT


@dataclass(frozen=True)
class EngineCapabilities:
    """Declarative feature matrix exposed by a training engine adapter."""

    supports_token_packing: bool = False
    supports_jsonl_native: bool = False
    supports_multi_subset: bool = True
    supports_ddp: bool = False
    supports_training_share: bool = False
    supports_dual_gpu_cache: bool = False
    supports_slide_timestep: bool = False
    supports_power_ema: bool = False
    supports_teacher_distill: bool = False
    supports_dora: bool = False
    supports_lokr: bool = False
    supports_oft: bool = False
    supports_tlora: bool = False
    supports_repair_studio: bool = False
    supports_local_train: bool = True
    supports_cloud_kaggle: bool = True
    caption_paradigm: str = "natural_language"
    dataset_config_format: str = "python_data_py"
    supported_compute_targets: tuple = ("local",)


@dataclass(frozen=True)
class ModelSlotSpec:
    """Base model component slot required by an adapter (Transformer / TE / VAE)."""

    slot_key: str
    config_key: str
    category: str
    label: str
    required: bool = True
    shared_asset_id: str = ""
    catalog_keys: tuple = ()


@dataclass(frozen=True)
class ModelFamilySpec:
    """Metadata describing a supported or planned base model family."""

    family_id: str
    display_name: str
    default_engine: str
    supported_engines: tuple
    status: str = "active"
    description: str = ""


class TrainingEngineAdapter(ABC):
    """Unified backend interface decoupling model/engine specifics from UI and cloud orchestration."""

    @property
    @abstractmethod
    def engine_id(self) -> str:
        """Unique engine identifier (e.g. 'kohaku', 'fizgig')."""

    @property
    @abstractmethod
    def model_family(self) -> str:
        """Base model family identifier (e.g. 'moss', 'anima', 'krea2', 'qwen21')."""

    @property
    @abstractmethod
    def display_name(self) -> str:
        """Human-readable label for this (model_family, engine) combination."""

    @property
    @abstractmethod
    def repo_slug(self) -> str:
        """Upstream GitHub owner/repo slug for engine source sync."""

    @property
    @abstractmethod
    def capabilities(self) -> EngineCapabilities:
        """Static capability flags describing supported features."""

    @abstractmethod
    def get_trainer_dir(self, project_root: Path = PROJECT_ROOT) -> Path:
        """Return the local directory housing the engine checkout."""

    @abstractmethod
    def is_installed(self, project_root: Path = PROJECT_ROOT) -> bool:
        """Check whether the local engine checkout is ready."""

    @abstractmethod
    def get_model_slots(self) -> list:
        """Return ordered ModelSlotSpec objects required by this model family."""

    @abstractmethod
    def get_model_catalog(self) -> dict:
        """Return downloadable/discoverable model catalog entries for this model family."""

    @abstractmethod
    def get_presets(self) -> list:
        """Return preset dictionaries supported by this adapter."""

    @abstractmethod
    def get_preset_by_id(self, preset_id: str) -> Optional[dict]:
        """Look up a single preset by ID."""

    @abstractmethod
    def resolve_preset_for_target(self, preset_id: str, target_compute: str = "local") -> tuple:
        """Resolve preset parameters calibrated for a target compute profile."""

    @abstractmethod
    def validate_params(self, raw: dict) -> tuple:
        """Validate and normalize raw training params into (cleaned_dict, error_or_none)."""

    @abstractmethod
    def estimate_exposure_and_steps(self, **kwargs) -> dict:
        """Estimate total exposures, effective batch, and recommended optimizer steps."""

    @abstractmethod
    def build_local_command(
        self,
        cleaned: dict,
        mode_code: str,
        subsets_manifest_path=None,
        train_python: str = "",
        gpu_device: str = "",
    ) -> list:
        """Assemble the subprocess argv list for local training."""

    @abstractmethod
    def build_cloud_payload(self, cfg: dict) -> dict:
        """Build the sanitized cloud training payload dict."""

    @abstractmethod
    def get_cloud_entrypoint_script(self, project_root: Path = PROJECT_ROOT) -> Path:
        """Return the cloud runner script path packaged into Kaggle bundles."""

    @abstractmethod
    def parse_log_line(self, line: str) -> Optional[dict]:
        """Parse a stdout/log line into normalized progress metrics, or None."""

    @abstractmethod
    def get_runtime_requirements(self) -> dict:
        """Return isolated runtime specifications (python, torch, transformers, overlay)."""
