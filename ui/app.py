"""Main orchestrator window (ModernLocalTrainerGUI) and desktop GUI entrypoint (run_gui)."""

import ctypes
import datetime
import io
import json
import os
import queue
import re
import secrets
import shutil
import subprocess
import sys
import threading
import time
import tkinter as tk
import traceback
import urllib.request
import webbrowser
import zipfile
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from core import (
    ADVANCED_DEFAULTS,
    APP_NAME,
    DEFAULT_ENGINE_ID,
    DEFAULT_MODEL_FAMILY,
    MACHINE_ENV_KEYS,
    MODEL_CATALOG,
    NO_WINDOW,
    OperationCancelledError,
    PRESETS,
    PROFILE_CATEGORIES,
    PROJECT_ROOT,
    audit_profile_privacy,
    bootstrap_local_runtime,
    build_config_from_preset,
    build_engine_train_command,
    build_runtime_pythonpath,
    build_train_command,
    check_app_update,
    check_trainer_update,
    cleanup_workspace_staging,
    compute_exposure_summary,
    compute_profile_diff,
    count_images_in_dir,
    create_continue_task_profile,
    delete_hf_token,
    delete_kaggle_kernel,
    delete_task_profile,
    derive_interactive_kernel_slug,
    detect_local_gpus,
    detect_missing_engine_runtime,
    detect_missing_system_toolchains,
    diagnose_kaggle_queue_blockers,
    discover_default_comfy_models,
    download_and_verify_release_zip,
    download_missing_models,
    duplicate_task_profile,
    export_diagnostic_bundle,
    export_doctor_report,
    export_manual_upload_bundle,
    export_task_profile_to_file,
    extract_kaggle_outputs_from_dir,
    fetch_kaggle_kernel_logs,
    fetch_kaggle_kernel_status,
    find_kaggle_cli,
    force_kill_process_tree,
    format_bytes_human,
    format_profile_summary,
    generate_apply_update_script,
    get_adapter,
    get_hf_token_path,
    get_local_fizgig_version,
    get_logs_dir,
    get_model_resume_status,
    get_preset_by_id,
    get_safe_ascii_cache_env,
    import_kaggle_json,
    import_task_profile_from_file,
    init_app_logging,
    install_global_exception_hooks,
    install_hf_hub_package,
    install_kaggle_cli,
    is_fizgig_ready,
    is_project_isolated_python,
    is_trainer_ready,
    launch_elevated_toolchain_installer,
    list_engines_for_family,
    list_model_families,
    list_task_profiles,
    load_app_version,
    load_local_config,
    load_task_profile,
    log_app_event,
    normalize_hf_dataset_repo,
    normalize_local_config,
    open_in_explorer,
    probe_gpu_quick,
    probe_host_system_toolchains,
    probe_models_for_family,
    probe_python_runtime,
    pull_and_extract_kaggle_outputs,
    push_kaggle_kernel,
    read_hf_token,
    read_kaggle_credentials,
    read_r2_credentials,
    recommend_save_every_and_ema,
    record_crash_report,
    record_profile_kaggle_project,
    remove_profile_kaggle_project,
    rename_task_profile,
    request_graceful_pause,
    rescue_latest_weights,
    resolve_compute_target_budget,
    resolve_effective_vram_label,
    resolve_max_tokens_budget,
    resolve_preset_for_target,
    resolve_train_python,
    run_engine_doctor,
    run_kohakumoss_doctor,
    sanitize_config_for_support,
    sanitize_external_dataset_url,
    sanitize_kaggle_slug,
    sanitize_log_text,
    sanitize_profile_config,
    sanitize_profile_id,
    save_hf_token,
    save_kaggle_credentials,
    save_local_config,
    save_r2_credentials,
    save_task_profile,
    select_best_train_python,
    stage_dataset_bundle,
    stage_interactive_notebook_bundle,
    stage_kernel_bundle,
    test_kaggle_connection,
    toggle_pin_task_profile,
    touch_profile_loaded,
    update_trainer_engine_clean,
    upload_dataset_to_cloudflare_r2,
    upload_dataset_to_hf_repo,
    upload_external_dataset,
    upload_kaggle_dataset,
    validate_engine_params,
    validate_training_params,
)
from .controllers import EngineController, ProfileController, UpdateController
from .monitor_panel import MonitorPanel
from .tab_cloud import build_cloud_tab
from .tab_dataset import build_dataset_tab
from .tab_help import build_help_tab
from .tab_models import build_models_tab, rebuild_model_slots_ui
from .tab_profiles import build_profiles_tab
from .tab_train import build_train_tab, rebuild_preset_buttons
from .theme import (
    PALETTE,
    apply_dark_theme,
    apply_theme,
    apply_windows_dark_titlebar,
    apply_windows_titlebar_theme,
    build_color_remap,
    normalize_theme_mode,
    resolve_preset_button_bg,
    retheme_widget_tree,
)
from .widgets import (
    FlatButton,
    HoverTooltip,
    SegmentedSelector,
    ToggleButton,
    create_busy_progress_dialog,
    create_download_progress_dialog,
    show_error_report_dialog,
    show_text_viewer_dialog,
)

APP_VERSION = load_app_version()


def _configure_windows_shell_ui():
    """在 Windows 下启用高分屏缩放与独立任务栏图标标识。"""
    if os.name != "nt":
        return
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        pass
    try:
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("OpenMOSS.MOSSImage.LoRATrainer.1")
    except Exception:
        pass


class ModernLocalTrainerGUI:
    """Lohnaz Trainer 多引擎 6-Tab 分区式本地与云端 LoRA 训练控制台。"""

    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title(f"{APP_NAME} 多引擎 LoRA 训练控制台 v{APP_VERSION}")
        self.root.geometry("1420x900")
        self.root.minsize(1220, 760)

        icon_path = PROJECT_ROOT / "assets" / "moss_trainer.ico"
        if icon_path.exists():
            try:
                self.root.iconbitmap(str(icon_path))
            except Exception:
                pass

        self.config_file = PROJECT_ROOT / "local_config.json"
        saved_cfg = normalize_local_config(load_local_config(self.config_file))
        self.ui_theme = normalize_theme_mode(saved_cfg.get("ui_theme", "dark"))
        self.var_ui_theme = tk.StringVar(value=self.ui_theme)
        apply_theme(self.root, self.ui_theme)
        self._sync_palette_attrs()
        init_app_logging(PROJECT_ROOT)
        log_app_event("INFO", f"{APP_NAME} 启动 (版本 {APP_VERSION}, 解释器: {sys.executable})")
        self.root.report_callback_exception = self._handle_tk_callback_exception
        self._last_doctor_result = {}
        install_global_exception_hooks(
            context_provider=lambda: self._collect_support_context(),
            on_error_ui=lambda summary, tb_txt, cpath: self._enqueue_ui(
                lambda s=summary, t=tb_txt, cp=cpath: self._show_uncaught_error_ui(s, t, cp)
            ),
            project_root=PROJECT_ROOT,
        )

        self.is_training = False
        self.process = None
        self._pause_requested = False
        self._user_stopped = False
        self._adv_expanded = False
        self._closing = False
        self._cloud_busy = False
        self._cloud_cancel_event = None
        self._cloud_active_proc = None
        self._cloud_active_procs = set()
        self._cloud_proc_lock = threading.Lock()
        self._cloud_worker_gen = 0
        self._cloud_cancel_watchdog = None
        self._cloud_task_kind = ""
        self._cloud_poll_job = None
        self._diag_busy = False
        self._kaggle_cli_info = None
        self._ui_queue = queue.SimpleQueue()
        self._ui_queue_job = None
        self._dirty_check_job = None
        self._managed_after_jobs = set()
        self._suppress_var_traces = False
        self.preset_buttons = {}
        self._preset_base_styles = {}
        self._active_preset_id = None
        self.cloud_action_buttons = []
        self.detected_vram_gb = 8.0
        self.profiles_dir = PROJECT_ROOT / "task_profiles"
        self._active_profile_record = None
        self._active_profile_snapshot = None
        self._profile_records_cache = []
        self._profile_quick_choices = {}
        self.tab_index_map = {}
        self.tab_scroll_map = {}
        self.active_profile_id = str(saved_cfg.get("active_profile_id", "") or "").strip()
        self._engine_runtimes = saved_cfg.get("engine_runtimes") or {}
        self._engine_models = saved_cfg.get("engine_models") or {}
        self.extra_model_slot_vars = {}

        self.engine_ctrl = EngineController(self)
        self.update_ctrl = UpdateController(self)
        self.profile_ctrl = ProfileController(self)

        self.active_adapter = self.engine_ctrl.resolve_active_adapter(
            saved_cfg.get("active_model_family", DEFAULT_MODEL_FAMILY),
            saved_cfg.get("active_engine", DEFAULT_ENGINE_ID),
        )
        self.var_model_family = tk.StringVar(value=self.active_adapter.model_family)
        self.var_engine_id = tk.StringVar(value=self.active_adapter.engine_id)
        self.var_header_family_sel = tk.StringVar(
            value=self.engine_ctrl.format_family_value(self.active_adapter.model_family)
        )
        self.var_header_engine_sel = tk.StringVar(
            value=self.engine_ctrl.format_engine_value(self.active_adapter.model_family, self.active_adapter.engine_id)
        )
        self.var_header_active_route = tk.StringVar(
            value=f"🎯 {self.active_adapter.display_name} [{self.active_adapter.engine_id}] · 切换"
        )
        self.var_guide_route_summary = tk.StringVar(value="")
        self.var_guide_step_dataset = tk.StringVar(value="⏳ 正在统计图集目录...")
        self.var_guide_step_models = tk.StringVar(value="⏳ 正在检测底层大模型...")
        self.var_guide_step_engine = tk.StringVar(value="⏳ 正在检测训练引擎与环境...")
        self.var_guide_step_launch = tk.StringVar(value="⏳ 等待就绪...")
        self.var_guide_quick_preset = tk.StringVar(value="")
        self.guide_ecosystem_buttons = {}
        self._guide_preset_id_map = {}
        self.var_preset_section_title = tk.StringVar(
            value=f"💡 一键载入黄金调参场景模板 ({len(self.active_adapter.get_presets())} 套预设即点即用 · 悬浮参数名可看中文说明)"
        )
        self.var_engine_card_title = tk.StringVar(
            value=f"🧩 底层训练核心引擎 ({self.active_adapter.display_name})"
        )

        # ==================== 全局状态与训练超参变量（含跨机失效路径自愈） ====================
        default_dataset_dir = str((PROJECT_ROOT / "dataset").resolve())
        saved_data_dir = str(saved_cfg.get("data_dir", "") or "").strip()
        if not saved_data_dir or not os.path.exists(saved_data_dir):
            saved_data_dir = default_dataset_dir
        self.var_data_dir = tk.StringVar(value=saved_data_dir)
        self.var_multi_subset = tk.BooleanVar(value=bool(saved_cfg.get("multi_subset", False)))

        raw_subsets = saved_cfg.get("subsets", [])
        if isinstance(raw_subsets, list) and len(raw_subsets) > 0:
            self.subsets = [dict(x) for x in raw_subsets if isinstance(x, dict)]
        else:
            self.subsets = []
        if not self.subsets:
            self.subsets = [{
                "name": "main_dataset",
                "path": self.var_data_dir.get() or default_dataset_dir,
                "repeats": int(saved_cfg.get("repeats", 6) or 6),
                "trigger": str(saved_cfg.get("trigger_word", "")),
                "enabled": True,
            }]

        saved_comfy_dir = str(saved_cfg.get("comfy_models_dir", "") or "").strip()
        self.var_comfy_dir = tk.StringVar(
            value=saved_comfy_dir if (saved_comfy_dir and os.path.exists(saved_comfy_dir)) else ""
        )
        default_output_dir = str((PROJECT_ROOT / "output").resolve())
        saved_out_dir = str(saved_cfg.get("output_dir", "") or "").strip()
        if not saved_out_dir:
            saved_out_dir = default_output_dir
        else:
            out_drive = Path(saved_out_dir).drive
            if out_drive and not os.path.exists(out_drive + os.sep):
                saved_out_dir = default_output_dir
        self.var_output_dir = tk.StringVar(value=saved_out_dir)
        self.var_lora_name = tk.StringVar(value=saved_cfg.get("lora_name", "my_moss_lora"))
        self.var_trigger = tk.StringVar(value=saved_cfg.get("trigger_word", ""))

        saved_tr_py = str(saved_cfg.get("train_python", "") or "").strip()
        if saved_tr_py and not is_project_isolated_python(saved_tr_py, PROJECT_ROOT, require_exists=True):
            saved_tr_py = ""
        self.var_train_python = tk.StringVar(value=saved_tr_py)
        self.var_train_env_stat = tk.StringVar(value="⏳ 正在检测当前引擎独立虚拟环境...")
        self.var_gpu_device = tk.StringVar(value=str(saved_cfg.get("gpu_device", "auto") or "auto").strip())
        self._skipped_update_version = str(saved_cfg.get("skipped_update_version", "") or "").strip()
        self._latest_update_info = None
        self._latest_trainer_update_info = None
        self._detected_gpus_cache = []

        self.var_transformer_path = tk.StringVar(value=saved_cfg.get("transformer_path", ""))
        self.var_text_encoder_path = tk.StringVar(value=saved_cfg.get("text_encoder_path", ""))
        self.var_vae_path = tk.StringVar(value=saved_cfg.get("vae_path", ""))
        self.var_copy_comfy = tk.BooleanVar(value=bool(saved_cfg.get("copy_to_comfy_loras", False)))

        self.var_precision = tk.StringVar(value=saved_cfg.get("precision", "bf16"))
        self.var_base_precision = tk.StringVar(value=saved_cfg.get("base_precision", "auto"))
        raw_vram_cfg = str(saved_cfg.get("vram_preset", "auto") or "auto").strip().lower()
        if raw_vram_cfg not in ("auto", "6g", "8g", "12g", "16g", "24g"):
            raw_vram_cfg = "auto"
        self.var_vram_preset = tk.StringVar(value=raw_vram_cfg)
        self._has_saved_resolution = "resolution" in saved_cfg
        self.var_resolution = tk.StringVar(value=str(saved_cfg.get("resolution", "1024")))
        self.var_text_device = tk.StringVar(value=saved_cfg.get("text_device", "cpu"))
        self.var_vae_device = tk.StringVar(value=saved_cfg.get("vae_device", "cuda"))
        self.var_algo = tk.StringVar(value=saved_cfg.get("algo", "lora"))
        self.var_dora = tk.BooleanVar(value=bool(saved_cfg.get("dora", False)))
        self.var_target_preset = tk.StringVar(value=saved_cfg.get("target_preset", "attn-mlp"))
        self.var_loraplus_ratio = tk.StringVar(value=str(saved_cfg.get("loraplus_ratio", "1.0")))
        self.var_rank = tk.StringVar(value=str(saved_cfg.get("rank", "32")))
        self.var_alpha = tk.StringVar(value=str(saved_cfg.get("alpha", "32.0")))
        self.var_lr = tk.StringVar(value=str(saved_cfg.get("lr", "1e-4")))
        self.var_repeats = tk.StringVar(value=str(saved_cfg.get("repeats", "6")))
        self.var_epochs = tk.StringVar(value=str(saved_cfg.get("epochs", "4")))
        self.var_steps = tk.StringVar(value=str(saved_cfg.get("steps", "600")))
        self.var_save_every = tk.StringVar(value=str(saved_cfg.get("save_every", "100")))
        self.var_grad_acc = tk.StringVar(value=str(saved_cfg.get("grad_acc", "1")))
        self.var_timestep_mu = tk.StringVar(value=str(saved_cfg.get("timestep_mu", "-1.09")))
        self.var_tune = tk.StringVar(value=saved_cfg.get("tune", "off"))

        # 18 项折叠高阶专业参数
        self.var_lokr_factor = tk.StringVar(value=str(saved_cfg.get("lokr_factor", ADVANCED_DEFAULTS["lokr_factor"])))
        self.var_lokr_full_matrix = tk.BooleanVar(
            value=bool(saved_cfg.get("lokr_full_matrix", ADVANCED_DEFAULTS["lokr_full_matrix"]))
        )
        self.var_lokr_decompose_both = tk.BooleanVar(
            value=bool(saved_cfg.get("lokr_decompose_both", ADVANCED_DEFAULTS["lokr_decompose_both"]))
        )
        self.var_train_norms = tk.BooleanVar(value=bool(saved_cfg.get("train_norms", ADVANCED_DEFAULTS["train_norms"])))
        self.var_rank_dropout = tk.StringVar(value=str(saved_cfg.get("rank_dropout", ADVANCED_DEFAULTS["rank_dropout"])))
        self.var_module_dropout = tk.StringVar(value=str(saved_cfg.get("module_dropout", ADVANCED_DEFAULTS["module_dropout"])))
        self.var_input_dropout = tk.StringVar(value=str(saved_cfg.get("input_dropout", ADVANCED_DEFAULTS["input_dropout"])))
        self.var_optimizer = tk.StringVar(value=str(saved_cfg.get("optimizer", ADVANCED_DEFAULTS["optimizer"])))
        self.var_lr_scheduler = tk.StringVar(value=str(saved_cfg.get("lr_scheduler", ADVANCED_DEFAULTS["lr_scheduler"])))
        self.var_warmup_steps = tk.StringVar(value=str(saved_cfg.get("warmup_steps", ADVANCED_DEFAULTS["warmup_steps"])))
        self.var_weight_decay = tk.StringVar(value=str(saved_cfg.get("weight_decay", ADVANCED_DEFAULTS["weight_decay"])))
        self.var_wd_rules = tk.StringVar(value=str(saved_cfg.get("wd_rules", ADVANCED_DEFAULTS["wd_rules"])))
        self.var_ema = tk.StringVar(value=str(saved_cfg.get("ema", ADVANCED_DEFAULTS["ema"])))
        self.var_timestep = tk.StringVar(value=str(saved_cfg.get("timestep", ADVANCED_DEFAULTS["timestep"])))
        self.var_timestep_mu_end = tk.StringVar(
            value=str(saved_cfg.get("timestep_mu_end", ADVANCED_DEFAULTS["timestep_mu_end"]))
        )
        self.var_timestep_slide_window = tk.StringVar(
            value=str(saved_cfg.get("timestep_slide_window", ADVANCED_DEFAULTS["timestep_slide_window"]))
        )
        self.var_text_drop = tk.StringVar(value=str(saved_cfg.get("text_drop", ADVANCED_DEFAULTS["text_drop"])))
        self.var_flip = tk.BooleanVar(value=bool(saved_cfg.get("flip", ADVANCED_DEFAULTS["flip"])))
        self.var_seed = tk.StringVar(value=str(saved_cfg.get("seed", ADVANCED_DEFAULTS["seed"])))
        self.var_save_format = tk.StringVar(value=str(saved_cfg.get("save_format", ADVANCED_DEFAULTS["save_format"])))
        self.var_caption_template = tk.StringVar(
            value=str(saved_cfg.get("caption_template", ADVANCED_DEFAULTS["caption_template"]))
        )
        self.var_caption_p_nl = tk.StringVar(value=str(saved_cfg.get("caption_p_nl", ADVANCED_DEFAULTS["caption_p_nl"])))
        self.var_caption_variants = tk.StringVar(
            value=str(saved_cfg.get("caption_variants", ADVANCED_DEFAULTS["caption_variants"]))
        )
        self.var_int8_compute = tk.BooleanVar(
            value=bool(saved_cfg.get("int8_compute", ADVANCED_DEFAULTS["int8_compute"]))
        )
        self.var_compile_mode = tk.StringVar(value=str(saved_cfg.get("compile_mode", ADVANCED_DEFAULTS["compile_mode"])))
        self.var_step_release = tk.StringVar(value=str(saved_cfg.get("step_release", ADVANCED_DEFAULTS["step_release"])))
        self.var_sample_every = tk.StringVar(value=str(saved_cfg.get("sample_every", ADVANCED_DEFAULTS["sample_every"])))
        self.var_sample_prompt = tk.StringVar(value=str(saved_cfg.get("sample_prompt", ADVANCED_DEFAULTS["sample_prompt"])))
        self.var_teacher_mode = tk.StringVar(value=str(saved_cfg.get("teacher_mode", ADVANCED_DEFAULTS["teacher_mode"])))
        self.var_distill_weight = tk.StringVar(
            value=str(saved_cfg.get("distill_weight", ADVANCED_DEFAULTS["distill_weight"]))
        )
        self.var_resample = tk.StringVar(value=str(saved_cfg.get("resample", ADVANCED_DEFAULTS["resample"])))
        self.var_background = tk.StringVar(value=str(saved_cfg.get("background", ADVANCED_DEFAULTS["background"])))
        self.var_tlora_min_rank = tk.StringVar(value=str(saved_cfg.get("tlora_min_rank", ADVANCED_DEFAULTS["tlora_min_rank"])))
        self.var_tlora_alpha = tk.StringVar(value=str(saved_cfg.get("tlora_alpha", ADVANCED_DEFAULTS["tlora_alpha"])))

        self.var_train_mode = tk.StringVar(value=saved_cfg.get("train_mode", "fresh"))
        self.var_resume_path = tk.StringVar(value=saved_cfg.get("resume_path", ""))

        # 云端遥控配置变量（注意：var_kaggle_api_key 绝不落盘至 local_config.json）
        creds_snap = read_kaggle_credentials()
        default_lora_slug = str(saved_cfg.get("lora_name", "my_moss_lora") or "my_moss_lora").strip()
        k_user_init = str(saved_cfg.get("kaggle_username") or creds_snap.get("username", "") or "").strip()
        k_acc_init = str(saved_cfg.get("kaggle_accelerator", "NvidiaTeslaT4") or "NvidiaTeslaT4").strip()
        if k_acc_init not in ("NvidiaTeslaT4", "default_gpu", "NvidiaTeslaP100"):
            k_acc_init = "NvidiaTeslaT4"
        k_var_init = str(saved_cfg.get("kaggle_variant", "heal") or "heal").strip().lower()
        if k_var_init not in ("heal", "base", "sft"):
            k_var_init = "heal"
        k_quant_init = str(saved_cfg.get("kaggle_base_quant", "auto") or "auto").strip().lower()
        if k_quant_init not in ("auto", "int8", "full"):
            k_quant_init = "auto"

        self.var_kaggle_username = tk.StringVar(value=k_user_init)
        self.var_kaggle_api_key = tk.StringVar(value="")
        self.var_kaggle_dataset_slug = tk.StringVar(
            value=str(saved_cfg.get("kaggle_dataset_slug") or sanitize_kaggle_slug(f"{default_lora_slug}-data"))
        )
        self.var_kaggle_kernel_slug = tk.StringVar(
            value=str(saved_cfg.get("kaggle_kernel_slug") or sanitize_kaggle_slug(f"{default_lora_slug}-train", prefix="moss-train"))
        )
        self.var_kaggle_accelerator = tk.StringVar(value=k_acc_init)
        self.var_kaggle_variant = tk.StringVar(value=k_var_init)
        self.var_kaggle_base_quant = tk.StringVar(value=k_quant_init)
        k_src_init = str(saved_cfg.get("kaggle_dataset_source", "local") or "local").strip().lower()
        if k_src_init not in ("local", "hf", "url", "r2"):
            k_src_init = "local"
        self.var_kaggle_dataset_source = tk.StringVar(value=k_src_init)
        self.var_external_dataset_url = tk.StringVar(
            value=sanitize_external_dataset_url(saved_cfg.get("external_dataset_url", ""))
        )
        self.var_hf_dataset_repo = tk.StringVar(value=str(saved_cfg.get("hf_dataset_repo", "") or "").strip())
        self.var_hf_dataset_subdir = tk.StringVar(value=str(saved_cfg.get("hf_dataset_subdir", "") or "").strip())
        self.var_hf_upload_local = tk.BooleanVar(value=bool(saved_cfg.get("hf_upload_local", True)))
        # HF Access Token 仅存官方标准路径 ~/.cache/huggingface/token 或内存，绝不写入 local_config.json / 任务档案
        hf_snap = read_hf_token()
        self.var_hf_token = tk.StringVar(value=str(hf_snap.get("token", "") or "").strip())
        self.var_hf_token_status = tk.StringVar(value="")

        # Cloudflare R2 对象存储变量（Secret 仅保存在 ~/.kaggle/r2_credentials.json，绝不写入 local_config.json）
        r2_snap = read_r2_credentials()
        self.var_r2_account_id = tk.StringVar(value=str(saved_cfg.get("r2_account_id") or r2_snap.get("account_id", "") or "").strip())
        self.var_r2_bucket = tk.StringVar(value=str(saved_cfg.get("r2_bucket") or r2_snap.get("bucket", "") or "").strip())
        self.var_r2_prefix = tk.StringVar(value=str(saved_cfg.get("r2_prefix", "moss-datasets") or "moss-datasets").strip())
        self.var_r2_access_key_id = tk.StringVar(value=str(saved_cfg.get("r2_access_key_id") or r2_snap.get("access_key_id", "") or "").strip())
        self.var_r2_secret_access_key = tk.StringVar(value=str(r2_snap.get("secret_access_key", "") or "").strip())
        self.var_r2_dataset_url = tk.StringVar(value="")
        self.var_kaggle_max_run_min = tk.StringVar(
            value=str(saved_cfg.get("kaggle_max_run_min", "540") or "540").strip()
        )
        self.var_kaggle_keep_resume = tk.BooleanVar(
            value=bool(saved_cfg.get("kaggle_keep_resume", False))
        )
        ps_init = str(saved_cfg.get("kaggle_pull_scope", "comfy") or "comfy").strip().lower()
        if ps_init not in ("comfy", "all_exports", "full"):
            ps_init = "comfy"
        self.var_kaggle_pull_scope = tk.StringVar(value=ps_init)
        tc_init = str(saved_cfg.get("target_compute", "local") or "local").strip().lower()
        if tc_init not in ("local", "kaggle_t4x2", "kaggle_t4x1"):
            tc_init = "local"
        self.var_target_compute = tk.StringVar(value=tc_init)
        self.var_manual_img_count = tk.StringVar(value=str(saved_cfg.get("manual_img_count", "") or "").strip())
        self.var_cloud_auto_poll = tk.BooleanVar(value=False)

        # 状态文本标签变量
        self.var_gpu_status = tk.StringVar(value="设备状态: ⏳ 正在探测 GPU...")
        self.var_trainer_status = tk.StringVar(value="正在检测 KohakuMossTrainer 引擎状态...")
        self.var_dataset_stat = tk.StringVar(value="当前共检测到 0 张图片")
        self.var_output_preview = tk.StringVar(value="")
        self.var_quick_status_summary = tk.StringVar(value="")
        self.var_math_info = tk.StringVar(value="数据曝光计算器就绪...")
        self.var_model_scan_stat = tk.StringVar(value="提示：可点击【🔍 自动扫描底模】从 ComfyUI 路径探测现有模型")
        self.var_resume_status = tk.StringVar(value="就绪：全新从头训练")
        self.var_kaggle_status = tk.StringVar(value="⏳ 正在后台自检 Kaggle CLI 与 API 凭证状态...")
        self.var_cloud_sync_summary = tk.StringVar(value="就绪：将同步 Tab 1/2 当前超参数与图集")
        self.var_cloud_job_status = tk.StringVar(value="⚪ 尚未查询云端作业状态")

        # 任务档案管理状态标签变量
        self.var_active_profile_badge = tk.StringVar(value="📌 当前任务：未绑定（草稿）")
        self.var_quick_profile_select = tk.StringVar(value="（未绑定任务档案）")
        self.var_profile_search = tk.StringVar(value="")
        self.var_profile_compute_filter = tk.StringVar(value="all")
        self.var_profile_cat_filter = tk.StringVar(value="全部类型")
        self.var_profile_family_filter = tk.StringVar(value="全部模型")
        self.var_profile_count_stat = tk.StringVar(value="共 0 份档案")
        self.var_profile_detail_title = tk.StringVar(value="📄 档案详情透视")
        self.var_profile_kproj_title = tk.StringVar(value="☁️ 关联 Kaggle 训练项目页面（推送成功自动登记）")
        self._profile_kproj_rows = {}

        # 变量联动监听（受 _suppress_var_traces 保护，避免切换档案时中途触发局部联动覆写）
        self.var_lora_name.trace_add("write", lambda *_: self._on_lora_name_changed())
        self.var_output_dir.trace_add("write", lambda *_: None if self._suppress_var_traces else self.update_output_preview())
        self.var_resume_path.trace_add("write", lambda *_: None if self._suppress_var_traces else self.refresh_resume_status())
        self.var_steps.trace_add("write", lambda *_: self._on_steps_var_changed())

        self.build_ui()
        self.root.protocol("WM_DELETE_WINDOW", self.on_closing)
        self.root.bind("<Destroy>", self._on_root_destroy, add="+")
        self._schedule_after(120, self._apply_initial_sash)

        self.check_trainer_status()
        self.update_dataset_stats()
        self.refresh_subset_tree()
        self.update_output_preview()
        self.refresh_resume_status()
        self.on_target_compute_changed(silent=True, from_cloud_tab=True)
        self.on_dynamic_controls_changed()
        self.recalculate_math()
        self.refresh_cloud_sync_summary()
        self._restore_active_profile_state()
        self._refresh_hf_token_status(hf_snap)
        self.refresh_profile_list(select_id=self.active_profile_id or None)
        self._bind_dirty_check_traces()
        self._update_active_profile_bar()
        self._ui_queue_job = self.root.after(20, self._drain_ui_queue)
        self._schedule_after(20, self._start_background_probes)
        self._schedule_after(180, lambda: self.monitor.load_history_metrics(silent=True))

    def _on_root_destroy(self, event=None):
        """顶层窗口直接被 destroy() 时（如自动化测试拆卸）自动注销全部挂起定时器。"""
        if event is None or getattr(event, "widget", None) is self.root:
            self._closing = True
            self._cancel_managed_after_jobs()

    def _schedule_after(self, delay_ms: int, fn):
        """统一登记并托管 Tk after 回调，关闭窗口时自动取消以消除销毁后报错。"""
        if self._closing:
            return None
        holder = [None]

        def _wrapped():
            jid = holder[0]
            if jid is not None:
                self._managed_after_jobs.discard(jid)
            if self._closing:
                return
            try:
                if not self.root.winfo_exists():
                    return
            except Exception:
                return
            fn()

        try:
            jid = self.root.after(delay_ms, _wrapped)
            holder[0] = jid
            self._managed_after_jobs.add(jid)
            return jid
        except Exception:
            return None

    def _schedule_scroll_refresh(self, scroll):
        """托管滚动区域异步刷新回调，避免窗口关闭或测试销毁后出现 invalid command name。"""
        if scroll is None or self._closing:
            return
        self._schedule_after(
            0,
            lambda s=scroll: s.refresh_scroll_region() if (not self._closing and s.winfo_exists()) else None,
        )

    def _cancel_managed_after_jobs(self):
        """集中取消所有受托管及周期性 Tk 定时器，防止退出或销毁测试窗口时刷 bgerror。"""
        for attr in ("_ui_queue_job", "_dirty_check_job", "_cloud_poll_job", "_cloud_cancel_watchdog"):
            job = getattr(self, attr, None)
            if job is not None:
                try:
                    self.root.after_cancel(job)
                except Exception:
                    pass
                setattr(self, attr, None)
        for jid in list(getattr(self, "_managed_after_jobs", ())):
            try:
                self.root.after_cancel(jid)
            except Exception:
                pass
        if hasattr(self, "_managed_after_jobs"):
            self._managed_after_jobs.clear()
        if hasattr(self, "monitor") and self.monitor is not None:
            try:
                self.monitor.stop_metrics_polling()
            except Exception:
                pass

    def _on_lora_name_changed(self):
        if self._suppress_var_traces:
            return
        self.update_output_preview()
        self.refresh_resume_status()
        self.refresh_cloud_sync_summary()

    def _on_steps_var_changed(self):
        if self._suppress_var_traces:
            return
        self.on_dynamic_controls_changed()
        self.recalculate_math()
        self.refresh_cloud_sync_summary()

    def _enqueue_ui(self, fn):
        """将后台线程产生的界面更新任务安全投递至主线程队列，彻底避免 Python 3.13+ 跨线程 after 报错。"""
        if not self._closing:
            self._ui_queue.put(fn)

    def _drain_ui_queue(self):
        """在主线程周期性清空并执行来自后台工作线程的界面回调。"""
        if self._closing:
            return
        try:
            for _ in range(200):
                try:
                    fn = self._ui_queue.get_nowait()
                except queue.Empty:
                    break
                try:
                    fn()
                except Exception:
                    pass
        finally:
            if not self._closing:
                try:
                    self._ui_queue_job = self.root.after(25, self._drain_ui_queue)
                except Exception:
                    pass

    def _start_background_probes(self):
        """后台异步执行毫秒级 GPU 探测、Kaggle CLI 自检、跨机环境匹配、底模扫描与非阻塞更新检索。"""
        def _gpu_worker():
            gpu_info, vram_gb = probe_gpu_quick()
            gpus = detect_local_gpus()

            def _apply_gpu():
                self.detected_vram_gb = vram_gb
                self._detected_gpus_cache = gpus
                self.var_gpu_status.set(f"设备状态: {gpu_info}")
                if hasattr(self, "cb_gpu_device"):
                    gpu_opts = ["auto"] + [
                        f"{g['index']}: {g['name']} ({g['total_gb']}GB)" for g in gpus
                    ]
                    nv_idxs = [str(g["index"]) for g in gpus if g.get("kind") == "nvidia" and "index" in g]
                    if len(nv_idxs) >= 2:
                        gpu_opts.insert(1, f"0,1: 双卡并行 (GPU 0+1)")
                        if len(nv_idxs) > 2:
                            all_ids = ",".join(nv_idxs)
                            gpu_opts.insert(2, f"{all_ids}: 全多卡并行 ({len(nv_idxs)} 张)")
                    self.cb_gpu_device["values"] = gpu_opts
                if not getattr(self, "_has_saved_resolution", False) and float(vram_gb or 8.0) <= 10.0:
                    self.var_resolution.set("896")
                self.on_dynamic_controls_changed()
                self.recalculate_math()

            self._enqueue_ui(_apply_gpu)

        def _env_worker():
            adapter = self.active_adapter
            res = select_best_train_python(
                saved_train_py=self.var_train_python.get().strip(),
                saved_comfy_dir=self.var_comfy_dir.get().strip(),
                trainer_dir=adapter.get_trainer_dir(PROJECT_ROOT),
                include_drive_scan=not bool(self.var_train_python.get().strip()),
                engine_id=adapter.engine_id,
            )
            mode = res.get("mode", "cloud_only")
            sel = res.get("selected") or {}

            def _apply_env():
                if sel.get("usable_for_train") and sel.get("path"):
                    if not self.var_train_python.get().strip():
                        self.var_train_python.set(sel["path"])
                    self.var_train_env_stat.set(sel.get("label") or f"✅ 已锁定训练环境: {sel['path']}")
                elif mode == "cloud_only":
                    self.var_train_env_stat.set(
                        "☁️ 纯云端轻量模式：未检测到本地炼丹显卡（免装 3GB PyTorch，可直接使用 Kaggle / HF 云端炼丹）"
                    )
                else:
                    self.var_train_env_stat.set(
                        f"⚠️ 尚未安装 {adapter.display_name} 专属独立环境，请点击【⚡ 一键安装独立环境】自动部署。"
                    )
                if hasattr(self, "refresh_onboarding_checklist"):
                    self.refresh_onboarding_checklist()

            self._enqueue_ui(_apply_env)

        threading.Thread(target=_gpu_worker, daemon=True).start()
        threading.Thread(target=_env_worker, daemon=True).start()
        self.refresh_kaggle_env_status()
        self.auto_scan_models(silent=True)
        self._schedule_after(2800, lambda: self.check_for_updates(silent=True))

    # ==================== 主界面与 6-Tab 架构搭建 ====================
    def _sync_palette_attrs(self):
        """从全局动态调色板同步主窗口颜色属性（支持暗色/白色实时换肤）。"""
        c = PALETTE
        self.bg_dark = c["bg_dark"]
        self.card_bg = c["card_bg"]
        self.input_bg = c["input_bg"]
        self.accent_blue = c["accent_blue"]
        self.accent_green = c["accent_green"]
        self.accent_red = c["accent_red"]
        self.accent_yellow = c["accent_yellow"]
        self.accent_purple = c["accent_purple"]
        self.accent_peach = c["accent_peach"]
        self.text_main = c["text_main"]
        self.text_sub = c["text_sub"]
        self.on_accent = c["on_accent"]
        self.font_family = c["font_family"]

    def toggle_ui_theme(self):
        """在暗色主题与护眼浅色主题之间一键瞬时切换并持久化保存。"""
        target = "light" if self.ui_theme == "dark" else "dark"
        return self.switch_ui_theme(target)

    def switch_ui_theme(self, target_mode: str) -> str:
        """原地无损切换全局 UI 配色（零销毁重建、零闪白、保留全部控件与滚动/曲线/日志状态）。"""
        norm = normalize_theme_mode(target_mode)
        old_mode = self.ui_theme
        if norm == old_mode and hasattr(self, "header_frame"):
            return self.ui_theme

        self.ui_theme = norm
        if hasattr(self, "var_ui_theme"):
            self.var_ui_theme.set(norm)
        apply_theme(self.root, norm)
        self._sync_palette_attrs()
        cmap = build_color_remap(old_mode, norm)
        retheme_widget_tree(self.root, old_mode, norm)

        if hasattr(self, "_preset_base_styles") and isinstance(self._preset_base_styles, dict):
            self._preset_base_styles = {
                pid: (
                    cmap.get(str(b_bg or "").lower(), b_bg),
                    cmap.get(str(b_fg or "").lower(), b_fg),
                    cmap.get(str(a_bg or "").lower(), a_bg),
                )
                for pid, (b_bg, b_fg, a_bg) in self._preset_base_styles.items()
            }
        if getattr(self, "_active_preset_id", None) and self._active_preset_id in getattr(self, "preset_buttons", {}):
            self.highlight_active_preset(self._active_preset_id)

        if hasattr(self, "monitor") and self.monitor is not None:
            self.monitor.apply_theme_colors()
        if hasattr(self, "refresh_onboarding_checklist"):
            self.refresh_onboarding_checklist()
        apply_windows_titlebar_theme(self.root, norm)
        self.save_local_config()
        return self.ui_theme

    def build_ui(self):
        # 1. 顶部全局状态栏
        header_frame = tk.Frame(self.root, bg=self.card_bg, height=52)
        self.header_frame = header_frame
        header_frame.pack(fill=tk.X, padx=10, pady=(10, 6))

        tk.Label(
            header_frame,
            text=f"{APP_NAME}  v{APP_VERSION}",
            bg=self.card_bg,
            fg=self.accent_blue,
            font=(self.font_family, 13, "bold"),
        ).pack(side=tk.LEFT, padx=(14, 10), pady=10)

        self.btn_header_route_badge = FlatButton(
            header_frame,
            textvariable=self.var_header_active_route,
            bg=self.input_bg,
            fg=self.accent_purple,
            font=(self.font_family, 9, "bold"),
            padx=10,
            pady=4,
            command=lambda: self.select_tab("help"),
        )
        self.btn_header_route_badge.pack(side=tk.LEFT, padx=(0, 8), pady=10)
        HoverTooltip(
            self.btn_header_route_badge,
            "当前训练生态与模型方案，点击即可跳回 Tab 1【🏠 总工作台】切换模型方案、引擎或运行分引擎自检。",
        )

        self.btn_check_update = FlatButton(
            header_frame,
            text="🔄 检查更新",
            bg=self.input_bg,
            fg=self.text_sub,
            font=(self.font_family, 8, "bold"),
            padx=9,
            pady=4,
            command=lambda: self.check_for_updates(silent=False),
        )
        self.btn_check_update.pack(side=tk.RIGHT, padx=(0, 12), pady=10)
        HoverTooltip(self.btn_check_update, "一键检索主程序与底层训练引擎最新版本，并由您确认后安全热更新（保留所有配置与模型）。")

        self.theme_selector = SegmentedSelector(
            header_frame,
            variable=self.var_ui_theme,
            options=[
                ("dark", "🌙 暗色", self.accent_blue),
                ("light", "☀️ 浅色", self.accent_blue),
            ],
            command=lambda: self.switch_ui_theme(self.var_ui_theme.get()),
            padx=8,
        )
        self.theme_selector.pack(side=tk.RIGHT, padx=(0, 8), pady=10)
        self.btn_theme_toggle = self.theme_selector
        HoverTooltip(self.theme_selector, "一键瞬时切换暗色主题与护眼浅色主题（零闪屏、保留全部状态，并自动记住偏好）。")

        tk.Label(
            header_frame,
            textvariable=self.var_gpu_status,
            bg=self.card_bg,
            fg=self.accent_green,
            font=(self.font_family, 9, "bold"),
        ).pack(side=tk.RIGHT, padx=12, pady=10)

        # 2. 左右可拖拽分隔主面板
        self.main_paned = tk.PanedWindow(self.root, orient=tk.HORIZONTAL, bg=self.bg_dark, sashwidth=6, sashrelief=tk.RAISED)
        self.main_paned.pack(fill=tk.BOTH, expand=True, padx=10, pady=(0, 10))

        left_container = tk.Frame(self.main_paned, bg=self.bg_dark)
        self.main_paned.add(left_container, minsize=610, stretch="always")

        right_container = tk.Frame(self.main_paned, bg=self.card_bg)
        self.main_paned.add(right_container, minsize=480, stretch="always")

        # 3. 顶部紧凑任务档案快捷切换条（全 Tab 常驻）
        profile_bar = tk.Frame(
            left_container,
            bg=self.card_bg,
            highlightbackground=PALETTE["border"],
            highlightthickness=1,
            padx=8,
            pady=4,
        )
        profile_bar.pack(fill=tk.X, pady=(0, 4))

        lbl_prof_badge = tk.Label(
            profile_bar,
            textvariable=self.var_active_profile_badge,
            bg=self.card_bg,
            fg=self.accent_purple,
            font=(self.font_family, 8, "bold"),
            anchor="w",
        )
        lbl_prof_badge.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 6))
        HoverTooltip(
            lbl_prof_badge,
            "显示当前绑定的任务档案；若出现 *未保存，可点右侧【💾 保存】写入当前档案，或点【➕ 另存】新建一份独立 LoRA 任务配置。",
        )

        for text, bg, fg, cmd in (
            ("🗂️ 管理", PALETTE["input_bg"], self.accent_purple, lambda: self.select_tab("profiles")),
            ("➕ 另存", PALETTE["input_bg"], self.accent_green, lambda: self.open_create_profile_dialog("current")),
            ("💾 保存", self.accent_blue, self.on_accent, self.save_active_profile),
        ):
            FlatButton(
                profile_bar,
                text=text,
                bg=bg,
                fg=fg,
                font=(self.font_family, 8, "bold"),
                padx=7,
                pady=2,
                command=cmd,
            ).pack(side=tk.RIGHT, padx=(4, 0))

        self.cb_quick_profile = ttk.Combobox(
            profile_bar,
            textvariable=self.var_quick_profile_select,
            values=["（未绑定任务档案）"],
            state="readonly",
            width=28,
        )
        self.cb_quick_profile.pack(side=tk.RIGHT, padx=(0, 4))
        self.cb_quick_profile.bind("<<ComboboxSelected>>", self._on_quick_profile_selected)
        HoverTooltip(self.cb_quick_profile, "快速切换已保存的任务档案（切换前自动检查未保存修改）。")

        # 4. 左侧 6 大功能选项卡 (ttk.Notebook)
        self.notebook = ttk.Notebook(left_container, style="Dark.TNotebook")
        self.notebook.pack(fill=tk.BOTH, expand=True)

        tab_specs = [
            ("help", " 🏠 总工作台 ", build_help_tab),
            ("train", " 🚀 训练与超参 ", build_train_tab),
            ("dataset", " 📂 数据与续炼 ", build_dataset_tab),
            ("models", " 📦 底模与框架 ", build_models_tab),
            ("cloud", " ☁️ 云端遥控 ", build_cloud_tab),
            ("profiles", " 🗂️ 任务档案 ", build_profiles_tab),
        ]
        self.tab_frames = []
        self.tab_scrolls = []
        self.tab_index_map = {}
        self.tab_scroll_map = {}
        for idx, (key, title, builder) in enumerate(tab_specs):
            frame = ttk.Frame(self.notebook, style="TabContent.TFrame")
            self.notebook.add(frame, text=title)
            scroll = builder(frame, self)
            self.tab_frames.append(frame)
            self.tab_scrolls.append(scroll)
            self.tab_index_map[key] = idx
            self.tab_scroll_map[key] = scroll

        self.notebook.bind("<<NotebookTabChanged>>", self._on_tab_changed)
        for tab_idx in range(len(self.tab_frames)):
            self.root.bind(f"<Control-Key-{tab_idx + 1}>", lambda _e, i=tab_idx: self.select_tab(i))

        # 5. 右侧常驻监控看板 (并保留向后兼容引用属性)
        self.monitor = MonitorPanel(right_container, self.root, self)
        self.right_paned = self.monitor.right_paned
        self.loss_canvas = self.monitor.loss_canvas
        self.progress_canvas = self.monitor.progress_canvas
        self.console = self.monitor.console
        self.loss_history = self.monitor.loss_history
        self.btn_start = self.monitor.btn_start
        self.btn_pause = self.monitor.btn_pause
        self.btn_stop = self.monitor.btn_stop
        self.refresh_engine_driven_ui(rebuild_widgets=False)

    def _apply_initial_sash(self):
        """窗口首次布局稳定后设置左右 52%/48% 黄金比例。"""
        try:
            self.root.update_idletasks()
            total_w = self.main_paned.winfo_width()
            if total_w > 400:
                left_w = max(630, min(total_w - 490, int(total_w * 0.52)))
                self.main_paned.sash_place(0, left_w, 0)
            self.monitor.apply_initial_sash()
        except Exception:
            pass

    def _on_tab_changed(self, _event=None):
        """切换选项卡时解绑旧滚轮并刷新新卡片滚动区，避免空白边距或滚轮漂移。"""
        try:
            self.root.unbind_all("<MouseWheel>")
        except Exception:
            pass
        try:
            idx = self.notebook.index(self.notebook.select())
            if idx == self.tab_index_map.get("help", 0):
                self.refresh_onboarding_checklist()
            elif idx == self.tab_index_map.get("cloud", 4):
                self.refresh_cloud_sync_summary()
            elif idx == self.tab_index_map.get("profiles", 5):
                self.refresh_profile_list()
            if 0 <= idx < len(self.tab_scrolls):
                scroll = self.tab_scrolls[idx]
                self.root.after_idle(
                    lambda s=scroll: s.refresh_scroll_region() if (not self._closing and s.winfo_exists()) else None
                )
        except Exception:
            pass

    def select_tab(self, index_or_key):
        """切换至指定索引或具名键的功能选项卡（例如 0~5 或 'profiles'）。"""
        if isinstance(index_or_key, str):
            index = self.tab_index_map.get(index_or_key, -1)
        else:
            index = int(index_or_key)
        if 0 <= index < len(self.tab_frames):
            self.notebook.select(self.tab_frames[index])

    # ==================== 配置收集、持久化与关闭保护 ====================
    def _get_active_adapter(self):
        adapter = getattr(self, "active_adapter", None)
        if adapter is not None:
            return adapter
        return get_adapter(DEFAULT_MODEL_FAMILY, DEFAULT_ENGINE_ID)

    def get_model_slot_var(self, config_key: str, create: bool = True):
        """按槽位配置键返回对应 StringVar（兼容经典三槽位与动态新增槽位）。"""
        legacy_map = {
            "transformer_path": self.var_transformer_path,
            "text_encoder_path": self.var_text_encoder_path,
            "vae_path": self.var_vae_path,
        }
        if config_key in legacy_map:
            return legacy_map[config_key]
        if config_key in self.extra_model_slot_vars:
            return self.extra_model_slot_vars[config_key]
        if not create:
            return None
        var = tk.StringVar(value="")
        self.extra_model_slot_vars[config_key] = var
        return var

    def sync_engine_selector_widgets(self):
        """同步顶栏模型/引擎下拉框显示与可选值至当前激活适配器。"""
        adapter = self.active_adapter
        if hasattr(self, "var_model_family"):
            self.var_model_family.set(adapter.model_family)
        if hasattr(self, "var_engine_id"):
            self.var_engine_id.set(adapter.engine_id)
        if hasattr(self, "cb_model_family"):
            self.cb_model_family.configure(values=self.engine_ctrl.get_family_display_options())
            self.var_header_family_sel.set(self.engine_ctrl.format_family_value(adapter.model_family))
        if hasattr(self, "cb_engine_id"):
            self.cb_engine_id.configure(values=self.engine_ctrl.get_engine_display_options(adapter.model_family))
            self.var_header_engine_sel.set(self.engine_ctrl.format_engine_value(adapter.model_family, adapter.engine_id))

    def on_engine_selection_changed(self, _event=None, keep_family: bool = False):
        """响应顶栏模型家族或训练引擎下拉框切换事件（支持双向生态防呆联动）。"""
        fam = self.engine_ctrl.extract_code(self.var_header_family_sel.get(), DEFAULT_MODEL_FAMILY)
        eng = self.engine_ctrl.extract_code(self.var_header_engine_sel.get(), "") if keep_family else None
        self.engine_ctrl.switch_engine(
            fam,
            eng,
            silent=False,
            changed_by=("engine" if keep_family else "family"),
        )

    def refresh_engine_driven_ui(self, rebuild_widgets: bool = True):
        """根据当前 active_adapter 刷新预设网格、底模槽位、引擎卡片及能力门控。"""
        adapter = self.active_adapter
        self.sync_engine_selector_widgets()
        if hasattr(self, "var_engine_card_title"):
            self.var_engine_card_title.set(f"🧩 底层训练核心引擎 ({adapter.display_name})")

        if rebuild_widgets:
            if hasattr(self, "preset_buttons_container"):
                rebuild_preset_buttons(self)
            if hasattr(self, "model_slots_container"):
                rebuild_model_slots_ui(self)

        btn_wb = getattr(self, "btn_open_native_workbench", None)
        if btn_wb is not None:
            try:
                if adapter.capabilities.supports_repair_studio:
                    btn_wb.pack(side=tk.RIGHT, padx=(4, 0))
                else:
                    btn_wb.pack_forget()
            except Exception:
                pass

        if hasattr(self, "var_trainer_status"):
            self.check_trainer_status()
        if hasattr(self, "hp_grid"):
            self.on_dynamic_controls_changed()
            self.recalculate_math()
            self.update_quick_status_summary()
        self.refresh_onboarding_checklist()

    def refresh_onboarding_checklist(self):
        """同步更新顶栏生态胶囊、Tab 1 总工作台 4 步就绪状态灯与快速预设列表。"""
        adapter = self._get_active_adapter()
        fam = adapter.model_family
        eng = adapter.engine_id

        if hasattr(self, "var_header_active_route"):
            self.var_header_active_route.set(f"🎯 {adapter.display_name} [{eng}] · 切换")

        for (b_fam, b_eng), btn in getattr(self, "guide_ecosystem_buttons", {}).items():
            try:
                is_cur = (b_fam, b_eng) == (fam, eng)
                btn.configure(
                    bg=(self.accent_blue if is_cur else self.input_bg),
                    fg=(self.on_accent if is_cur else self.text_main),
                )
                if hasattr(btn, "_base_bg"):
                    btn._base_bg = self.accent_blue if is_cur else self.input_bg
            except Exception:
                pass

        if hasattr(self, "var_guide_route_summary"):
            prof_name = (getattr(self, "_active_profile_record", None) or {}).get("name") or getattr(self, "active_profile_id", "") or "未绑定草稿"
            eco_note = "Kohaku 仅支持 MOSS-Image (5B)" if eng == "kohaku" else "Fizgig 全生态支持（Anima / Krea 2）"
            self.var_guide_route_summary.set(
                f"当前激活：{adapter.display_name} | {eco_note} | 绑定任务：{prof_name}"
            )

        # 1. 图集状态
        if hasattr(self, "var_guide_step_dataset"):
            if bool(self.var_multi_subset.get()):
                en_subs = [s for s in self.subsets if s.get("enabled", True)]
                tot = sum(count_images_in_dir(s.get("path", "")) for s in en_subs)
                if tot > 0:
                    self.var_guide_step_dataset.set(f"① 训练图集：✅ 已就绪 [多子集] {len(en_subs)} 组 / 共 {tot} 张图片")
                else:
                    self.var_guide_step_dataset.set("① 训练图集：⚠️ 多子集模式下有效图片为 0 张，请到 Tab 3 检查子集目录")
            else:
                ddir = self.var_data_dir.get().strip() or str((PROJECT_ROOT / "dataset").resolve())
                cnt = count_images_in_dir(ddir)
                if cnt > 0:
                    self.var_guide_step_dataset.set(f"① 训练图集：✅ 已就绪 {cnt} 张图片 ({ddir})")
                else:
                    self.var_guide_step_dataset.set(f"① 训练图集：⚠️ 目录暂无图片 ({ddir})，点下方【📂 打开图集目录放图】")

        # 2. 底模与引擎环境状态
        if hasattr(self, "var_guide_step_models"):
            slots = [s for s in adapter.get_model_slots() if s.required]
            ready_cnt = 0
            miss_keys = []
            for s in slots:
                vp = self.get_model_slot_var(s.config_key, create=True).get().strip()
                if vp and Path(vp).is_file():
                    ready_cnt += 1
                else:
                    miss_keys.append(s.slot_key)
            tot_cnt = len(slots)
            if tot_cnt > 0 and ready_cnt == tot_cnt:
                self.var_guide_step_models.set(f"② 底层大模型：✅ 全 {tot_cnt} 项必选底模均已锁定就绪")
            else:
                self.var_guide_step_models.set(
                    f"② 底层大模型：⚠️ 就绪 {ready_cnt}/{tot_cnt}（缺 {', '.join(miss_keys)}），可放进 models/、自动扫描或点拉取"
                )

        if hasattr(self, "var_guide_step_engine"):
            eng_ok = adapter.is_installed(PROJECT_ROOT)
            ver_txt = f" v{get_local_fizgig_version(adapter.get_trainer_dir(PROJECT_ROOT))}" if eng == "fizgig" and eng_ok else ""
            py_exe = self.var_train_python.get().strip() or resolve_train_python(
                "",
                self.var_comfy_dir.get().strip(),
                engine_id=eng,
                engine_runtimes=getattr(self, "_engine_runtimes", None),
            )
            py_ok = bool(py_exe and Path(py_exe).is_file())
            eng_lbl = f"✅ {eng}{ver_txt} 源码就绪" if eng_ok else f"❌ 缺少 {eng} 引擎源码"
            py_lbl = f"✅ 环境 {Path(py_exe).parent.parent.name if py_exe else ''}/{Path(py_exe).name}" if py_ok else "⚠️ 未配置独立 Python"
            self.var_guide_step_engine.set(f"   引擎与环境：{eng_lbl}  |  {py_lbl}")

        # 3. 快速预设列表同步
        if hasattr(self, "cb_guide_quick_preset"):
            presets = adapter.get_presets()
            labels = []
            id_map = {}
            for p in presets:
                lbl = f"{p.get('label', p['id'])} [{p['id']}]"
                labels.append(lbl)
                id_map[lbl] = p["id"]
            self._guide_preset_id_map = id_map
            self.cb_guide_quick_preset.configure(values=labels)
            cur_pid = getattr(self, "_active_preset_id", None)
            chosen_lbl = next((l for l, pid in id_map.items() if pid == cur_pid), (labels[0] if labels else ""))
            if hasattr(self, "var_guide_quick_preset") and (self.var_guide_quick_preset.get() not in id_map or cur_pid):
                self.var_guide_quick_preset.set(chosen_lbl)

        # 4. 启动汇总
        if hasattr(self, "var_guide_step_launch"):
            tc_map = {"local": "💻 本机炼丹", "kaggle_t4x2": "☁️ Kaggle 双卡 T4", "kaggle_t4x1": "⚡ Kaggle 单卡 T4"}
            tc_txt = tc_map.get((self.var_target_compute.get() or "local").strip().lower(), "💻 本机")
            lora_n = self.var_lora_name.get().strip() or "my_lora"
            self.var_guide_step_launch.set(
                f"④ 启动就绪：{tc_txt}  |  产出名: {lora_n}  |  Algo: {self.var_algo.get()} Rank {self.var_rank.get()} LR {self.var_lr.get()}"
            )

    def apply_guide_quick_preset(self):
        """应用 Tab 1 总工作台快速预设下拉框所选模板，并刷新向导状态灯。"""
        lbl = self.var_guide_quick_preset.get().strip() if hasattr(self, "var_guide_quick_preset") else ""
        pid = getattr(self, "_guide_preset_id_map", {}).get(lbl)
        if not pid:
            presets = self._get_active_adapter().get_presets()
            pid = presets[0]["id"] if presets else ""
        if pid:
            self.apply_preset(pid)
            self.refresh_onboarding_checklist()

    @staticmethod
    def _extract_gpu_device_id(raw_gpu_sel: str) -> str:
        """提取显卡下拉框物理序号前缀（兼容单卡 '0: ...' 与多卡 '0,1: ...'）。"""
        s = str(raw_gpu_sel or "auto").strip()
        if ":" in s:
            s = s.split(":", 1)[0].strip()
        return s or "auto"

    def _collect_raw_params(self) -> dict:
        """收集全量图形界面变量（二维模型/引擎、单/多子集、基础超参、高阶参数、底模与续炼路径）。"""
        adapter = getattr(self, "active_adapter", None)
        fam = adapter.model_family if adapter is not None else self.var_model_family.get().strip()
        eng = adapter.engine_id if adapter is not None else self.var_engine_id.get().strip()
        speed_var = self.get_model_slot_var("speed_lora_path", create=False)
        gpu_raw = self.var_gpu_device.get().strip() or "auto"
        gpu_clean = self._extract_gpu_device_id(gpu_raw)
        tc_val = self.var_target_compute.get().strip().lower() or "local"
        if "," in gpu_clean:
            active_gpus = max(1, len([x for x in gpu_clean.split(",") if x.strip()]))
        elif getattr(self, "_active_gpus_override", 1) > 1:
            active_gpus = int(self._active_gpus_override)
        elif tc_val == "kaggle_t4x2":
            active_gpus = 2
        else:
            active_gpus = 1
        return {
            "model_family": fam or DEFAULT_MODEL_FAMILY,
            "engine": eng or DEFAULT_ENGINE_ID,
            "data_dir": self.var_data_dir.get().strip(),
            "multi_subset": bool(self.var_multi_subset.get()),
            "subsets": self.subsets,
            "comfy_models_dir": self.var_comfy_dir.get().strip(),
            "output_dir": self.var_output_dir.get().strip(),
            "lora_name": self.var_lora_name.get().strip() or "my_moss_lora",
            "trigger_word": self.var_trigger.get().strip(),
            "transformer_path": self.var_transformer_path.get().strip(),
            "text_encoder_path": self.var_text_encoder_path.get().strip(),
            "vae_path": self.var_vae_path.get().strip(),
            "speed_lora_path": speed_var.get().strip() if speed_var is not None else "",
            "active_gpus": active_gpus,
            "copy_to_comfy_loras": bool(self.var_copy_comfy.get()),
            "precision": self.var_precision.get(),
            "base_precision": self.var_base_precision.get(),
            "vram_preset": self.var_vram_preset.get(),
            "resolution": self.var_resolution.get(),
            "text_device": self.var_text_device.get(),
            "vae_device": self.var_vae_device.get(),
            "algo": self.var_algo.get(),
            "dora": bool(self.var_dora.get()),
            "target_preset": self.var_target_preset.get(),
            "loraplus_ratio": self.var_loraplus_ratio.get().strip(),
            "rank": self.var_rank.get().strip(),
            "alpha": self.var_alpha.get().strip(),
            "lr": self.var_lr.get().strip(),
            "repeats": self.var_repeats.get().strip(),
            "epochs": self.var_epochs.get().strip(),
            "steps": self.var_steps.get().strip(),
            "save_every": self.var_save_every.get().strip(),
            "grad_acc": self.var_grad_acc.get().strip(),
            "timestep_mu": self.var_timestep_mu.get().strip(),
            "tune": self.var_tune.get(),
            "lokr_factor": self.var_lokr_factor.get().strip(),
            "lokr_full_matrix": bool(self.var_lokr_full_matrix.get()),
            "lokr_decompose_both": bool(self.var_lokr_decompose_both.get()),
            "train_norms": bool(self.var_train_norms.get()),
            "rank_dropout": self.var_rank_dropout.get().strip(),
            "module_dropout": self.var_module_dropout.get().strip(),
            "input_dropout": self.var_input_dropout.get().strip(),
            "optimizer": self.var_optimizer.get(),
            "lr_scheduler": self.var_lr_scheduler.get(),
            "warmup_steps": self.var_warmup_steps.get().strip(),
            "weight_decay": self.var_weight_decay.get().strip(),
            "wd_rules": self.var_wd_rules.get(),
            "ema": self.var_ema.get().strip(),
            "timestep": self.var_timestep.get(),
            "timestep_mu_end": self.var_timestep_mu_end.get().strip(),
            "timestep_slide_window": self.var_timestep_slide_window.get().strip(),
            "text_drop": self.var_text_drop.get().strip(),
            "flip": bool(self.var_flip.get()),
            "seed": self.var_seed.get().strip(),
            "save_format": self.var_save_format.get(),
            "caption_template": self.var_caption_template.get(),
            "caption_p_nl": self.var_caption_p_nl.get().strip(),
            "caption_variants": self.var_caption_variants.get().strip(),
            "int8_compute": bool(self.var_int8_compute.get()),
            "compile_mode": self.var_compile_mode.get(),
            "step_release": self.var_step_release.get().strip(),
            "sample_every": self.var_sample_every.get().strip(),
            "sample_prompt": self.var_sample_prompt.get().strip(),
            "teacher_mode": self.var_teacher_mode.get(),
            "distill_weight": self.var_distill_weight.get().strip(),
            "resample": self.var_resample.get().strip() if hasattr(self, "var_resample") else "lanczos",
            "background": self.var_background.get().strip() if hasattr(self, "var_background") else "white",
            "tlora_min_rank": self.var_tlora_min_rank.get().strip() if hasattr(self, "var_tlora_min_rank") else "1",
            "tlora_alpha": self.var_tlora_alpha.get().strip() if hasattr(self, "var_tlora_alpha") else "1.0",
            "train_mode": self.var_train_mode.get(),
            "resume_path": self.var_resume_path.get().strip(),
            "kaggle_username": self.var_kaggle_username.get().strip(),
            "kaggle_dataset_slug": self.var_kaggle_dataset_slug.get().strip(),
            "kaggle_kernel_slug": self.var_kaggle_kernel_slug.get().strip(),
            "kaggle_accelerator": self.var_kaggle_accelerator.get().strip(),
            "kaggle_variant": self.var_kaggle_variant.get().strip(),
            "kaggle_base_quant": self.var_kaggle_base_quant.get().strip(),
            "kaggle_dataset_source": self.var_kaggle_dataset_source.get().strip().lower() or "local",
            "external_dataset_url": self.var_external_dataset_url.get().strip(),
            "hf_dataset_repo": self.var_hf_dataset_repo.get().strip(),
            "hf_dataset_subdir": self.var_hf_dataset_subdir.get().strip(),
            "hf_upload_local": bool(self.var_hf_upload_local.get()),
            "r2_account_id": self.var_r2_account_id.get().strip(),
            "r2_bucket": self.var_r2_bucket.get().strip(),
            "r2_prefix": self.var_r2_prefix.get().strip(),
            "r2_access_key_id": self.var_r2_access_key_id.get().strip(),
            "kaggle_max_run_min": self.var_kaggle_max_run_min.get().strip() or "540",
            "kaggle_keep_resume": bool(self.var_kaggle_keep_resume.get()),
            "kaggle_pull_scope": (self.var_kaggle_pull_scope.get().strip().lower() or "comfy"),
            "target_compute": self.var_target_compute.get().strip().lower() or "local",
            "manual_img_count": self.var_manual_img_count.get().strip(),
            "train_python": self.var_train_python.get().strip(),
            "gpu_device": self.var_gpu_device.get().strip() or "auto",
            "skipped_update_version": getattr(self, "_skipped_update_version", ""),
        }

    def save_local_config(self):
        self.engine_ctrl.snapshot_active_engine_slots()
        payload = self._collect_raw_params()
        payload["active_profile_id"] = getattr(self, "active_profile_id", "")
        payload["active_model_family"] = self.active_adapter.model_family
        payload["active_engine"] = self.active_adapter.engine_id
        payload["engine_runtimes"] = getattr(self, "_engine_runtimes", {})
        payload["engine_models"] = getattr(self, "_engine_models", {})
        payload["ui_theme"] = getattr(self, "ui_theme", "dark")
        save_local_config(self.config_file, payload)

    def on_closing(self):
        """关闭主窗口前保存本机配置，并在训练未停机时弹窗防误触确认强杀。"""
        self.save_local_config()
        if getattr(self, "_cloud_cancel_watchdog", None) is not None:
            try:
                self.root.after_cancel(self._cloud_cancel_watchdog)
            except Exception:
                pass
            self._cloud_cancel_watchdog = None
        if getattr(self, "_cloud_cancel_event", None) is not None:
            try:
                self._cloud_cancel_event.set()
            except Exception:
                pass
        with getattr(self, "_cloud_proc_lock", threading.Lock()):
            cprocs = []
            active_cproc = getattr(self, "_cloud_active_proc", None)
            if active_cproc is not None:
                cprocs.append(active_cproc)
            for cp in getattr(self, "_cloud_active_procs", ()):
                if cp is not None and cp not in cprocs:
                    cprocs.append(cp)
            self._cloud_active_proc = None
            if hasattr(self, "_cloud_active_procs"):
                self._cloud_active_procs.clear()
        for cp in cprocs:
            try:
                force_kill_process_tree(cp.pid)
                cp.kill()
            except Exception:
                pass
        if self._cloud_poll_job is not None:
            try:
                self.root.after_cancel(self._cloud_poll_job)
            except Exception:
                pass
            self._cloud_poll_job = None
        if getattr(self, "_dirty_check_job", None) is not None:
            try:
                self.root.after_cancel(self._dirty_check_job)
            except Exception:
                pass
            self._dirty_check_job = None
        if self.is_training and self.process is not None and self.process.poll() is None:
            confirm = messagebox.askyesno(
                "训练任务正在后台运行",
                "检测到当前 LoRA 训练尚未完成！\n"
                "如果直接关闭窗口，将强制结束训练且可能导致当前未存盘的进度丢失。\n\n"
                "是否确认强制终止训练并退出？（建议先点击【保存当前进度并暂停】）",
            )
            if not confirm:
                return
            self._user_stopped = True
            self._closing = True
            self._cancel_managed_after_jobs()
            force_kill_process_tree(self.process.pid)
        else:
            self._closing = True
            self._cancel_managed_after_jobs()
        self.root.destroy()

    # ==================== 动态交互、折叠抽屉与预设应用 ====================
    def on_dynamic_controls_changed(self):
        """根据激活引擎能力矩阵与 Algo=LoKr、DoRA 开启、Timestep=slide 及显存档位动态显示或锁定对应控件。"""
        try:
            adapter = self._get_active_adapter()
            caps = adapter.capabilities
            prev_sup = getattr(self, "_suppress_var_traces", False)
            self._suppress_var_traces = True
            try:
                if adapter.engine_id == "fizgig":
                    prec_vals = ["bf16", "int8", "nf4", "auto"]
                    if hasattr(self, "cb_precision"):
                        self.cb_precision.configure(values=prec_vals)
                    cur_p = (self.var_precision.get() or "bf16").strip().lower()
                    if cur_p not in prec_vals:
                        self.var_precision.set("int8" if adapter.model_family == "krea2" else "bf16")

                    algo_vals = ["lora", "lokr"]
                    if hasattr(self, "cb_algo"):
                        self.cb_algo.configure(values=algo_vals)
                    if (self.var_algo.get() or "lora").strip().lower() not in algo_vals:
                        self.var_algo.set("lora")

                    opt_vals = ["adamw", "adamw8bit", "automagic3"]
                    if hasattr(self, "cb_optimizer"):
                        self.cb_optimizer.configure(values=opt_vals)
                    cur_opt = (self.var_optimizer.get() or "adamw").strip().lower()
                    if cur_opt == "adamw8bit_kernel":
                        self.var_optimizer.set("adamw8bit")
                    elif cur_opt not in opt_vals:
                        self.var_optimizer.set("adamw")

                    if hasattr(self, "lbl_save_every"):
                        self.lbl_save_every.configure(text="每 N 轮存盘 (Epoch):")
                else:
                    if hasattr(self, "cb_precision"):
                        self.cb_precision.configure(values=["bf16", "fp16"])
                    if (self.var_precision.get() or "bf16").strip().lower() not in ("bf16", "fp16"):
                        self.var_precision.set("bf16")

                    if hasattr(self, "cb_algo"):
                        self.cb_algo.configure(values=["lora", "loha", "lokr", "oft", "tlora"])

                    k_opts = ["adamw", "adamw16", "adamw8bit_kernel", "muon"]
                    if hasattr(self, "cb_optimizer"):
                        self.cb_optimizer.configure(values=k_opts)
                    cur_opt = (self.var_optimizer.get() or "adamw").strip().lower()
                    if cur_opt == "adamw8bit":
                        self.var_optimizer.set("adamw8bit_kernel")
                    elif cur_opt not in k_opts:
                        self.var_optimizer.set("adamw")

                    if hasattr(self, "lbl_save_every"):
                        self.lbl_save_every.configure(text="每 N 步存盘:")
            finally:
                self._suppress_var_traces = prev_sup

            algo = (self.var_algo.get() or "lora").strip().lower()
            if not caps.supports_dora:
                if bool(self.var_dora.get()):
                    self.var_dora.set(False)
                if hasattr(self, "tgl_dora"):
                    self.tgl_dora.set_disabled(True, "DoRA：当前引擎不支持")
            elif algo in ("oft", "tlora"):
                if bool(self.var_dora.get()):
                    self.var_dora.set(False)
                if hasattr(self, "tgl_dora"):
                    self.tgl_dora.set_disabled(True, "DoRA：OFT/T-LoRA不支持")
            elif hasattr(self, "tgl_dora"):
                self.tgl_dora.set_disabled(False)

            if algo == "oft":
                if hasattr(self, "var_loraplus_ratio") and str(self.var_loraplus_ratio.get() or "1.0").strip() != "1.0":
                    self.var_loraplus_ratio.set("1.0")
                if hasattr(self, "cb_loraplus"):
                    self.cb_loraplus.config(state="disabled")
            elif hasattr(self, "cb_loraplus"):
                self.cb_loraplus.config(state="normal")

            dora = bool(self.var_dora.get())
            ts_mode = (self.var_timestep.get() or "moss").strip().lower()

            if hasattr(self, "var_caption_template") and hasattr(self, "ent_caption_p_nl") and hasattr(self, "ent_caption_variants"):
                cap_tpl = (self.var_caption_template.get() or "auto").strip().lower()
                has_jsonl_hint = True
                if cap_tpl == "auto":
                    if getattr(self, "var_multi_subset", None) and self.var_multi_subset.get():
                        active_dirs = [
                            Path(str(s.get("path", "")).strip())
                            for s in (getattr(self, "subsets", None) or [])
                            if isinstance(s, dict) and s.get("enabled", True) and str(s.get("path", "")).strip()
                        ]
                        valid_dirs = [d for d in active_dirs if d.is_dir()]
                        if valid_dirs:
                            has_jsonl_hint = any((d / "train.jsonl").is_file() for d in valid_dirs)
                    else:
                        d_str = self.var_data_dir.get().strip() if hasattr(self, "var_data_dir") else ""
                        if d_str and Path(d_str).is_dir():
                            has_jsonl_hint = (Path(d_str) / "train.jsonl").is_file()
                cap_state = "disabled" if (cap_tpl == "nl" or (cap_tpl == "auto" and not has_jsonl_hint)) else "normal"
                self.ent_caption_p_nl.config(state=cap_state)
                self.ent_caption_variants.config(state=cap_state)

            if hasattr(self, "lokr_row"):
                if algo == "lokr":
                    self.lokr_row.pack(fill=tk.X, pady=(0, 4), before=self.reg_row)
                else:
                    self.lokr_row.pack_forget()
            if hasattr(self, "tlora_row"):
                if algo == "tlora":
                    self.tlora_row.pack(fill=tk.X, pady=(0, 4), before=self.reg_row)
                else:
                    self.tlora_row.pack_forget()

            if hasattr(self, "cb_input_dropout") and hasattr(self, "lbl_dora_drop_lock"):
                if dora:
                    if self.var_input_dropout.get() != "0.0":
                        self.var_input_dropout.set("0.0")
                    self.cb_input_dropout.config(state="disabled")
                    self.lbl_dora_drop_lock.config(text="DoRA开启时已自动锁0")
                else:
                    self.cb_input_dropout.config(state="normal")
                    self.lbl_dora_drop_lock.config(text="")

            if hasattr(self, "cb_mu"):
                if ts_mode == "uniform":
                    self.cb_mu.config(state="disabled")
                else:
                    self.cb_mu.config(state="normal")
            if hasattr(self, "slide_row") and hasattr(self, "aug_row"):
                if ts_mode == "slide" and caps.supports_slide_timestep:
                    self.slide_row.pack(fill=tk.X, pady=(0, 5), before=self.aug_row)
                else:
                    self.slide_row.pack_forget()

            from core.config_store import can_enable_teacher_distill, is_low_vram_preview_blocked

            vram_p = self.var_vram_preset.get() if hasattr(self, "var_vram_preset") else "auto"
            det_gb = float(getattr(self, "detected_vram_gb", 8.0) or 8.0)
            tc_val = self.var_target_compute.get() if hasattr(self, "var_target_compute") else "local"

            preview_blocked = is_low_vram_preview_blocked(vram_p, det_gb, tc_val)
            if preview_blocked and hasattr(self, "var_sample_every"):
                if str(self.var_sample_every.get() or "0").strip() != "0":
                    self.var_sample_every.set("0")
            if hasattr(self, "cb_sample_every") and hasattr(self, "ent_sample_prompt") and hasattr(self, "lbl_preview_guard"):
                if preview_blocked:
                    self.cb_sample_every.config(state="disabled")
                    self.ent_sample_prompt.config(state="disabled")
                    self.lbl_preview_guard.config(text="🛡️ 6G/8G默认关预览(防OOM)")
                else:
                    self.cb_sample_every.config(state="normal")
                    self.ent_sample_prompt.config(state="normal")
                    self.lbl_preview_guard.config(text="")

            teacher_ok, t_prec, _t_reason = can_enable_teacher_distill(vram_p, det_gb, tc_val)
            if not caps.supports_teacher_distill:
                teacher_ok = False
            if not teacher_ok and hasattr(self, "var_teacher_mode"):
                if str(self.var_teacher_mode.get() or "none").strip().lower() != "none":
                    self.var_teacher_mode.set("none")
            if hasattr(self, "cb_teacher_mode") and hasattr(self, "ent_distill_weight") and hasattr(self, "lbl_teacher_guard"):
                if not caps.supports_teacher_distill:
                    self.cb_teacher_mode.config(state="disabled")
                    self.ent_distill_weight.config(state="disabled")
                    self.lbl_teacher_guard.config(text="当前引擎未使用 Teacher 蒸馏")
                elif not teacher_ok:
                    self.cb_teacher_mode.config(state="disabled")
                    self.ent_distill_weight.config(state="disabled")
                    self.lbl_teacher_guard.config(text="⚠️ <=12G防OOM禁用")
                else:
                    self.cb_teacher_mode.config(state="readonly")
                    self.ent_distill_weight.config(state="normal")
                    self.lbl_teacher_guard.config(
                        text="💡 16G锁int8" if t_prec == "int8" else "✅ >=24G可用auto"
                    )

            train_scroll = getattr(self, "tab_scroll_map", {}).get("train")
            if train_scroll is None and hasattr(self, "tab_scrolls") and "train" in getattr(self, "tab_index_map", {}):
                train_scroll = self.tab_scrolls[self.tab_index_map["train"]]
            if train_scroll is not None:
                self._schedule_scroll_refresh(train_scroll)
        except Exception:
            pass

    def toggle_advanced_drawer(self):
        """展开或折叠【高阶算法 / 防过拟合 / 优化器调优区】专业抽屉。"""
        if not hasattr(self, "adv_drawer_frame"):
            return
        if self._adv_expanded:
            self.adv_drawer_frame.pack_forget()
            self.btn_adv_toggle.config(text="▸ 展开高阶算法 / 防过拟合 / 引擎调优区 (专业参数)")
            self._adv_expanded = False
        else:
            self.adv_drawer_frame.pack(fill=tk.X, pady=(6, 2))
            self.btn_adv_toggle.config(text="▾ 收起高阶算法 / 防过拟合 / 引擎调优区")
            self._adv_expanded = True
            self.on_dynamic_controls_changed()
        train_scroll = getattr(self, "tab_scroll_map", {}).get("train")
        if train_scroll is None and hasattr(self, "tab_scrolls") and "train" in getattr(self, "tab_index_map", {}):
            train_scroll = self.tab_scrolls[self.tab_index_map["train"]]
        if train_scroll is not None:
            self._schedule_scroll_refresh(train_scroll)

    def _reset_advanced_defaults(self):
        """加载常规基础预设前重置高阶参数默认态，防止上一模板残留特殊优化器或 Dropout。"""
        self._active_gpus_override = 1
        self.var_lokr_factor.set(ADVANCED_DEFAULTS["lokr_factor"])
        self.var_lokr_full_matrix.set(ADVANCED_DEFAULTS["lokr_full_matrix"])
        self.var_lokr_decompose_both.set(ADVANCED_DEFAULTS["lokr_decompose_both"])
        self.var_train_norms.set(ADVANCED_DEFAULTS["train_norms"])
        self.var_rank_dropout.set(ADVANCED_DEFAULTS["rank_dropout"])
        self.var_module_dropout.set(ADVANCED_DEFAULTS["module_dropout"])
        self.var_input_dropout.set(ADVANCED_DEFAULTS["input_dropout"])
        self.var_optimizer.set(ADVANCED_DEFAULTS["optimizer"])
        self.var_lr_scheduler.set(ADVANCED_DEFAULTS["lr_scheduler"])
        self.var_warmup_steps.set(ADVANCED_DEFAULTS["warmup_steps"])
        self.var_weight_decay.set(ADVANCED_DEFAULTS["weight_decay"])
        self.var_wd_rules.set(ADVANCED_DEFAULTS["wd_rules"])
        self.var_ema.set(ADVANCED_DEFAULTS["ema"])
        self.var_timestep.set(ADVANCED_DEFAULTS["timestep"])
        if hasattr(self, "var_timestep_mu_end"):
            self.var_timestep_mu_end.set(ADVANCED_DEFAULTS["timestep_mu_end"])
        if hasattr(self, "var_timestep_slide_window"):
            self.var_timestep_slide_window.set(ADVANCED_DEFAULTS["timestep_slide_window"])
        self.var_text_drop.set(ADVANCED_DEFAULTS["text_drop"])
        self.var_flip.set(ADVANCED_DEFAULTS["flip"])
        self.var_seed.set(ADVANCED_DEFAULTS["seed"])
        self.var_save_format.set(ADVANCED_DEFAULTS["save_format"])
        if hasattr(self, "var_caption_template"):
            self.var_caption_template.set(ADVANCED_DEFAULTS["caption_template"])
            self.var_caption_p_nl.set(ADVANCED_DEFAULTS["caption_p_nl"])
            self.var_caption_variants.set(ADVANCED_DEFAULTS["caption_variants"])
            self.var_int8_compute.set(ADVANCED_DEFAULTS["int8_compute"])
            self.var_compile_mode.set(ADVANCED_DEFAULTS["compile_mode"])
            self.var_step_release.set(ADVANCED_DEFAULTS["step_release"])
            self.var_sample_every.set(ADVANCED_DEFAULTS["sample_every"])
            self.var_sample_prompt.set(ADVANCED_DEFAULTS["sample_prompt"])
            self.var_teacher_mode.set(ADVANCED_DEFAULTS["teacher_mode"])
            self.var_distill_weight.set(ADVANCED_DEFAULTS["distill_weight"])
        if hasattr(self, "var_resample"):
            self.var_resample.set(ADVANCED_DEFAULTS["resample"])
        if hasattr(self, "var_background"):
            self.var_background.set(ADVANCED_DEFAULTS["background"])
        if hasattr(self, "var_tlora_min_rank"):
            self.var_tlora_min_rank.set(ADVANCED_DEFAULTS["tlora_min_rank"])
        if hasattr(self, "var_tlora_alpha"):
            self.var_tlora_alpha.set(ADVANCED_DEFAULTS["tlora_alpha"])

    def highlight_active_preset(self, preset_id: str):
        """高亮当前激活的黄金预设按钮，并恢复其余预设的基准配色。"""
        self._active_preset_id = preset_id
        for pid, btn in self.preset_buttons.items():
            base_bg, base_fg, active_bg = self._preset_base_styles.get(pid, (self.input_bg, self.text_main, self.accent_blue))
            if pid == preset_id:
                btn.set_colors(active_bg, self.on_accent, active_bg, active_bg)
            else:
                btn.set_colors(base_bg, base_fg, None, active_bg)

    def apply_preset(self, preset_id: str):
        """应用当前激活 EngineAdapter 声明的场景预设，并按当前目标算力自动派生 cloud/local 参数与同步联动。"""
        adapter = self._get_active_adapter()
        preset = adapter.get_preset_by_id(preset_id)
        if not preset:
            return

        self._reset_advanced_defaults()
        self.var_multi_subset.set(bool(preset.get("multi_subset", False)))
        self._apply_subset_panel_visibility()

        target_compute = (self.var_target_compute.get() or "local").strip().lower()
        resolved_vals, cloud_notes = adapter.resolve_preset_for_target(preset_id, target_compute)
        cloud_notes = list(cloud_notes or [])
        try:
            self._active_gpus_override = max(1, int(resolved_vals.get("active_gpus", 1) or 1))
        except (TypeError, ValueError):
            self._active_gpus_override = 1

        from core.presets import DEFAULT_LEGACY_TRIGGERS, DEFAULT_PLACEHOLDER_LORA_NAMES

        cur_lora_name = (self.var_lora_name.get() or "").strip()
        cur_trigger = (self.var_trigger.get() or "").strip()

        var_map = {
            "repeats": self.var_repeats,
            "epochs": self.var_epochs,
            "rank": self.var_rank,
            "alpha": self.var_alpha,
            "algo": self.var_algo,
            "dora": self.var_dora,
            "target_preset": self.var_target_preset,
            "loraplus_ratio": self.var_loraplus_ratio,
            "lr": self.var_lr,
            "grad_acc": self.var_grad_acc,
            "timestep_mu": self.var_timestep_mu,
            "lora_name": self.var_lora_name,
            "trigger_word": self.var_trigger,
            "lokr_factor": self.var_lokr_factor,
            "lokr_full_matrix": self.var_lokr_full_matrix,
            "lokr_decompose_both": self.var_lokr_decompose_both,
            "train_norms": self.var_train_norms,
            "rank_dropout": self.var_rank_dropout,
            "module_dropout": self.var_module_dropout,
            "input_dropout": self.var_input_dropout,
            "text_drop": self.var_text_drop,
            "ema": self.var_ema,
            "optimizer": self.var_optimizer,
            "weight_decay": self.var_weight_decay,
            "timestep": self.var_timestep,
        }
        if hasattr(self, "var_precision"):
            var_map["precision"] = self.var_precision
        if hasattr(self, "var_resolution"):
            var_map["resolution"] = self.var_resolution
        if hasattr(self, "var_save_every"):
            var_map["save_every"] = self.var_save_every
        if hasattr(self, "var_timestep_mu_end"):
            var_map["timestep_mu_end"] = self.var_timestep_mu_end
        if hasattr(self, "var_timestep_slide_window"):
            var_map["timestep_slide_window"] = self.var_timestep_slide_window
        if hasattr(self, "var_resample"):
            var_map["resample"] = self.var_resample
        if hasattr(self, "var_background"):
            var_map["background"] = self.var_background
        if hasattr(self, "var_tlora_min_rank"):
            var_map["tlora_min_rank"] = self.var_tlora_min_rank
        if hasattr(self, "var_tlora_alpha"):
            var_map["tlora_alpha"] = self.var_tlora_alpha
        for key, val in resolved_vals.items():
            if key == "lora_name" and cur_lora_name not in DEFAULT_PLACEHOLDER_LORA_NAMES:
                continue
            if key == "trigger_word" and cur_trigger not in DEFAULT_LEGACY_TRIGGERS:
                continue
            if key in var_map:
                var_map[key].set(val)

        if preset.get("align_steps", False):
            self.align_steps_by_formula(silent=True)

        if target_compute != "local":
            cloud_notes.extend(self._apply_target_save_and_ema(target_compute))
        elif adapter.engine_id == "kohaku":
            self.var_save_every.set("100")

        self.on_dynamic_controls_changed()
        self.recalculate_math()
        self.update_quick_status_summary()
        self.highlight_active_preset(preset_id)
        if hasattr(self, "refresh_onboarding_checklist"):
            self.refresh_onboarding_checklist()
        if hasattr(self, "_schedule_dirty_check"):
            self._schedule_dirty_check()
        dialog_msg = preset.get("dialog_message", "")
        if cloud_notes:
            dialog_msg += "\n\n【☁️ 云端算力自动适配】\n" + "\n".join(f"• {n}" for n in cloud_notes)
        if dialog_msg:
            messagebox.showinfo(preset.get("dialog_title", preset.get("label", "预设已应用")), dialog_msg)

    # ==================== 引擎管理、更新检索与工作台调度（转发至控制器） ====================
    def check_trainer_status(self):
        return self.engine_ctrl.check_trainer_status()

    def open_trainer_folder(self):
        return self.engine_ctrl.open_trainer_folder()

    def open_trainer_github(self):
        return self.engine_ctrl.open_trainer_github()

    def open_native_workbench(self):
        return self.engine_ctrl.open_native_workbench()

    def patch_trainer_manually(self):
        return self.engine_ctrl.patch_trainer_manually()

    @staticmethod
    def _force_rmtree(target: Path):
        return EngineController.force_rmtree(target)

    @staticmethod
    def _backup_trainer_user_data(trainer_dir: Path, backup_dir: Path):
        return EngineController.backup_trainer_user_data(trainer_dir, backup_dir)

    @staticmethod
    def _restore_trainer_user_data(backup_dir: Path, trainer_dir: Path):
        return EngineController.restore_trainer_user_data(backup_dir, trainer_dir)

    def download_or_clone_trainer(self):
        return self.engine_ctrl.download_or_clone_trainer()

    def check_for_updates(self, silent: bool = False):
        return self.update_ctrl.check_for_updates(silent=silent)

    def _open_update_confirm_dialog(self, app_info: dict, trn_info: dict):
        return self.update_ctrl.open_update_confirm_dialog(app_info, trn_info)

    def refresh_train_env_status(self):
        """根据当前激活引擎的 train_python 重新探测并更新独立环境状态文字。"""
        adapter = self._get_active_adapter()
        cur_py = self.var_train_python.get().strip()
        if cur_py and not is_project_isolated_python(cur_py, PROJECT_ROOT, require_exists=True):
            cur_py = ""
            self.var_train_python.set("")
        py_exe = cur_py or resolve_train_python(
            "",
            self.var_comfy_dir.get().strip(),
            engine_id=adapter.engine_id,
            engine_runtimes=getattr(self, "_engine_runtimes", None),
        )
        if not py_exe:
            self.var_train_env_stat.set(
                f"⚠️ 尚未安装 {adapter.display_name} 专属独立环境，请点击上方【⚡ 一键安装独立环境】自动部署。"
            )
            return

        def _probe_bg():
            info = probe_python_runtime(
                py_exe,
                source="当前配置",
                trainer_dir=adapter.get_trainer_dir(PROJECT_ROOT),
                engine_id=adapter.engine_id,
            )

            def _apply():
                cur_ad = self._get_active_adapter()
                if cur_ad.engine_id != adapter.engine_id:
                    return
                if not self.var_train_python.get().strip() and info.get("usable_for_train") and info.get("path"):
                    self.var_train_python.set(info["path"])
                self.var_train_env_stat.set(info.get("label") or f"当前解释器: {py_exe}")

            self._enqueue_ui(_apply)

        threading.Thread(target=_probe_bg, daemon=True).start()

    def open_model_download_dialog(self):
        """打开数据驱动一键拉取缺失底模对话框（高 DPI 底部锚定 + 非模态外部进度条与断点续传）。"""
        adapter = self._get_active_adapter()
        slots = adapter.get_model_slots()
        catalog = adapter.get_model_catalog()

        dlg = tk.Toplevel(self.root)
        dlg.title(f"从 Hugging Face / 国内镜像拉取 {adapter.display_name} 缺失底模")
        dlg.configure(bg=self.bg_dark)
        dlg.transient(self.root)
        dlg.grab_set()
        apply_windows_dark_titlebar(dlg)

        wrap = tk.Frame(dlg, bg=self.bg_dark, padx=14, pady=12)
        wrap.pack(fill=tk.BOTH, expand=True)

        btn_row = tk.Frame(wrap, bg=self.bg_dark)
        btn_row.pack(side=tk.BOTTOM, fill=tk.X, pady=(10, 0))

        tk.Label(
            wrap,
            text=f"⬇️ 勾选需要补齐的 {adapter.display_name} 底座组件（支持 .part 断点续传，自动存入 ./models/）：",
            bg=self.bg_dark,
            fg=self.accent_blue,
            font=(self.font_family, 10, "bold"),
            anchor="w",
        ).pack(fill=tk.X, pady=(0, 8))

        grid = tk.Frame(wrap, bg=self.card_bg, padx=10, pady=10)
        grid.pack(fill=tk.BOTH, expand=True, pady=(0, 8))
        grid.columnconfigure(1, weight=1)

        target_models_root = PROJECT_ROOT / "models"

        def _resume_hint(meta_obj: dict) -> str:
            st = get_model_resume_status(meta_obj, target_models_root)
            sz_h = str(meta_obj.get("size_hint") or "").strip()
            parts = [sz_h] if sz_h else []
            if st.get("part_bytes", 0) > 0:
                parts.append(f"可续传 {format_bytes_human(st['part_bytes'])}")
            return (" · " + " | ".join(parts)) if parts else ""

        slot_controls = []
        row_idx = 0
        for slot in slots:
            var_path = self.get_model_slot_var(slot.config_key, create=True)
            has_file = bool(var_path.get().strip() and Path(var_path.get().strip()).is_file())
            cands = [k for k in (slot.catalog_keys or ()) if k in catalog and catalog[k].get("repo_id")]
            if not cands:
                continue

            var_chk = tk.BooleanVar(value=(slot.required and not has_file))
            var_key = tk.StringVar(value=cands[0])
            status_tag = " [已有]" if has_file else (" [可选]" if not slot.required else " [缺失]")
            ttk.Checkbutton(grid, text=f"{slot.label}{status_tag}", variable=var_chk).grid(row=row_idx, column=0, sticky="w", pady=4)

            if len(cands) > 1:
                disp_map = {f"{k} | {catalog[k].get('label', k)}{_resume_hint(catalog[k])}": k for k in cands}
                rev_map = {v: k for k, v in disp_map.items()}
                var_disp = tk.StringVar(value=rev_map[cands[0]])
                cb = ttk.Combobox(grid, textvariable=var_disp, values=list(disp_map.keys()), state="readonly", width=42)
                cb.grid(row=row_idx, column=1, sticky="ew", padx=8)
                cb.bind("<<ComboboxSelected>>", lambda _e, vd=var_disp, vk=var_key, dm=disp_map: vk.set(dm.get(vd.get(), cands[0])))
            else:
                meta = catalog[cands[0]]
                ttk.Label(grid, text=f"{cands[0]} ({meta.get('filename', '')}){_resume_hint(meta)}").grid(row=row_idx, column=1, sticky="w", padx=8)

            slot_controls.append((slot, var_chk, var_key))
            row_idx += 1

        var_mirror = tk.StringVar(value="auto")
        ttk.Label(grid, text="下载线路偏好:").grid(row=row_idx, column=0, sticky="w", pady=(8, 2))
        ttk.Combobox(grid, textvariable=var_mirror, values=["auto", "hf_mirror", "huggingface"], state="readonly", width=26).grid(row=row_idx, column=1, sticky="ew", padx=8, pady=(8, 2))

        hint_lbl = tk.Label(
            wrap,
            text="提示：auto 会在有系统代理时直连 HF，否则自动优选国内镜像 hf-mirror.com（点击开始将弹出外部可视进度窗）",
            bg=self.bg_dark,
            fg=self.accent_yellow,
            font=(self.font_family, 8),
            anchor="w",
            wraplength=640,
            justify=tk.LEFT,
        )
        hint_lbl.pack(fill=tk.X, pady=(2, 0))

        def _start_dl():
            selected_pairs = [(slot, vk.get()) for slot, vc, vk in slot_controls if vc.get()]
            keys = [k for _, k in selected_pairs]
            if not keys:
                messagebox.showinfo("提示", "请至少勾选一个需要拉取的模型文件。", parent=dlg)
                return
            mirror_mode = var_mirror.get()
            dlg.destroy()

            cancel_evt = threading.Event()
            prog = create_download_progress_dialog(
                self.root,
                title=f"⬇️ 拉取 {adapter.display_name} 缺失底模",
                stage=f"正在探测 {len(keys)} 个底模精确大小与断点状态...",
                detail=f"目标：{PROJECT_ROOT / 'models'} | 线路：{mirror_mode} | 支持隐藏到后台",
                cancel_event=cancel_evt,
            )

            def _worker():
                def _batch_prog(info: dict):
                    if not isinstance(info, dict):
                        return
                    self._enqueue_ui(
                        lambda s=info.get("stage"), d=info.get("detail"), g=int(info.get("downloaded", 0) or 0), t=int(info.get("total", 0) or 0), bl=(info.get("byte_label") or "已下载"): prog.set_progress(
                            g, t, stage=s, detail=d, byte_label=bl
                        )
                    )

                res = download_missing_models(
                    keys,
                    target_root=PROJECT_ROOT / "models",
                    mirror_mode=mirror_mode,
                    on_batch_progress=_batch_prog,
                    on_log=lambda s: self._enqueue_ui(lambda t=s: self.monitor.log(t)),
                    cancel_event=cancel_evt,
                )

                def _done():
                    prog.close()
                    dl_map = res.get("downloaded") or {}
                    for slot, item_k in selected_pairs:
                        dl_p = dl_map.get(slot.slot_key) or dl_map.get(item_k)
                        if dl_p:
                            self.get_model_slot_var(slot.config_key, create=True).set(dl_p)
                    self.auto_scan_models(silent=True)
                    self.save_local_config()
                    if hasattr(self, "refresh_onboarding_checklist"):
                        self.refresh_onboarding_checklist()
                    if res.get("ok"):
                        self.monitor.log(f"✅ [底模拉取] {adapter.display_name} 所选底模下载完成并已绑定！\n")
                        messagebox.showinfo("拉取成功", f"{adapter.display_name} 底模下载完成并已绑定，现在可以直接开始训练！")
                    else:
                        err_t = "\n".join(res.get("errors") or [])
                        if res.get("cancelled"):
                            self.monitor.log("🟡 [底模拉取] 用户已取消（已保留 .part 断点，可随时续传）。\n")
                            messagebox.showinfo("已取消下载", "已安全中止并保留 .part 断点，下次可断点续传。")
                        else:
                            log_app_event("ERROR", f"底模拉取未全部完成 ({adapter.display_name}): {err_t}")
                            messagebox.showwarning("部分未完成", f"下载未全部成功（已保存断点 .part，可重试续传）：\n{err_t}")

                self._enqueue_ui(_done)

            threading.Thread(target=_worker, daemon=True).start()

        FlatButton(btn_row, text="开始断点下载", bg=self.accent_green, fg=self.on_accent, font=(self.font_family, 9, "bold"), padx=12, pady=5, command=_start_dl).pack(side=tk.RIGHT, padx=(6, 0))
        FlatButton(btn_row, text="取消 / 关闭", bg=self.input_bg, fg=self.text_main, font=(self.font_family, 9), padx=10, pady=5, command=dlg.destroy).pack(side=tk.RIGHT)

        try:
            dlg.update_idletasks()
            req_w = max(680, dlg.winfo_reqwidth() + 36, btn_row.winfo_reqwidth() + 48)
            req_h = max(380, dlg.winfo_reqheight() + 24)
            sw = max(800, dlg.winfo_screenwidth())
            sh = max(600, dlg.winfo_screenheight())
            fw = min(sw - 60, req_w)
            fh = min(sh - 80, req_h)
            dlg.minsize(min(sw - 60, 640), min(sh - 80, req_h))
            dlg.geometry(f"{fw}x{fh}")
        except Exception:
            dlg.geometry("680x420")

    def _trigger_runtime_bootstrap_from_dialog(self, parent_dlg=None, *, engine_id: str = ""):
        """从诊断报告弹窗一键关闭并直接启动目标引擎隔离 venv 安装（免二次确认）。"""
        if parent_dlg is not None:
            try:
                if parent_dlg.winfo_exists():
                    parent_dlg.destroy()
            except Exception:
                pass
        self.run_runtime_bootstrap_dialog(auto_mode="install_isolated", target_engine_id=engine_id)

    def run_runtime_bootstrap_dialog(self, *, auto_mode: str = "", target_engine_id: str = ""):
        """分引擎一键安装完全物理隔离的独立虚拟环境（支持直通模式与高 DPI 自适应弹窗）。"""
        if self.is_training:
            messagebox.showwarning("训练进行中", "请先停止当前训练后再调整运行环境。")
            return
        cur_adapter = self._get_active_adapter()
        target_eng = str(target_engine_id or cur_adapter.engine_id or "kohaku").strip().lower()
        if target_eng == cur_adapter.engine_id:
            target_adapter = cur_adapter
        else:
            target_adapter = get_adapter("anima" if target_eng == "fizgig" else "moss", target_eng)
        trainer_dir = target_adapter.get_trainer_dir(PROJECT_ROOT)
        cur_py = (
            (self.var_train_python.get().strip() if target_eng == cur_adapter.engine_id else "")
            or resolve_train_python(
                "",
                self.var_comfy_dir.get().strip(),
                engine_id=target_eng,
                engine_runtimes=self._engine_runtimes,
            )
        )

        def _launch_install(mode: str, *, also_install_toolchains: bool = False, tc_info: dict = None):
            self.monitor.log(f"\n[环境部署:{target_eng}] 开始执行 {mode}（详细日志实时输出至本面板）...\n")
            cancel_evt = threading.Event()
            prog = create_download_progress_dialog(
                self.root,
                title=f"⚡ 安装 {target_adapter.display_name} 独立环境",
                stage="正在初始化环境部署...",
                detail=f"模式：{mode} | 详情实时同步至右侧日志，也可隐藏到后台",
                cancel_event=cancel_evt,
            )

            def _on_prog(info):
                if not isinstance(info, dict):
                    return
                st = info.get("stage")
                dt = info.get("detail")
                got = int(info.get("downloaded", 0) or 0)
                tot = int(info.get("total", 0) or 0)
                bl = info.get("byte_label") or "已下载/写入"
                self._enqueue_ui(
                    lambda s=st, d=dt, g=got, t=tot, b=bl: prog.set_progress(
                        g, t, stage=s, detail=d, byte_label=b
                    )
                )

            def _worker():
                try:
                    res = bootstrap_local_runtime(
                        mode=mode,
                        target_python=cur_py,
                        trainer_dir=trainer_dir,
                        project_root=PROJECT_ROOT,
                        engine_id=target_eng,
                        on_log=lambda txt: self._enqueue_ui(lambda t=txt: self.monitor.log(t)),
                        on_progress=_on_prog,
                        cancel_event=cancel_evt,
                    )

                    def _done():
                        prog.close()
                        installed_py = str(res.get("train_python") or "").strip()
                        if installed_py:
                            if not isinstance(getattr(self, "_engine_runtimes", None), dict):
                                self._engine_runtimes = {}
                            self._engine_runtimes.setdefault(target_eng, {})["train_python"] = installed_py
                        if target_eng == self._get_active_adapter().engine_id:
                            if installed_py:
                                self.var_train_python.set(installed_py)
                            self.var_train_env_stat.set(f"✅ {target_eng} 独立环境就绪 ({res.get('mode')}) -> {installed_py}")
                            if hasattr(self, "refresh_train_env_status"):
                                self.refresh_train_env_status()
                        self.save_local_config()
                        if hasattr(self, "refresh_onboarding_checklist"):
                            self.refresh_onboarding_checklist()
                        extra_note = ""
                        if also_install_toolchains and mode == "install_isolated":
                            tc_payload = dict(tc_info or probe_host_system_toolchains())
                            if tc_payload.get("needs_any"):
                                tc_res = launch_elevated_toolchain_installer(tc_payload, project_root=PROJECT_ROOT)
                                if tc_res.get("ok"):
                                    extra_note = "\n\n已同时拉起系统编译工具链（MSVC / Win11 SDK / CUDA）提权安装窗口，完成后重启软件即可生效。"
                                else:
                                    warn_tc = str(tc_res.get("error") or "未启动")
                                    self.monitor.log(f"⚠️ [工具链补装提示] {warn_tc}\n")
                                    extra_note = f"\n\n提示：系统编译工具链提权窗口未完成启动（{warn_tc}），不影响基础训练，后续可在硬件诊断报告内再次点击补装。"
                        messagebox.showinfo(
                            "配置完成",
                            f"{target_adapter.display_name} 独立环境部署成功！\n模式：{res.get('mode')}\n解释器：{installed_py}{extra_note}",
                        )

                    self._enqueue_ui(_done)
                except Exception as err:
                    def _err(e=err):
                        prog.close()
                        if cancel_evt.is_set() or "取消" in str(e):
                            self.monitor.log(f"🟡 [环境部署] 已取消（已保留已完成及 .part 断点缓存）：{e}\n")
                            messagebox.showinfo("已取消（已保存断点）", f"{e}\n\n下次点击【⚡ 一键安装独立环境】将自动接着已下载部分继续安装。")
                        else:
                            log_app_event("ERROR", f"环境部署失败 ({target_eng}): {e}")
                            self.monitor.log(f"❌ [环境部署失败] {e}\n")
                            messagebox.showerror("部署失败", str(e))

                    self._enqueue_ui(_err)

            threading.Thread(target=_worker, daemon=True).start()

        if auto_mode in ("install_isolated", "cloud_lightweight"):
            _launch_install(auto_mode)
            return

        gpus = detect_local_gpus()
        choice_win = tk.Toplevel(self.root)
        choice_win.title(f"一键安装 {target_adapter.display_name} 独立隔离环境")
        choice_win.configure(bg=self.bg_dark)
        choice_win.transient(self.root)
        choice_win.grab_set()
        apply_windows_dark_titlebar(choice_win)

        w = tk.Frame(choice_win, bg=self.bg_dark, padx=14, pady=12)
        w.pack(fill=tk.BOTH, expand=True)

        btn_f = tk.Frame(w, bg=self.bg_dark)
        btn_f.pack(side=tk.BOTTOM, fill=tk.X, pady=(12, 0))

        tk.Label(
            w,
            text=f"⚡ 为 {target_adapter.display_name} 安装独立 Python 隔离环境（不混用外部整合包，不同引擎互相独立）：",
            bg=self.bg_dark,
            fg=self.accent_blue,
            font=(self.font_family, 9, "bold"),
            wraplength=580,
            justify=tk.LEFT,
        ).pack(fill=tk.X, pady=(0, 10))

        default_mode = "install_isolated" if gpus else "cloud_lightweight"
        var_m = tk.StringVar(value=default_mode)
        iso_label = (
            "一键安装 Kohaku 独立环境（./venv 或 runtime/engines/kohaku/venv：Python + 匹配驱动 Torch + 算子）"
            if target_eng == "kohaku"
            else "一键安装 Fizgig 独立环境（runtime/engines/fizgig/venv：专版 Torch / Transformers / HQQ / Voluptuous / Triton）"
        )
        ttk.Radiobutton(w, text=iso_label, variable=var_m, value="install_isolated").pack(anchor="w", pady=6)
        ttk.Radiobutton(w, text="纯云端轻量模式（免下载 3GB PyTorch，仅建轻量隔离 venv 并补齐 Pillow / kaggle / huggingface_hub）", variable=var_m, value="cloud_lightweight").pack(anchor="w", pady=6)

        tc_info = probe_host_system_toolchains()
        var_install_tc = tk.BooleanVar(value=(target_eng == "kohaku" and default_mode == "install_isolated" and bool(tc_info.get("needs_any"))))
        chk_tc = None
        if tc_info.get("needs_any"):
            miss_parts = []
            if tc_info.get("needs_msvc"):
                miss_parts.append("MSVC C++")
            if tc_info.get("needs_win_sdk"):
                miss_parts.append("Windows SDK")
            if tc_info.get("needs_cuda_toolkit"):
                miss_parts.append("CUDA Toolkit")
            chk_tc = ttk.Checkbutton(
                w,
                text=f"同时补装缺失的系统编译工具链（{' / '.join(miss_parts)}，将弹出管理员 UAC，约 数 GB；仅跑云端或基础 Eager 可不勾）",
                variable=var_install_tc,
            )
            chk_tc.pack(anchor="w", pady=(8, 4))

            def _sync_tc_state(*_):
                if chk_tc is None:
                    return
                if var_m.get() == "cloud_lightweight":
                    var_install_tc.set(False)
                    chk_tc.configure(state="disabled")
                else:
                    chk_tc.configure(state="normal")

            var_m.trace_add("write", _sync_tc_state)
            _sync_tc_state()

        def _go():
            mode = var_m.get()
            also_tc = bool(var_install_tc.get()) and mode == "install_isolated"
            choice_win.destroy()
            _launch_install(mode, also_install_toolchains=also_tc, tc_info=tc_info)

        FlatButton(btn_f, text="立即执行", bg=self.accent_green, fg=self.on_accent, font=(self.font_family, 9, "bold"), padx=12, pady=5, command=_go).pack(side=tk.RIGHT, padx=(6, 0))
        FlatButton(btn_f, text="取消", bg=self.input_bg, fg=self.text_main, font=(self.font_family, 9), padx=10, pady=5, command=choice_win.destroy).pack(side=tk.RIGHT)

        try:
            choice_win.update_idletasks()
            req_w = max(640, choice_win.winfo_reqwidth() + 36, btn_f.winfo_reqwidth() + 48)
            req_h = max(250, choice_win.winfo_reqheight() + 24)
            sw = max(800, choice_win.winfo_screenwidth())
            sh = max(600, choice_win.winfo_screenheight())
            choice_win.minsize(min(sw - 60, req_w), min(sh - 80, req_h))
            choice_win.geometry(f"{min(sw - 60, req_w)}x{min(sh - 80, req_h)}")
        except Exception:
            choice_win.geometry("660x280")

    def _format_hardware_doctor_report(self, adapter, py_exe: str, rep: dict) -> str:
        """格式化硬件工具链体检报告，使用清晰分级 Markdown 结构并彻底避免原始字典格式泄露。"""
        venv_missing = bool(rep.get("venv_missing")) or not str(py_exe or "").strip()
        eff_py = str(py_exe or rep.get("effective_python") or "").strip()
        py_desc = f"`{eff_py}`" if (eff_py and not venv_missing) else f"**尚未安装项目隔离 venv**（本次使用系统回退 Python: `{eff_py or sys.executable}`）"
        lines = [
            f"# {adapter.display_name} 硬件与工具链体检报告",
            f"- 操作系统: **{rep.get('os')} {rep.get('os_release')}**  |  Python: `{rep.get('python')}`  |  PyTorch CUDA: `{rep.get('torch_cuda') or 'None'}`",
            f"- 当前解释器: {py_desc}",
            "",
            "## 检测到的显卡设备",
        ]
        devs = rep.get("devices") or []
        host_gpus = rep.get("host_gpus") or []
        if not devs and host_gpus:
            lines.append("- ⚠️ 当前测试环境尚未安装 CUDA PyTorch，以下为本机物理探测显卡（点击下方【⚡ 一键安装/修复独立环境】后即可满血启用）：")
            for hg in host_gpus:
                lines.append(f"  - **GPU[{hg.get('index', 0)}] {hg.get('name')}**  |  架构: `{hg.get('arch', '-')}`  |  显存: `{hg.get('total_gb', '?')} GB`")
        elif not devs:
            lines.append("- ⚠️ 未检测到 CUDA / GPU 设备")
        for d in devs:
            lines.append(
                f"- **GPU[{d.get('index')}] {d.get('name')}**  |  架构: `{d.get('arch')}`  |  显存: `{d.get('memory_gib')} GiB`  |  BF16: `{d.get('bf16')}`  |  FP8: `{d.get('fp8')}`"
            )

        if rep.get("engine") == "fizgig":
            lines.extend(["", "## Fizgig 核心包版本矩阵"])
            for pkg, ver in (rep.get("packages") or {}).items():
                lines.append(f"- `{pkg}`: **{ver or '未安装'}**")
            lines.extend(["", "## 模型家族驱动模块"])
            for mod_n, st in (rep.get("families") or {}).items():
                lines.append(f"- `{mod_n}`: `{st}`")
        else:
            msvc_raw = rep.get("msvc") if isinstance(rep.get("msvc"), dict) else {}
            cl_ok = "✅ 已在 PATH" if msvc_raw.get("cl_on_path") else "⚠️ 未检测到 cl.exe"
            vs_ok = "✅ 已发现 VS Build Tools" if msvc_raw.get("vswhere_sees_vs") else "⚠️ 未发现 VS Build Tools"
            vers_txt = ", ".join(str(v) for v in (msvc_raw.get("msvc_versions") or [])) or "无"
            lines.extend([
                "",
                "## MSVC C++ 编译工具链",
                f"- C++ 编译器 (`cl.exe`): {cl_ok}",
                f"- Visual Studio 安装器 (`vswhere`): {vs_ok}  |  已发现版本: `{vers_txt}`",
                "",
                "## 编译器与加速后端状态",
            ])
            for k, v in (rep.get("compilers") or {}).items():
                lines.append(f"- `{k}`: `{v}`")

        lines.extend(["", "## 缺失项与修复建议"])
        miss = rep.get("missing") or []
        if not miss:
            lines.append("✅ 全部核心算子、依赖库与工具链均已就绪！")
        else:
            for item in miss:
                lines.append(f"⚠️ {item.get('what')}\n建议修复: {item.get('fix')}")

        warns = rep.get("warnings") or []
        if warns:
            lines.extend(["", "## 兼容性告警"])
            for w_txt in warns:
                lines.append(f"- {w_txt}")

        bfail = rep.get("backend_failures") or {}
        if bfail:
            lines.extend(["", "## 历史失败内核缓存"])
            for k, v in bfail.items():
                lines.append(f"- `{k}`: `{v}`")

        lines.extend(["", "## 💡 实战影响与建议结论"])
        if not miss and not warns and not venv_missing:
            lines.append("✅ 当前引擎核心算子与工具链完全就绪，可满血运行本地与云端训练任务。")
        elif rep.get("engine") == "fizgig":
            if not miss and not venv_missing:
                lines.append("✅ Fizgig 独立环境与必需依赖全部就绪，可直接开始 Anima / Krea 2 训练。")
            else:
                lines.append("⚠️ 当前 Fizgig 独立环境尚未安装或存在缺失项，请直接点击窗口下方 **⚡ 一键安装/修复独立环境** 按钮全自动部署隔离 venv！")
        else:
            miss_blob = "\n".join(str(m.get("what", "")).lower() for m in miss)
            needs_toolchain = any(k in miss_blob for k in ("msvc", "nvcc", "windows sdk", "tilelang", "triton-windows", "compile@cpu"))
            if venv_missing:
                lines.append("⚠️ 当前 Kohaku 尚未配置项目独立 venv，请直接点击窗口下方 **⚡ 一键安装/修复独立环境** 完成部署！")
            elif needs_toolchain:
                lines.extend([
                    "- **重要结论**：你的 Python 独立环境与算子库已安装完整，当前缺失的是 **Windows 系统级 C++/CUDA 编译器工具链**（与 Python 虚拟环境分离）。",
                    "- **Kaggle 云端双卡 T4 炼丹**：本机 MSVC / CUDA Toolkit / TileLang 缺失 **完全零影响**，可直接云端开炼。",
                    "- **本机基础 Eager 模式**：关闭 `torch.compile` 与 `INT8` 计算即可直接稳定运行。",
                    "- **本机开启 Triton / TileLang / torch.compile 低显存加速**：直接点击窗口下方 **⚡ 一键补装编译工具链 (MSVC+CUDA)** 按钮，授权管理员自动安装后重启软件即可！",
                ])
            else:
                lines.append("⚠️ 建议点击窗口下方 **⚡ 一键安装/修复独立环境** 自动修复项目专属独立 venv。")

        return "\n".join(lines)

    def run_hardware_doctor_dialog(self, clear_failures: bool = False, *, sync_for_test: bool = False):
        """异步按当前激活引擎执行深度硬件与工具链体检（带即时进度窗与一键修复按钮）。"""
        adapter = self._get_active_adapter()
        py_exe = self.var_train_python.get().strip() or resolve_train_python(
            "",
            self.var_comfy_dir.get().strip(),
            engine_id=adapter.engine_id,
            engine_runtimes=getattr(self, "_engine_runtimes", None),
        )
        trainer_dir = adapter.get_trainer_dir(PROJECT_ROOT)

        if sync_for_test:
            res = run_engine_doctor(adapter.engine_id, py_exe, trainer_dir, clear_failures=clear_failures)
            if not res.get("ok"):
                return False, str(res.get("error") or "诊断失败")
            body = self._format_hardware_doctor_report(adapter, py_exe, res.get("report") or {})
            return True, body

        if getattr(self, "_diag_busy", False):
            messagebox.showinfo("正在诊断", "后台已有硬件或环境自检任务正在运行，请稍候片刻...")
            return False, ""

        self._diag_busy = True
        t0 = time.monotonic()
        self.monitor.log(f"\n[硬件诊断] 正在后台运行 {adapter.display_name} 深度体检（含编译器与算子矩阵，通常需 3~15 秒）...\n")
        _busy_dlg, close_busy = create_busy_progress_dialog(
            self.root,
            f"正在执行 {adapter.display_name} 深度硬件诊断",
            f"🩺 正在体检 {adapter.display_name} 工具链与 GPU 算子矩阵...",
            "后台运行中（不会卡死界面），检测完成后将自动弹出完整报告。",
        )

        def _worker():
            try:
                res = run_engine_doctor(adapter.engine_id, py_exe, trainer_dir, clear_failures=clear_failures)
                elapsed = time.monotonic() - t0

                def _finish():
                    self._diag_busy = False
                    close_busy()
                    if not res.get("ok"):
                        err_t = str(res.get("error") or "未知错误")
                        log_app_event("ERROR", f"硬件诊断失败 ({adapter.display_name}, {elapsed:.1f}s): {err_t}")
                        self.monitor.log(f"❌ [硬件诊断失败] ({elapsed:.1f}s): {err_t}\n")
                        show_error_report_dialog(
                            self.root,
                            "硬件诊断失败",
                            f"未能完成 {adapter.display_name} 硬件与工具链诊断",
                            err_t,
                            on_export_bundle=lambda **kw: self.export_diagnostic_bundle_ui(**kw),
                        )
                        return
                    raw_rep = res.get("report") or {}
                    body = self._format_hardware_doctor_report(adapter, py_exe, raw_rep)
                    self._last_doctor_result = {
                        "text": body,
                        "raw": raw_rep,
                        "engine_id": adapter.engine_id,
                        "python": py_exe,
                    }
                    try:
                        export_doctor_report(
                            body,
                            raw_rep,
                            get_logs_dir(PROJECT_ROOT) / "latest_doctor_report.txt",
                            engine_id=adapter.engine_id,
                            python_exe=py_exe,
                            project_root=PROJECT_ROOT,
                        )
                    except Exception:
                        pass
                    self.monitor.log(f"✅ [硬件诊断完成] {adapter.display_name} 体检完毕（耗时 {elapsed:.1f}s）。\n")

                    extra_btns = [
                        (
                            "💾 导出诊断报告",
                            self.accent_yellow,
                            lambda d=None: self._export_doctor_report_ui(body, raw_rep, adapter.engine_id, py_exe, parent_dlg=d),
                        ),
                    ]
                    tc_miss = detect_missing_system_toolchains(raw_rep)
                    if tc_miss.get("needs_any"):
                        extra_btns.insert(
                            0,
                            (
                                "⚡ 一键补装编译工具链 (MSVC+CUDA)",
                                self.accent_peach,
                                self.on_accent,
                                lambda d=None, tm=tc_miss: self._trigger_toolchain_install_ui(tm, parent_dlg=d),
                            ),
                        )
                    rt_miss = detect_missing_engine_runtime(raw_rep, py_exe, adapter.engine_id, PROJECT_ROOT)
                    if rt_miss.get("needs_runtime_install"):
                        extra_btns.insert(
                            0,
                            (
                                "⚡ 一键安装/修复独立环境",
                                self.accent_green,
                                self.on_accent,
                                lambda d=None, eid=adapter.engine_id: self._trigger_runtime_bootstrap_from_dialog(d, engine_id=eid),
                            ),
                        )

                    hdr_py = py_exe if (py_exe and not rt_miss.get("venv_missing")) else f"尚未安装项目隔离 venv（回退: {raw_rep.get('effective_python') or '系统 Python'}）"
                    show_text_viewer_dialog(
                        self.root,
                        f"{adapter.display_name} 硬件与工具链体检报告 (Doctor)",
                        f"解释器：{hdr_py} | 耗时 {elapsed:.1f}s",
                        self.accent_blue,
                        body,
                        size=(840, 600),
                        extra_buttons=extra_btns,
                        render_markdown=True,
                    )

                self._enqueue_ui(_finish)
            except Exception as err:
                import traceback as _tb_mod

                err_tb = _tb_mod.format_exc()

                def _on_exc():
                    self._diag_busy = False
                    close_busy()
                    log_app_event("ERROR", f"硬件诊断异常: {err}\n{err_tb}")
                    show_error_report_dialog(
                        self.root,
                        "硬件诊断异常",
                        f"运行硬件诊断时捕获异常：{err}",
                        err_tb,
                        on_export_bundle=lambda **kw: self.export_diagnostic_bundle_ui(**kw),
                    )

                self._enqueue_ui(_on_exc)

        threading.Thread(target=_worker, daemon=True).start()
        return True, ""

    def refresh_model_scan_summary(self):
        """同步刷新当前激活引擎的底模槽位状态提示（不触发磁盘扫描，不清空已有路径）。"""
        adapter = self._get_active_adapter()
        slots = adapter.get_model_slots()
        req_pairs = [(s, self.get_model_slot_var(s.config_key, create=True)) for s in slots if s.required]
        req_total = len(req_pairs)
        ready_cnt = sum(1 for _s, v in req_pairs if v.get().strip())
        if hasattr(self, "var_model_scan_stat"):
            if ready_cnt == req_total and req_total > 0:
                self.var_model_scan_stat.set(f"✅ 已配置 {adapter.display_name} 全 {req_total} 项必选底模路径")
            else:
                missing_labels = [s.slot_key for s, v in req_pairs if not v.get().strip()]
                self.var_model_scan_stat.set(
                    f"⚠️ 当前命中 {ready_cnt}/{req_total} 个必选底模（缺失: {', '.join(missing_labels)}），可点击【🔍 自动扫描底模】或【⬇️ 拉取缺失底模】。"
                )
        if hasattr(self, "refresh_onboarding_checklist"):
            self.refresh_onboarding_checklist()

    def auto_scan_models(self, silent: bool = True, prune_missing: bool = True):
        """按当前激活引擎模型槽位与家族目录检索本地 ComfyUI / models 底座权重；prune_missing=True 时失效路径自动清空重探。"""
        adapter = self._get_active_adapter()
        slots = adapter.get_model_slots()
        slot_pairs = [(s, self.get_model_slot_var(s.config_key, create=True)) for s in slots]

        if prune_missing:
            for _s, var in slot_pairs:
                val = var.get().strip()
                if val and not Path(val).is_file():
                    var.set("")

        cur_comfy = self.var_comfy_dir.get().strip()
        if prune_missing and cur_comfy and not os.path.exists(cur_comfy):
            self.var_comfy_dir.set("")
            cur_comfy = ""

        req_pairs = [(s, v) for s, v in slot_pairs if s.required]
        all_req_ready = bool(req_pairs) and all(bool(v.get().strip() and Path(v.get().strip()).is_file()) for _s, v in req_pairs)
        if silent and all_req_ready and cur_comfy:
            self.var_model_scan_stat.set(f"✅ 已锁定 {adapter.display_name} 必选底模（极速复检通过）")
            return

        self.var_model_scan_stat.set(f"⏳ 正在后台检索 {adapter.display_name} 本地 ComfyUI / models 底模...")

        def _scan_worker():
            try:
                resolved_comfy = cur_comfy or discover_default_comfy_models("")
                prefer_bf16 = (self.var_base_precision.get() or "").lower() in ("compute", "fp8_compute")
                found = probe_models_for_family(
                    adapter.model_family,
                    resolved_comfy or "",
                    prefer_bf16=prefer_bf16,
                    project_root=PROJECT_ROOT,
                )

                def _apply_found():
                    cur_ad = self._get_active_adapter()
                    if cur_ad.model_family != adapter.model_family:
                        return
                    if resolved_comfy and not self.var_comfy_dir.get().strip():
                        self.var_comfy_dir.set(resolved_comfy)
                    for s, var in slot_pairs:
                        hit = found.get(s.slot_key)
                        if hit and not var.get().strip():
                            var.set(str(hit))

                    req_total = len(req_pairs)
                    ready_cnt = sum(1 for _s, v in req_pairs if v.get().strip())
                    missing_labels = [s.slot_key for s, v in req_pairs if not v.get().strip()]
                    warn_list = found.get("warnings") or []
                    warn_hint = f" | ⚠️ {warn_list[0]}" if warn_list else ""
                    if ready_cnt == req_total and req_total > 0:
                        self.var_model_scan_stat.set(f"✅ 扫描完成：{adapter.display_name} 全 {req_total} 项必选底模已全部锁定！{warn_hint}")
                    else:
                        self.var_model_scan_stat.set(
                            f"⚠️ 仅命中 {ready_cnt}/{req_total} 个必选底模（缺失: {', '.join(missing_labels)}），"
                            f"可点击下方浏览手动指定或点【⬇️ 拉取缺失底模】。{warn_hint}"
                        )
                    if not silent:
                        summary_lines = [f"扫描状态 ({ready_cnt}/{req_total} 必选就绪):"]
                        for s, var in slot_pairs:
                            summary_lines.append(f"• {s.label}: {var.get().strip() or '未找到'}")
                        if warn_list:
                            summary_lines.extend(["", "⚠️ 注意事项:"] + [f"• {w_item}" for w_item in warn_list])
                        messagebox.showinfo(f"{adapter.display_name} 底模扫描结果", "\n".join(summary_lines))
                    if hasattr(self, "refresh_onboarding_checklist"):
                        self.refresh_onboarding_checklist()

                self._enqueue_ui(_apply_found)
            except Exception as err:
                self._enqueue_ui(lambda e=err: self.var_model_scan_stat.set(f"⚠️ 自动扫描异常: {e}"))

        threading.Thread(target=_scan_worker, daemon=True).start()

    def update_output_preview(self):
        name = self.var_lora_name.get().strip() or "my_lora"
        out_root = self.var_output_dir.get().strip() or str((PROJECT_ROOT / "output").resolve())
        dest_dir = Path(out_root) / name
        eng_id = getattr(self._get_active_adapter(), "engine_id", "kohaku")
        out_file = (name + ".safetensors") if eng_id == "fizgig" else (name + "-comfy.safetensors")
        self.var_output_preview.set(f"最终归档输出位置：{dest_dir / out_file}")

    def open_lora_output_folder(self):
        name = self.var_lora_name.get().strip() or "my_lora"
        out_root = self.var_output_dir.get().strip() or str((PROJECT_ROOT / "output").resolve())
        target = Path(out_root) / name
        has_weights = target.is_dir() and any(
            f.is_file() and f.stat().st_size > 0 for f in target.rglob("*.safetensors")
        )
        if not has_weights:
            cloud_cache = PROJECT_ROOT / "workspace" / "kaggle_outputs" / name
            if cloud_cache.is_dir() and any(
                f.is_file() and f.stat().st_size > 0 and f.suffix.lower() in (".safetensors", ".zip")
                for f in cloud_cache.rglob("*")
            ):
                try:
                    res = extract_kaggle_outputs_from_dir(
                        cloud_cache,
                        lora_name=name,
                        output_dir=out_root,
                        comfy_models_dir=self.var_comfy_dir.get().strip(),
                        copy_to_comfy=bool(self.var_copy_comfy.get()),
                        on_log=lambda txt: self.monitor.log(txt),
                    )
                    if res.get("ok"):
                        self.monitor.log(f"[输出自愈] 已将未归档云端成品自动解压整理至：{res['output_dir']}\n")
                except Exception:
                    pass
        try:
            open_in_explorer(str(target if target.exists() else Path(out_root)))
        except Exception as err:
            messagebox.showerror("打开失败", str(err))

    def clean_workspace_caches_ui(self):
        """一键安全清理 workspace/ 过期中转与 output/ 空目录（自动抢救未归档云端成品，严格保护 models/ 硬链接）。"""
        if self.is_training:
            messagebox.showwarning("训练进行中", "当前本地训练正在运行，为防止误删活跃中转缓存，请等待训练结束或先暂停后再执行清理。")
            return
        out_root = self.var_output_dir.get().strip() or str((PROJECT_ROOT / "output").resolve())
        try:
            res = cleanup_workspace_staging(PROJECT_ROOT, output_dir=out_root)
            rescued = res.get("rescued_loras", [])
            removed = res.get("removed_items", [])
            freed_mb = res.get("freed_mb", 0.0)
            self.monitor.log(
                f"\n🧹 [工作区清理完成] 共释放 {freed_mb:.2f} MB | 自动抢救归档: {len(rescued)} 项 | 清理条目: {len(removed)} 项\n"
            )
            for item in removed:
                self.monitor.log(f"  • {item}\n")
            rescue_note = f"\n自动抢救归档云端成品：{', '.join(rescued)}" if rescued else ""
            if not removed and not rescued:
                messagebox.showinfo("工作区已很整洁", "未发现需要清理的过期中转残余或空输出目录（workspace/models 硬链接与成品库均受保护）。")
            else:
                messagebox.showinfo(
                    "🧹 临时工作区清理完成",
                    f"共释放磁盘空间：约 {freed_mb:.2f} MB{rescue_note}\n"
                    f"已清理条目数：{len(removed)} 项（详情见右侧日志；workspace/models 硬链接与已有成品未受影响）。",
                )
        except Exception as err:
            messagebox.showerror("清理失败", f"清理临时工作区时发生异常：\n{err}")

    # ==================== 图集目录、多子集管理、健康体检与续炼状态 ====================
    def browse_data_dir(self):
        d = filedialog.askdirectory(title="选择训练图集目录（含图片与同名 .txt 标注）")
        if d:
            self.var_data_dir.set(d)
            self.update_dataset_stats()
            self.recalculate_math()

    def browse_comfy_dir(self):
        d = filedialog.askdirectory(title="选择 ComfyUI 根目录或 models 文件夹")
        if d:
            self.var_comfy_dir.set(d)
            self.auto_scan_models(silent=True)

    def browse_output_dir(self):
        d = filedialog.askdirectory(title="选择 LoRA 成果输出归档根目录")
        if d:
            self.var_output_dir.set(d)
            self.update_output_preview()

    def update_dataset_stats(self):
        cnt = count_images_in_dir(self.var_data_dir.get().strip())
        self.var_dataset_stat.set(f"当前有效图片数: {cnt} 张（目录: {self.var_data_dir.get().strip()}）")
        self.update_quick_status_summary()

    def update_quick_status_summary(self):
        """同步更新 Tab 1 快速状态条文本（数据集模式/总图数 + 续炼模式）。"""
        mode_labels = {"fresh": "全新训练", "resume": "断点续炼", "init_from": "继承权重再微调"}
        mode_txt = mode_labels.get((self.var_train_mode.get() or "fresh").strip(), "全新训练")
        if self.var_multi_subset.get():
            enabled_subs = [s for s in self.subsets if s.get("enabled", True)]
            total_imgs = sum(count_images_in_dir(s.get("path", "")) for s in enabled_subs)
            data_txt = f"[多子集] 启用 {len(enabled_subs)} 个 / 共 {total_imgs} 张"
        else:
            cnt = count_images_in_dir(self.var_data_dir.get().strip())
            data_txt = f"[单目录] {cnt} 张图片"
        self.var_quick_status_summary.set(f"📂 当前图集: {data_txt}  |  模式: {mode_txt}")
        self.refresh_cloud_sync_summary()
        if hasattr(self, "refresh_onboarding_checklist"):
            self.refresh_onboarding_checklist()

    def _apply_subset_panel_visibility(self):
        if not hasattr(self, "single_data_frame") or not hasattr(self, "multi_data_frame"):
            return
        if self.var_multi_subset.get():
            self.single_data_frame.pack_forget()
            self.multi_data_frame.pack(fill=tk.X, pady=(2, 0), before=self.output_dirs_anchor)
        else:
            self.multi_data_frame.pack_forget()
            self.single_data_frame.pack(fill=tk.X, pady=(2, 0), before=self.output_dirs_anchor)
        ds_scroll = getattr(self, "tab_scroll_map", {}).get("dataset")
        if ds_scroll is None and hasattr(self, "tab_scrolls") and "dataset" in getattr(self, "tab_index_map", {}):
            ds_scroll = self.tab_scrolls[self.tab_index_map["dataset"]]
        if ds_scroll is not None:
            self._schedule_scroll_refresh(ds_scroll)

    def toggle_multi_subset_mode(self):
        self._apply_subset_panel_visibility()
        self.refresh_subset_tree()
        self.recalculate_math()
        self.update_quick_status_summary()

    def refresh_subset_tree(self):
        if not hasattr(self, "subset_tree"):
            return
        for iid in self.subset_tree.get_children():
            self.subset_tree.delete(iid)
        for idx, sub in enumerate(self.subsets):
            cnt = count_images_in_dir(sub.get("path", ""))
            en_flag = "✅" if sub.get("enabled", True) else "⏸️"
            lw_txt = f"{float(sub.get('loss_weight', 1.0) or 1.0):.2f}".rstrip("0").rstrip(".") or "1"
            self.subset_tree.insert(
                "", tk.END, iid=str(idx),
                values=(
                    en_flag,
                    sub.get("name", f"subset_{idx+1}"),
                    cnt,
                    sub.get("repeats", 1),
                    lw_txt,
                    sub.get("trigger", ""),
                    sub.get("path", ""),
                ),
            )
        self.update_quick_status_summary()
        if hasattr(self, "_schedule_dirty_check") and not getattr(self, "_suppress_var_traces", False):
            self._schedule_dirty_check()

    def _open_subset_editor_dialog(self, index=None):
        """打开暗色子集编辑弹窗（支持新增与编辑）。"""
        is_new = index is None
        existing = self.subsets[index] if not is_new else {
            "name": f"subset_{len(self.subsets) + 1}",
            "path": "",
            "repeats": 4,
            "loss_weight": 1.0,
            "trigger": "",
            "enabled": True,
        }

        dlg = tk.Toplevel(self.root)
        dlg.title("添加训练子集" if is_new else f"编辑子集：{existing.get('name', '')}")
        dlg.configure(bg=self.card_bg)
        dlg.transient(self.root)
        dlg.grab_set()
        icon_path = PROJECT_ROOT / "assets" / "moss_trainer.ico"
        if icon_path.exists():
            try:
                dlg.iconbitmap(str(icon_path))
            except Exception:
                pass
        apply_windows_dark_titlebar(dlg)

        v_name = tk.StringVar(value=str(existing.get("name", "")))
        v_path = tk.StringVar(value=str(existing.get("path", "")))
        v_rep = tk.StringVar(value=str(existing.get("repeats", 4)))
        v_lw = tk.StringVar(value=str(existing.get("loss_weight", 1.0)))
        v_trig = tk.StringVar(value=str(existing.get("trigger", "")))
        v_en = tk.BooleanVar(value=bool(existing.get("enabled", True)))

        outer = tk.Frame(dlg, bg=self.card_bg, padx=14, pady=12)
        outer.pack(fill=tk.BOTH, expand=True)

        btn_row = tk.Frame(outer, bg=self.card_bg)
        btn_row.pack(side=tk.BOTTOM, fill=tk.X, pady=(10, 0))

        body = tk.Frame(outer, bg=self.card_bg)
        body.pack(fill=tk.BOTH, expand=True)
        body.columnconfigure(1, weight=1)

        tk.Label(body, text="子集名称 (英文/数字):", bg=self.card_bg, fg=self.text_main, font=(self.font_family, 9)).grid(row=0, column=0, sticky="w", pady=4)
        tk.Entry(body, textvariable=v_name, bg=self.input_bg, fg=self.text_main, insertbackground=self.text_main, relief=tk.FLAT).grid(row=0, column=1, columnspan=2, sticky="ew", padx=(8, 0), pady=4)

        tk.Label(body, text="本地图集路径:", bg=self.card_bg, fg=self.text_main, font=(self.font_family, 9)).grid(row=1, column=0, sticky="w", pady=4)
        tk.Entry(body, textvariable=v_path, bg=self.input_bg, fg=self.text_main, insertbackground=self.text_main, relief=tk.FLAT, font=("Consolas", 8)).grid(row=1, column=1, sticky="ew", padx=(8, 4), pady=4)
        FlatButton(
            body, text="浏览...", bg=self.accent_blue, fg=self.on_accent, font=(self.font_family, 8, "bold"), padx=10, pady=2,
            command=lambda: v_path.set(filedialog.askdirectory(title="选择子集图片文件夹") or v_path.get()),
        ).grid(row=1, column=2, pady=4)

        tk.Label(body, text="独立重复次数 (Repeats):", bg=self.card_bg, fg=self.text_main, font=(self.font_family, 9)).grid(row=2, column=0, sticky="w", pady=4)
        tk.Entry(body, textvariable=v_rep, bg=self.input_bg, fg=self.text_main, insertbackground=self.text_main, relief=tk.FLAT, width=10).grid(row=2, column=1, sticky="w", padx=(8, 0), pady=4)

        tk.Label(body, text="Loss 梯度权重 (1.0=标准, 0.3=降权正则):", bg=self.card_bg, fg=self.text_main, font=(self.font_family, 9)).grid(row=3, column=0, sticky="w", pady=4)
        tk.Entry(body, textvariable=v_lw, bg=self.input_bg, fg=self.text_main, insertbackground=self.text_main, relief=tk.FLAT, width=10).grid(row=3, column=1, sticky="w", padx=(8, 0), pady=4)

        tk.Label(body, text="专属触发词 (可选前置):", bg=self.card_bg, fg=self.text_main, font=(self.font_family, 9)).grid(row=4, column=0, sticky="w", pady=4)
        tk.Entry(body, textvariable=v_trig, bg=self.input_bg, fg=self.text_main, insertbackground=self.text_main, relief=tk.FLAT).grid(row=4, column=1, columnspan=2, sticky="ew", padx=(8, 0), pady=4)

        ToggleButton(
            body, variable=v_en,
            text_on="已启用此子集参与训练", text_off="此子集已暂停（不参与训练）",
            on_bg=self.accent_green, off_fg=self.accent_green, font_size=9,
        ).grid(row=5, column=0, columnspan=2, sticky="w", pady=6)

        def _save():
            try:
                rep_val = max(1, int(v_rep.get().strip()))
                lw_val = round(float(v_lw.get().strip() or "1.0"), 3)
                if not (0.05 <= lw_val <= 5.0):
                    raise ValueError("loss_weight out of range")
            except Exception:
                messagebox.showerror("格式错误", "Repeats 需为 >=1 的整数，Loss 权重需在 [0.05, 5.0] 之间", parent=dlg)
                return
            entry = {
                "name": v_name.get().strip() or f"subset_{len(self.subsets)+1}",
                "path": v_path.get().strip(),
                "repeats": rep_val,
                "loss_weight": lw_val,
                "trigger": v_trig.get().strip(),
                "enabled": bool(v_en.get()),
            }
            if is_new:
                self.subsets.append(entry)
            else:
                self.subsets[index] = entry
            self.refresh_subset_tree()
            self.recalculate_math()
            self.save_local_config()
            dlg.destroy()

        FlatButton(btn_row, text="保存子集", bg=self.accent_green, fg=self.on_accent, font=(self.font_family, 9, "bold"), padx=14, pady=4, command=_save).pack(side=tk.RIGHT, padx=(8, 0))
        FlatButton(btn_row, text="取消", bg=self.input_bg, fg=self.text_sub, padx=14, pady=4, command=dlg.destroy).pack(side=tk.RIGHT)

        try:
            dlg.update_idletasks()
            req_w = max(560, dlg.winfo_reqwidth() + 24, btn_row.winfo_reqwidth() + 40)
            req_h = max(320, dlg.winfo_reqheight() + 20)
            dlg.minsize(req_w, req_h)
            dlg.geometry(f"{req_w}x{req_h}")
        except Exception:
            dlg.geometry("560x325")

    def add_subset_dialog(self):
        self._open_subset_editor_dialog(index=None)

    def edit_selected_subset(self):
        sel = self.subset_tree.selection() if hasattr(self, "subset_tree") else ()
        if not sel:
            messagebox.showinfo("提示", "请先在子集列表中选中一行（或双击对应行）再编辑。")
            return
        self._open_subset_editor_dialog(index=int(sel[0]))

    def remove_selected_subset(self):
        sel = self.subset_tree.selection() if hasattr(self, "subset_tree") else ()
        if not sel:
            messagebox.showinfo("提示", "请先在子集列表中选中要删除的行。")
            return
        if len(self.subsets) <= 1:
            messagebox.showwarning("无法清空", "多子集模式下至少需保留 1 个子集。")
            return
        idx = int(sel[0])
        self.subsets.pop(idx)
        self.refresh_subset_tree()
        self.recalculate_math()
        self.save_local_config()

    def auto_balance_subset_repeats(self):
        """按最大曝光目标自动拉平各个启用子集的 Repeats（防小样本被大子集淹没）。"""
        valid = []
        for idx, sub in enumerate(self.subsets):
            if sub.get("enabled", True):
                cnt = count_images_in_dir(sub.get("path", ""))
                if cnt > 0:
                    valid.append((idx, sub, cnt))
        if not valid:
            messagebox.showwarning("无有效图片", "已启用的子集目录中均未检测到图片，无法配平。")
            return

        target_exp = max(max(cnt * max(1, int(sub.get("repeats", 1))) for _, sub, cnt in valid), max(cnt for _, _, cnt in valid) * 4)
        summary_lines = [f"目标单轮均衡曝光基准：每子集约 {target_exp} 次/Epoch\n"]
        for idx, sub, cnt in valid:
            old_r = int(sub.get("repeats", 1))
            new_r = max(1, round(target_exp / cnt))
            self.subsets[idx]["repeats"] = new_r
            summary_lines.append(f"• {sub.get('name', idx)}: {cnt} 图 × {old_r} → {new_r} (单轮 {cnt * new_r} 次)")

        self.refresh_subset_tree()
        self.recalculate_math()
        self.save_local_config()
        messagebox.showinfo("⚖️ 配平完成", "\n".join(summary_lines))

    def run_dataset_health_audit(self):
        """后台运行图集健康体检（按激活引擎分流 Kohaku Token-Packing 或 Anima/Fizgig 口径）并弹出报告。"""
        adapter = self._get_active_adapter()
        if self.var_multi_subset.get():
            targets = [
                {
                    "name": s.get("name", "subset"),
                    "path": s.get("path", ""),
                    "trigger": s.get("trigger", ""),
                    "enabled": s.get("enabled", True),
                }
                for s in self.subsets
            ]
        else:
            targets = [{
                "name": self.var_lora_name.get().strip() or "main_dataset",
                "path": self.var_data_dir.get().strip(),
                "trigger": self.var_trigger.get().strip(),
                "enabled": True,
            }]

        max_tokens = resolve_max_tokens_budget(self.var_vram_preset.get(), self.detected_vram_gb)
        try:
            res_px = int(self.var_resolution.get())
        except Exception:
            res_px = 1024

        self.monitor.log(f"\n[图集体检:{adapter.engine_id}] 正在扫描 {len(targets)} 个目标目录（分辨率 {res_px}px）...\n")

        def _worker():
            try:
                if adapter.engine_id == "fizgig":
                    import tempfile as _tmpmod
                    import train_fizgig_local

                    valid_targets = [t for t in targets if t.get("enabled", True) and str(t.get("path", "")).strip()]
                    if not valid_targets:
                        res = {
                            "level": "error",
                            "total_images": 0,
                            "total_captions": 0,
                            "report_text": "❌ 未填写有效图集目录，请先选择包含图片与标注的文件夹。",
                        }
                    else:
                        with _tmpmod.TemporaryDirectory() as td:
                            td_p = Path(td)
                            staged = train_fizgig_local.stage_fizgig_dataset(
                                [{"name": t["name"], "path": t["path"], "repeats": 1} for t in valid_targets],
                                td_p / "stage",
                                td_p / "cache",
                                trigger_word=self.var_trigger.get().strip(),
                            )
                            audit = train_fizgig_local.audit_fizgig_dataset(staged, family=adapter.model_family)
                        tot_imgs = int(audit.get("total_images", 0))
                        tot_caps = max(0, tot_imgs - int(audit.get("missing_captions", 0)))
                        warns = audit.get("warnings") or []
                        level = "warn" if warns else "ok"
                        if adapter.model_family == "krea2":
                            metric_line = (
                                f"- **MD5 完全重复图**: `{audit.get('duplicate_images', 0)}`  |  "
                                f"**标签堆砌预警**: `{audit.get('tag_heavy_captions', 0)}`  |  "
                                f"**否定词预警**: `{audit.get('negation_captions', 0)}`  |  "
                                f"**超长标注 (>450词)**: `{audit.get('overlong_captions', 0)}`"
                            )
                            ok_line = "- ✅ 未发现缺标、重复图或 Krea 2 自然语言规范冲突，可直接开炼！"
                        else:
                            metric_line = (
                                f"- **MD5 完全重复图**: `{audit.get('duplicate_images', 0)}`  |  "
                                f"**含大量下划线 tag**: `{audit.get('underscore_heavy_captions', 0)}`  |  "
                                f"**超长标注 (>350词)**: `{audit.get('overlong_captions', 0)}`"
                            )
                            ok_line = "- ✅ 未发现缺标、重复图或 Anima 空格分词规范冲突，可直接开炼！"
                        rep_lines = [
                            f"# {adapter.display_name} 图集健康体检报告",
                            f"- **扫描目录数**: `{len(valid_targets)}`  |  **总图片数**: `{tot_imgs}`  |  **有效标注数**: `{tot_caps}`",
                            metric_line,
                            "",
                            "## 优化与风控建议",
                        ]
                        if warns:
                            rep_lines.extend(f"- ⚠️ {w}" for w in warns)
                        else:
                            rep_lines.append(ok_line)
                        res = {
                            "level": level,
                            "total_images": tot_imgs,
                            "total_captions": tot_caps,
                            "report_text": "\n".join(rep_lines),
                        }
                else:
                    import train_local

                    res = train_local.audit_dataset_directories(targets, max_tokens=max_tokens, resolution=res_px)
                self._enqueue_ui(lambda r=res: self._on_audit_finished(r))
            except Exception as err:
                self._enqueue_ui(lambda e=err: messagebox.showerror("图集体检失败", str(e)))

        threading.Thread(target=_worker, daemon=True).start()

    def _on_audit_finished(self, result: dict):
        level = result.get("level", "ok")
        total_imgs = result.get("total_images", 0)
        total_caps = result.get("total_captions", 0)
        report_text = result.get("report_text", "")

        color_map = {"ok": self.accent_green, "warn": self.accent_yellow, "error": self.accent_red}
        header_map = {
            "ok": f"✅ 体检通过：共 {total_imgs} 张图 / {total_caps} 份有效标注，零风险",
            "warn": f"⚠️ 发现潜在优化项（共 {total_imgs} 张图 / {total_caps} 份标注），请核对下方明细",
            "error": "❌ 体检阻断：目录无效或未发现图片，请检查路径配置",
        }
        self.monitor.log(f"[图集体检完成] 状态={level} | 有效图={total_imgs} | 标注={total_caps}\n")
        show_text_viewer_dialog(
            self.root,
            "📊 训练图集健康体检报告",
            header_map.get(level, "图集体检结果"),
            color_map.get(level, self.accent_blue),
            report_text,
            size=(760, 520),
            render_markdown=True,
        )

    def browse_existing_lora_file(self):
        p = filedialog.askopenfilename(
            title="选择已有 LoRA 权重 (.safetensors) 以继承/续炼",
            filetypes=[("Safetensors 模型", "*.safetensors"), ("所有文件", "*.*")],
        )
        if p:
            self.var_resume_path.set(p)
            if self.var_train_mode.get() == "fresh":
                self.var_train_mode.set("init_from")
            self.refresh_resume_status()

    def browse_resume_ckpt_dir(self):
        d = filedialog.askdirectory(title="选择包含 state.json 与 trainable.safetensors 的断点目录")
        if d:
            self.var_resume_path.set(d)
            self.var_train_mode.set("resume")
            self.refresh_resume_status()

    def refresh_resume_status(self, auto_align_arch: bool = True):
        """检测断点目录或 .safetensors 权重规格，并在 resume/init_from 下按需自动对齐算法/Rank/LoKr。"""
        mode = (self.var_train_mode.get() or "fresh").strip()
        manual_path = self.var_resume_path.get().strip()
        lora_name = self.var_lora_name.get().strip() or "my_moss_lora"

        if mode == "fresh":
            self.var_resume_status.set("🆕 当前处于【全新从头训练】模式，将忽略历史检查点并生成全新权重。")
            self.update_quick_status_summary()
            return

        try:
            adapter = self._get_active_adapter()
            if adapter.engine_id == "fizgig":
                import train_fizgig_local

                slug = train_fizgig_local.safe_run_slug(lora_name)
                run_dir = PROJECT_ROOT / "workspace" / "fizgig_runs" / slug
                if manual_path and Path(manual_path).is_file() and manual_path.lower().endswith(".safetensors"):
                    self.var_resume_status.set(
                        f"📦 已选中初始权重: {Path(manual_path).name}\n将作为 {adapter.display_name} 初始 LoRA 权重继续微调。"
                    )
                else:
                    states = train_fizgig_local.list_fizgig_states(run_dir, lora_name, manual_path)
                    if states:
                        ep_num, st_dir = states[-1]
                        self.var_resume_status.set(f"⏩ 已发现 {adapter.display_name} 最新断点: Epoch {ep_num} ({st_dir.name})")
                    elif manual_path:
                        self.var_resume_status.set(f"⚠️ 指定路径未检测到 Fizgig 有效断点目录 (需含 training_state.json): {manual_path}")
                    else:
                        self.var_resume_status.set(f"⚠️ 未在 workspace/fizgig_runs/{slug}/output/ 找到历史断点，请先训练或手动指定断点目录。")
                self.update_quick_status_summary()
                return

            import train_local

            trainer_dir = PROJECT_ROOT / "KohakuMossTrainer"
            inspect_target = None
            status_prefix = ""

            if manual_path and Path(manual_path).is_file() and manual_path.lower().endswith(".safetensors"):
                inspect_target = Path(manual_path)
                status_prefix = f"📦 已选中权重文件: {inspect_target.name}"
            elif mode == "init_from" and not manual_path:
                out_root = self.var_output_dir.get().strip() or str((PROJECT_ROOT / "output").resolve())
                cand_roots = [Path(out_root) / lora_name, PROJECT_ROOT / "workspace" / "kaggle_outputs" / lora_name]
                found_sfs = []
                for cr in cand_roots:
                    if cr.is_dir():
                        found_sfs.extend(
                            f for f in cr.rglob("*.safetensors")
                            if f.is_file()
                            and f.stat().st_size > 0
                            and "moss_image" not in f.name.lower()
                            and "qwen" not in f.name.lower()
                            and "flux2" not in f.name.lower()
                        )
                if found_sfs:
                    def _sf_rank(p: Path):
                        ln = p.name.lower()
                        prio = 2 if ln.endswith("-trainable.safetensors") else (1 if "-comfy" in ln else 0)
                        return (prio, p.stat().st_mtime)

                    found_sfs.sort(key=_sf_rank)
                    inspect_target = found_sfs[-1]
                    status_prefix = f"📦 已自动匹配成品权重: {inspect_target.name}"
                else:
                    status_prefix = f"⚠️ 未在 output/{lora_name} 找到已有 .safetensors 权重，请先训练或手动选择文件"
            else:
                ckpts = train_local.list_lora_checkpoints(trainer_dir, lora_name, manual_path)
                if ckpts:
                    step_num, ckpt_dir = ckpts[-1]
                    inspect_target = ckpt_dir / "trainable.safetensors"
                    status_prefix = f"⏩ 已发现最新断点: step_{step_num} ({ckpt_dir.name})"
                elif manual_path:
                    status_prefix = f"⚠️ 指定路径未检测到有效断点/权重: {manual_path}"
                else:
                    status_prefix = f"⚠️ 未在 runs/moss/{lora_name}/checkpoints/ 或云端回传目录找到断点，请手动选择文件或目录"

            if inspect_target and inspect_target.is_file():
                info = train_local.inspect_safetensors_lora(inspect_target)
                if auto_align_arch:
                    if info.get("rank"):
                        self.var_rank.set(str(info["rank"]))
                    if info.get("alpha") is not None:
                        self.var_alpha.set(str(info["alpha"]))
                    if info.get("algo"):
                        self.var_algo.set(info["algo"])
                    self.var_dora.set(bool(info.get("dora", False)))
                    if info.get("preset"):
                        self.var_target_preset.set(info["preset"])
                    if info.get("train_norms") is not None:
                        self.var_train_norms.set(bool(info["train_norms"]))
                    if info.get("lokr_factor") is not None:
                        self.var_lokr_factor.set(str(info["lokr_factor"]))
                    if info.get("lokr_full_matrix") is not None:
                        self.var_lokr_full_matrix.set(bool(info["lokr_full_matrix"]))
                    if info.get("lokr_decompose_both") is not None:
                        self.var_lokr_decompose_both.set(bool(info["lokr_decompose_both"]))
                    self.on_dynamic_controls_changed()
                align_tag = "✅ 已自动对齐规格" if auto_align_arch else "🔎 检测到权重规格"
                self.var_resume_status.set(
                    f"{status_prefix}\n{align_tag}: Algo={info.get('algo')} | "
                    f"Rank={info.get('rank')} | Alpha={info.get('alpha')} | "
                    f"DoRA={info.get('dora')} | Preset={info.get('preset') or '默认'}"
                )
            else:
                self.var_resume_status.set(status_prefix)
        except Exception as err:
            self.var_resume_status.set(f"⚠️ 断点检测异常: {err}")
        self.update_quick_status_summary()

    # ==================== 数学算力估算与步数自动对齐 ====================
    def _resolve_manual_img_override(self) -> int:
        raw = (self.var_manual_img_count.get() or "").strip()
        if not raw:
            return 0
        try:
            manual = int(float(raw))
        except Exception:
            return 0
        if manual <= 0:
            return 0
        if self.var_multi_subset.get():
            return 0
        local_cnt = count_images_in_dir(self.var_data_dir.get().strip())
        tc = (self.var_target_compute.get() or "local").strip().lower()
        if (self._is_hf_cloud_source() and tc != "local") or local_cnt == 0:
            return manual
        return 0

    def _get_active_compute_meta(self, target_override: str = None) -> tuple:
        tc = (target_override or self.var_target_compute.get() or "local").strip().lower()
        eff_key, tok_budget, active_gpus, short_badge = resolve_compute_target_budget(
            tc, self.var_vram_preset.get(), self.detected_vram_gb
        )
        return tc, eff_key, tok_budget, active_gpus, short_badge

    def _compute_math_summary(self, target_override: str = None):
        _tc, _eff_key, tok_budget, active_gpus, _badge = self._get_active_compute_meta(target_override)
        multi = bool(self.var_multi_subset.get())
        rep = max(1, int(self.var_repeats.get() or 1))
        ep = max(1, int(self.var_epochs.get() or 1))
        grad_acc = max(1, int(float(self.var_grad_acc.get() or 1)))
        mu = float(self.var_timestep_mu.get() or 0.0)
        est = self._get_active_adapter().estimate_exposure_and_steps(
            multi_subset=multi,
            subsets=self.subsets,
            data_dir=self.var_data_dir.get().strip(),
            repeats=rep,
            epochs=ep,
            vram_preset=self.var_vram_preset.get(),
            detected_vram_gb=self.detected_vram_gb,
            resolution=int(self.var_resolution.get() or 1024),
            grad_acc=grad_acc,
            timestep_mu=mu,
            active_gpus=active_gpus,
            max_tokens_override=tok_budget,
            img_count_override=self._resolve_manual_img_override(),
            algo=self.var_algo.get(),
        )
        return (
            bool(est.get("is_multi", multi)),
            int(est.get("img_count", 0)),
            int(est.get("factor", rep)),
            int(est.get("epochs", ep)),
            int(est.get("total_exposures", 0)),
            int(est.get("recommended_steps", 1)),
            int(est.get("eff_batch", max(1, grad_acc))),
            int(est.get("imgs_per_pack", 1)),
            int(est.get("grad_acc", grad_acc)),
            float(est.get("timestep_mu", mu)),
            int(est.get("divisor", max(1, grad_acc))),
        )

    def _apply_target_save_and_ema(self, target_compute: str, preset_id: str = None) -> list:
        """按目标算力与推荐步数同步存档间隔与短步数 EMA；Fizgig 引擎使用 Epoch 存盘跳过 Kohaku 步级覆盖。"""
        adapter = self._get_active_adapter()
        if adapter.engine_id == "fizgig":
            return []
        notes = []
        if target_compute != "local":
            try:
                cur_steps = int(float(self.var_steps.get() or 0))
            except Exception:
                cur_steps = 0
            save_ev, ema_adj, ema_note = recommend_save_every_and_ema(cur_steps, self.var_ema.get())
            self.var_save_every.set(save_ev)
            self.var_ema.set(ema_adj)
            if ema_note:
                notes.append(ema_note)
            if cur_steps > 0 and save_ev != "100":
                notes.append(f"推荐步数 {cur_steps} 偏短，已自动将【每 N 步存盘】细化为 {save_ev} 步。")
        else:
            self.var_save_every.set("100")
            if preset_id:
                preset = self._get_active_adapter().get_preset_by_id(preset_id)
                base_ema = (preset or {}).get("values", {}).get("ema", ADVANCED_DEFAULTS["ema"])
                self.var_ema.set(str(base_ema))
        return notes

    def on_target_compute_changed(self, silent: bool = False, from_cloud_tab: bool = False):
        """在 Tab 1 切换目标算力（本机 / Kaggle双卡T4 / Kaggle单卡T4），同步 Tab 4、提示条及激活预设派生值。"""
        tc = (self.var_target_compute.get() or "local").strip().lower()
        if tc not in ("local", "kaggle_t4x2", "kaggle_t4x1"):
            tc = "local"
            self.var_target_compute.set(tc)

        if not from_cloud_tab:
            if tc == "kaggle_t4x2":
                self.var_kaggle_accelerator.set("NvidiaTeslaT4")
            elif tc == "kaggle_t4x1":
                self.var_kaggle_accelerator.set("default_gpu")

        banner = getattr(self, "cloud_hw_banner", None)
        hp_grid = getattr(self, "hp_grid", None)
        if banner is not None and hp_grid is not None:
            try:
                banner.pack_forget()
                if tc != "local":
                    banner.pack(fill=tk.X, pady=(0, 6), before=hp_grid)
            except Exception:
                pass

        active_pid = getattr(self, "_active_preset_id", None)
        if not silent and not from_cloud_tab and active_pid:
            vals, _notes = self._get_active_adapter().resolve_preset_for_target(active_pid, tc)
            if vals:
                if "grad_acc" in vals:
                    self.var_grad_acc.set(str(vals["grad_acc"]))
                if "lr" in vals:
                    self.var_lr.set(str(vals["lr"]))
                _, cur_img_cnt, *_ = self._compute_math_summary()
                if cur_img_cnt > 0:
                    self.align_steps_by_formula(silent=True)
                self._apply_target_save_and_ema(tc, preset_id=active_pid)
                self.monitor.log(
                    f"[目标算力切换] {tc} -> 已重新校准激活预设 [{active_pid}]："
                    f"GradAcc={self.var_grad_acc.get()}, LR={self.var_lr.get()}, "
                    f"Steps={self.var_steps.get()}, SaveEvery={self.var_save_every.get()}, EMA={self.var_ema.get()}\n"
                )

        self.on_dynamic_controls_changed()
        self.recalculate_math()
        self.refresh_cloud_sync_summary()
        train_scroll = getattr(self, "tab_scroll_map", {}).get("train")
        if train_scroll is None and hasattr(self, "tab_scrolls") and "train" in getattr(self, "tab_index_map", {}):
            train_scroll = self.tab_scrolls[self.tab_index_map["train"]]
        if train_scroll is not None:
            self._schedule_scroll_refresh(train_scroll)

    def on_cloud_accelerator_changed(self):
        """Tab 4 切换云端算力队列时，反向同步 Tab 1 目标算力与数学估算。"""
        acc = (self.var_kaggle_accelerator.get() or "NvidiaTeslaT4").strip()
        mapped = "kaggle_t4x2" if acc == "NvidiaTeslaT4" else "kaggle_t4x1"
        if self.var_target_compute.get() != mapped:
            self.var_target_compute.set(mapped)
        self.on_target_compute_changed(silent=True, from_cloud_tab=True)

    def recalculate_math(self):
        try:
            tc, _eff_key, tok_budget, active_gpus, short_badge = self._get_active_compute_meta()
            is_multi, img_count, factor, ep, total_exp, rec, eff_batch, imgs_per_pack, acc, mu, _ = self._compute_math_summary()
            tok_desc = f"{tok_budget}×{active_gpus}卡" if active_gpus > 1 else f"{tok_budget}"
            batch_expr = (
                f"{imgs_per_pack}图/卡 × {active_gpus}卡 × GradAcc {acc} = {eff_batch}张/步"
                if active_gpus > 1
                else f"{imgs_per_pack}图/包 × GradAcc {acc} = {eff_batch}张/步"
            )
            if mu <= -0.8:
                mu_hint = "宏观画风(高噪)"
            elif mu >= 0.3:
                mu_hint = "人脸服饰细节(低噪)"
            else:
                mu_hint = "通用均衡"

            manual_used = self._resolve_manual_img_override() > 0
            cnt_note = f"(预估{img_count}图)" if manual_used else f"{img_count}图"
            import math as _math
            raw_formula = _math.ceil(total_exp / max(1, eff_batch)) if total_exp > 0 else 1
            floor_tag = f" [含防欠拟合保底，原始公式 {raw_formula} 步]" if (img_count > 0 and rec > raw_formula) else ""
            if is_multi:
                enabled_cnt = sum(1 for s in self.subsets if s.get("enabled", True))
                base_msg = (
                    f"📊 [{short_badge} | MAX_TOKENS={tok_desc}] ({enabled_cnt}子集/{img_count}图) 单轮{factor}曝光 × {ep}Epochs = {total_exp}\n"
                    f"📦 单步等效 Batch = {batch_expr} → 建议 Max Steps ≈ {rec} 步{floor_tag} ({mu_hint})"
                )
            else:
                base_msg = (
                    f"📊 [{short_badge} | MAX_TOKENS={tok_desc}] {cnt_note} × {factor}Repeats × {ep}Epochs = {total_exp}次总曝光\n"
                    f"📦 单步等效 Batch = {batch_expr} → 建议 Max Steps ≈ {rec} 步{floor_tag} ({mu_hint})"
                )

            warn_color = self.accent_green
            try:
                cur_steps = int(float(self.var_steps.get().strip()))
            except Exception:
                cur_steps = 0

            if img_count > 0 and cur_steps > 0 and cur_steps >= max(rec * 1.8, rec + 80):
                ratio = cur_steps / max(1, rec)
                base_msg += f"\n⚠️ 当前 Max Steps ({cur_steps}) 约为该算力推荐值 ({rec}) 的 {ratio:.1f} 倍，建议点【📐 一键对齐推荐步数】防过拟合！"
                warn_color = self.accent_yellow
            elif tc == "kaggle_t4x2" and img_count > 0 and 0 < rec < 120:
                base_msg += f"\n⚠️ 双卡大 Batch 下推荐步数仅 {rec} 步(<120)，易更新不足，建议略提高 Epochs 使步数达到 150+ 步。"
                warn_color = self.accent_yellow

            self.var_math_info.set(base_msg)
            if hasattr(self, "lbl_math_info"):
                self.lbl_math_info.config(fg=warn_color)
        except Exception:
            self.var_math_info.set("📊 请填入有效正整数（Repeats / Epochs / GradAcc）以实时演算推荐步数。")
            if hasattr(self, "lbl_math_info"):
                try:
                    self.lbl_math_info.config(fg=self.accent_green)
                except Exception:
                    pass

    def preview_cli_command(self):
        """校验当前全部面板参数并弹窗预览对应的完整本地训练 CLI 启动命令（支持一键复制）。"""
        adapter = self._get_active_adapter()
        cleaned, err_msg = validate_engine_params(
            self._collect_raw_params(),
            model_family=adapter.model_family,
            engine_id=adapter.engine_id,
        )
        if err_msg:
            messagebox.showerror("参数格式错误", err_msg)
            return None

        mode_code = (self.var_train_mode.get() or "fresh").strip()
        subsets_manifest_path = None
        if self.var_multi_subset.get():
            safe_name = re.sub(r"[^a-zA-Z0-9_-]", "_", cleaned["lora_name"])
            subsets_manifest_path = (PROJECT_ROOT / "workspace" / f"{safe_name}_subsets.json").resolve()

        train_py = self.var_train_python.get().strip() or resolve_train_python(
            "",
            self.var_comfy_dir.get().strip(),
            engine_id=adapter.engine_id,
            engine_runtimes=getattr(self, "_engine_runtimes", None),
        )
        gpu_idx = self._extract_gpu_device_id(self.var_gpu_device.get())
        cmd = build_engine_train_command(
            cleaned,
            mode_code,
            subsets_manifest_path,
            train_python=train_py,
            gpu_device=gpu_idx,
            model_family=adapter.model_family,
            engine_id=adapter.engine_id,
        )
        formatted = (
            "# 单行直接复制运行命令：\n"
            f"{subprocess.list2cmdline(cmd)}\n\n"
            "# 逐参数拆解清单：\n"
            f'"{cmd[0]}" {cmd[1]} {cmd[2]}\n'
            + "\n".join(f"  {tok}" for tok in cmd[3:])
        )
        return show_text_viewer_dialog(
            self.root,
            "📋 等效 CLI 训练命令预览",
            f"任务 [{cleaned['lora_name']}] | 模式: {mode_code} | 共 {len(cmd)} 项参数片段",
            self.accent_green,
            formatted,
            size=(780, 520),
            copy_button=True,
            render_markdown=False,
        )

    def align_steps_by_formula(self, silent: bool = False):
        try:
            import math as _math
            _, img_count, _, _, total_exp, rec, eff_batch, _, _, _, _ = self._compute_math_summary()
            self.var_steps.set(str(rec))
            if not silent:
                raw_formula = _math.ceil(total_exp / max(1, eff_batch)) if total_exp > 0 else 1
                floor_note = (
                    f"\n（注：原始公式仅 {raw_formula} 步，已触发防欠拟合安全下限保底至 {rec} 步）"
                    if (img_count > 0 and rec > raw_formula)
                    else ""
                )
                messagebox.showinfo(
                    "📐 步数对齐成功",
                    f"总曝光 {total_exp} 次 ÷ 等效 Batch {eff_batch} 图/步\n"
                    f"已自动将【总步数 (Max Steps)】设为 {rec} 步。{floor_note}",
                )
        except Exception as err:
            if not silent:
                messagebox.showerror("计算失败", f"无法对齐步数，请检查数字格式：\n{err}")

    # ==================== 帮助/指南查看与一键环境诊断 ====================
    def open_project_file(self, rel_path: str):
        target = PROJECT_ROOT / rel_path
        if not target.exists():
            messagebox.showwarning("文件不存在", f"未在项目目录找到：{target}")
            return
        try:
            open_in_explorer(str(target), is_file_hint=True)
        except Exception as err:
            messagebox.showerror("打开失败", str(err))

    def open_doc_viewer(self, title: str, rel_path: str):
        doc_path = PROJECT_ROOT / rel_path
        if not doc_path.exists():
            messagebox.showwarning("文档未找到", f"未在本地目录发现文档：{doc_path}")
            return
        try:
            body = doc_path.read_text(encoding="utf-8", errors="ignore")
        except Exception as err:
            messagebox.showerror("读取失败", str(err))
            return
        show_text_viewer_dialog(
            self.root,
            f"📖 {title}",
            f"文件来源：{rel_path}",
            self.accent_blue,
            body,
            size=(820, 600),
            render_markdown=True,
        )

    def _build_engine_diagnostic_section(self, eng_id: str) -> str:
        """构建单一引擎的独立运行环境、源码完整度与适用底模就绪自检段落。"""
        eng = "fizgig" if str(eng_id or "").strip().lower() == "fizgig" else "kohaku"
        adapter = self._get_active_adapter()
        comfy_dir = self.var_comfy_dir.get().strip() if hasattr(self, "var_comfy_dir") else ""

        if eng == "kohaku":
            tdir = PROJECT_ROOT / "KohakuMossTrainer"
            eng_ready = is_trainer_ready(tdir)
            eng_title = "KohakuMossTrainer (MOSS-Image 5B)"
            eng_ver_txt = "✅ 引擎源码完整" if eng_ready else "❌ 引擎缺失（请到【📦 底模与框架】一键同步）"
            target_families = ("moss",)
        else:
            tdir = PROJECT_ROOT / "Fizgig"
            eng_ready = is_fizgig_ready(tdir)
            fver = get_local_fizgig_version(tdir) if eng_ready else ""
            eng_title = "Fizgig (Anima 2B / Krea 2 12.9B 全生态)"
            eng_ver_txt = f"✅ 引擎源码就绪 (v{fver or 'unknown'})" if eng_ready else "❌ 引擎缺失（可本地拷贝或 GitHub 拉取）"
            target_families = ("anima", "krea2")

        saved_py = ""
        if adapter.engine_id == eng and hasattr(self, "var_train_python"):
            saved_py = self.var_train_python.get().strip()
        py_exe = resolve_train_python(
            saved_py,
            comfy_dir,
            engine_id=eng,
            engine_runtimes=getattr(self, "_engine_runtimes", None),
        )
        if py_exe and Path(py_exe).is_file():
            info = probe_python_runtime(py_exe, source=f"{eng}自检", trainer_dir=tdir, engine_id=eng)
            py_summary = (
                f"{info.get('label', py_exe)}\n"
                f"  • 解释器路径: {py_exe}\n"
                f"  • Torch={info.get('torch_version') or '-'} (CUDA {info.get('torch_cuda') or 'None'}) | "
                f"Transformers={info.get('transformers_version') or '-'} | Triton={info.get('triton_version') or '-'}"
            )
            notes = info.get("engine_compat_notes") or []
            if notes:
                py_summary += "\n  • 兼容性提醒: " + "; ".join(notes)
            miss = info.get("missing_deps") or []
            if miss:
                py_summary += f"\n  • 缺少依赖 ({len(miss)}): {', '.join(miss)}"
        else:
            py_summary = f"⚠️ 未绑定/未找到 {eng} 专属独立 Python 环境（请在 Tab 1 或 Tab 4 扫描或一键部署）"

        model_lines = []
        for fam in target_families:
            fam_models = probe_models_for_family(
                fam,
                comfy_dir,
                project_root=PROJECT_ROOT,
                include_drive_scan=False,
            )
            t_hit = Path(fam_models["transformer"]).name if fam_models.get("transformer") else "缺失"
            te_hit = Path(fam_models["text_encoder"]).name if fam_models.get("text_encoder") else "缺失"
            v_hit = Path(fam_models["vae"]).name if fam_models.get("vae") else "缺失"
            model_lines.append(f"  • [{fam}] DiT={t_hit} | TE={te_hit} | VAE={v_hit}")
            for w in fam_models.get("warnings") or []:
                model_lines.append(f"    ⚠️ {w}")

        return (
            f"【{eng_title}】\n"
            f"  • 引擎源码 ({tdir.name}): {eng_ver_txt}\n"
            f"  • 运行环境: {py_summary}\n"
            + "\n".join(model_lines)
        )

    def run_quick_env_diagnostics(self, target_engine: str = "active", *, sync_for_test: bool = False):
        """分引擎异步自检（支持 'kohaku' / 'fizgig' / 'all' / 'active'），输出至日志并用可滚动视窗展示。"""
        adapter = self._get_active_adapter()
        mode = str(target_engine or "active").strip().lower()
        if mode == "active":
            engines = [adapter.engine_id]
        elif mode == "all":
            engines = ["kohaku", "fizgig"]
        elif mode in ("kohaku", "fizgig"):
            engines = [mode]
        else:
            engines = [adapter.engine_id]

        def _collect_report() -> str:
            gpu_text, vram_gb = probe_gpu_quick()
            header = (
                f"==================== 🩺 分引擎环境自检报告 ({APP_NAME} v{APP_VERSION}) ====================\n"
                f"• 硬件探测: {gpu_text} (显存基线 {vram_gb:.1f} GB)\n"
                f"• 自检范围: {', '.join(engines)} （两套引擎物理隔离运行）\n"
            )
            sections = [self._build_engine_diagnostic_section(eid) for eid in engines]
            footer = "================================================================================"
            return header + "\n" + "\n\n".join(sections) + "\n" + footer + "\n"

        if sync_for_test:
            full_report = _collect_report()
            self.monitor.log("\n" + full_report)
            return full_report

        if getattr(self, "_diag_busy", False):
            messagebox.showinfo("正在自检", "后台已有环境或硬件自检任务正在运行，请稍候片刻...")
            return ""

        self._diag_busy = True
        t0 = time.monotonic()
        scope_lbl = "双引擎对比" if len(engines) > 1 else engines[0]
        self.monitor.log(f"\n[环境自检] 正在后台运行 {', '.join(engines)} 独立自检，请稍候...\n")
        _busy_dlg, close_busy = create_busy_progress_dialog(
            self.root,
            f"正在自检 ({scope_lbl})",
            f"🩺 正在后台探测 {', '.join(engines)} 隔离环境与底模状态...",
            "界面保持响应，完成探测后将自动弹出详细报告。",
        )

        def _worker():
            try:
                full_report = _collect_report()
                elapsed = time.monotonic() - t0

                def _show():
                    self._diag_busy = False
                    close_busy()
                    self.monitor.log(full_report)
                    missing_eids = [
                        eid
                        for eid in engines
                        if not is_project_isolated_python(
                            resolve_train_python(
                                (self.var_train_python.get().strip() if adapter.engine_id == eid else ""),
                                self.var_comfy_dir.get().strip(),
                                engine_id=eid,
                                engine_runtimes=getattr(self, "_engine_runtimes", None),
                            ),
                            PROJECT_ROOT,
                            require_exists=True,
                        )
                    ]
                    extra_btns = []
                    if missing_eids:
                        first_miss = missing_eids[0]
                        extra_btns.append(
                            (
                                f"⚡ 一键安装 {first_miss} 独立环境",
                                self.accent_green,
                                self.on_accent,
                                lambda d=None, eid=first_miss: self._trigger_runtime_bootstrap_from_dialog(d, engine_id=eid),
                            )
                        )
                    show_text_viewer_dialog(
                        self.root,
                        f"🩺 环境自检报告 ({scope_lbl})",
                        f"覆盖引擎：{', '.join(engines)} | 环境彼此物理隔离 | 耗时 {elapsed:.1f}s",
                        self.accent_green,
                        full_report,
                        size=(800, 560),
                        extra_buttons=extra_btns,
                    )

                self._enqueue_ui(_show)
            except Exception as err:
                def _on_err():
                    self._diag_busy = False
                    close_busy()
                    messagebox.showerror("自检失败", f"环境自检发生异常：\n{err}")

                self._enqueue_ui(_on_err)

        threading.Thread(target=_worker, daemon=True).start()
        return ""

    # ==================== Kaggle 云端 API 一键遥控方法区 ====================
    def _cloud_source(self) -> str:
        src = self.var_kaggle_dataset_source.get().strip().lower()
        return src if src in ("local", "hf", "url", "r2") else "local"

    def _is_hf_cloud_source(self) -> bool:
        return self._cloud_source() == "hf"

    def _is_url_cloud_source(self) -> bool:
        return self._cloud_source() == "url"

    def _is_r2_cloud_source(self) -> bool:
        return self._cloud_source() == "r2"

    def on_cloud_hf_upload_toggle(self):
        self._sync_cloud_source_buttons()
        self.refresh_cloud_sync_summary()

    def clear_external_dataset_url(self):
        self.var_external_dataset_url.set("")
        self.save_local_config()
        self.refresh_cloud_sync_summary()

    def clear_r2_dataset_url(self):
        self.var_r2_dataset_url.set("")
        self.refresh_cloud_sync_summary()

    def _collect_r2_config(self) -> dict:
        saved = read_r2_credentials()
        return {
            "account_id": self.var_r2_account_id.get().strip() or saved.get("account_id", ""),
            "bucket": self.var_r2_bucket.get().strip() or saved.get("bucket", ""),
            "prefix": self.var_r2_prefix.get().strip() or "moss-datasets",
            "access_key_id": self.var_r2_access_key_id.get().strip() or saved.get("access_key_id", ""),
            "secret_access_key": self.var_r2_secret_access_key.get().strip() or saved.get("secret_access_key", ""),
            "public_base_url": saved.get("public_base_url", ""),
        }

    def save_r2_credentials_ui(self):
        r2_cfg = self._collect_r2_config()
        ok, msg = save_r2_credentials(
            r2_cfg["account_id"],
            r2_cfg["access_key_id"],
            r2_cfg["secret_access_key"],
            bucket=r2_cfg["bucket"],
            public_base_url=r2_cfg.get("public_base_url", ""),
        )
        if ok:
            self.save_local_config()
            self.monitor.log(f"[Cloudflare R2] {msg}\n")
            messagebox.showinfo("R2 密钥保存成功", msg)
        else:
            messagebox.showwarning("R2 配置不完整", msg)

    def _validate_r2_config_ui(self) -> dict:
        cfg = self._collect_r2_config()
        if not cfg["account_id"] or not cfg["bucket"] or not cfg["access_key_id"] or not cfg["secret_access_key"]:
            messagebox.showwarning(
                "缺少 Cloudflare R2 凭据",
                "请完整填写 Cloudflare R2 的 Account ID、Bucket 桶名、Access Key ID 与 Secret Access Key！\n"
                "（点击右侧【💾 保存 R2 密钥】可将密钥安全存入 ~/.kaggle/r2_credentials.json 以便下次免填）",
            )
            return {}
        return cfg

    def _has_local_dataset_images(self) -> bool:
        if bool(self.var_multi_subset.get()):
            enabled_subs = [s for s in self.subsets if s.get("enabled", True)]
            return bool(enabled_subs) and all(
                Path(s.get("path", "")).is_dir() and count_images_in_dir(s.get("path", "")) > 0
                for s in enabled_subs
            )
        d_dir = self.var_data_dir.get().strip()
        return bool(d_dir) and Path(d_dir).exists() and count_images_in_dir(d_dir) > 0

    def _parse_max_run_minutes(self) -> int:
        raw = str(self.var_kaggle_max_run_min.get() or "540").strip()
        token = raw.split()[0] if raw else "540"
        try:
            return max(0, int(float(token)))
        except Exception:
            return 540

    def _refresh_hf_token_status(self, snapshot: dict = None):
        """刷新 Tab 4 Hugging Face Token 持久化状态提示。"""
        snap = snapshot if snapshot is not None else read_hf_token()
        if snap.get("has_token"):
            self.var_hf_token_status.set(
                f"✅ 本机已配置 HF Token（{snap.get('token_masked', '****')} · 来源：{snap.get('source', get_hf_token_path())}），"
                "下次启动自动免填；绝不写入 local_config.json 或任务档案。"
            )
        else:
            self.var_hf_token_status.set(
                f"💡 填入 HF Token 后可点上方【💾 保存 Token】固定存入 {snap.get('path', get_hf_token_path())}，免去每次重复填写或新建。"
            )

    def save_hf_token_ui(self):
        """将当前输入的 HF Access Token 安全保存到官方标准路径 ~/.cache/huggingface/token。"""
        tok = self.var_hf_token.get().strip()
        ok, msg = save_hf_token(tok)
        self._refresh_hf_token_status()
        if ok:
            self.monitor.log(f"[Hugging Face] {msg}\n")
            messagebox.showinfo("HF Token 保存成功", msg)
        else:
            messagebox.showwarning("无法保存 HF Token", msg)

    def clear_hf_token_ui(self):
        """清除本机已保存的 HF Token 缓存文件及输入框内容。"""
        snap = read_hf_token()
        if snap.get("exists"):
            if not messagebox.askyesno(
                "确认清除 HF Token",
                f"确定移除本机保存的 HF Token 文件吗？\n\n路径：{snap.get('path')}\n移除后需重新粘贴 Token 才能自动上传私有数据集。",
                default="no",
            ):
                return
        ok, msg = delete_hf_token()
        self.var_hf_token.set("")
        self._refresh_hf_token_status()
        if ok:
            self.monitor.log(f"[Hugging Face] {msg}\n")
            messagebox.showinfo("已清除 HF Token", msg)
        else:
            messagebox.showerror("清除失败", msg)

    def _validate_hf_repo_ui(self, require_token: bool = False):
        """校验并规范化 Hugging Face 数据集仓库输入；自动上传模式下支持仓库留空（按 Token 自动建库）。返回 (repo_id, subdir, token) 或 None。"""
        repo = normalize_hf_dataset_repo(self.var_hf_dataset_repo.get())
        subdir = self.var_hf_dataset_subdir.get().strip().strip("/")
        token = self.var_hf_token.get().strip()
        if not token:
            fallback_tok = read_hf_token().get("token", "")
            if fallback_tok:
                token = fallback_tok
                self.var_hf_token.set(token)
        if require_token:
            if not token:
                messagebox.showwarning(
                    "缺少 HF Write Token",
                    "自动创建并上传至 Hugging Face 私有仓库需要填写具备 Write 权限的 HF Access Token！\n"
                    "（填好 Token 后上方 HF 仓库框可留空自动创建；若图集已提前传好，请取消勾选下方【开炼前自动上传】Toggle 开关。）",
                )
                return None
            if repo != self.var_hf_dataset_repo.get().strip() and "/" in repo:
                self.var_hf_dataset_repo.set(repo)
            return repo, subdir, token

        if not repo or "/" not in repo:
            messagebox.showwarning(
                "缺少 Hugging Face 数据集仓库",
                "仅直拉已有 HF 仓库模式下，请填写有效的 Hugging Face Dataset 仓库 ID 或链接：\n"
                "例如 `owner/my-dataset` 或 `https://huggingface.co/datasets/owner/my-dataset`。",
            )
            return None
        self.var_hf_dataset_repo.set(repo)
        return repo, subdir, token

    def _cloud_opts(self) -> dict:
        src = self._cloud_source()
        adapter = self._get_active_adapter()
        opts = {
            "engine": adapter.engine_id,
            "model_family": adapter.model_family,
            "accelerator": self.var_kaggle_accelerator.get().strip() or "NvidiaTeslaT4",
            "variant": self.var_kaggle_variant.get().strip() or "heal",
            "base_quant": self.var_kaggle_base_quant.get().strip() or "auto",
            "max_run_minutes": self._parse_max_run_minutes(),
            "keep_cloud_resume": bool(self.var_kaggle_keep_resume.get()),
            "dataset_source": src,
        }
        if src == "hf":
            opts["hf_dataset_repo"] = normalize_hf_dataset_repo(self.var_hf_dataset_repo.get())
            opts["hf_dataset_subdir"] = self.var_hf_dataset_subdir.get().strip().strip("/")
            opts["hf_dataset_revision"] = "main"
            tok = self.var_hf_token.get().strip()
            if tok:
                opts["hf_token"] = tok
        elif src == "url":
            cleaned_url = sanitize_external_dataset_url(self.var_external_dataset_url.get().strip())
            if cleaned_url != self.var_external_dataset_url.get().strip():
                self.var_external_dataset_url.set(cleaned_url)
            opts["dataset_url"] = cleaned_url
        elif src == "r2":
            opts["dataset_url"] = self.var_r2_dataset_url.get().strip()
        return opts

    def _sync_cloud_source_buttons(self):
        """非忙碌状态下同步主按钮文案及【上传图集】按钮启用状态。"""
        src = self._cloud_source()
        hf_auto_up = bool(self.var_hf_upload_local.get())
        if hasattr(self, "btn_cloud_master"):
            try:
                if src == "url":
                    master_txt = "🚀 一键全自动：图集上传 5 站外链 + 推送 Kaggle 直拉开炼 (免审核)"
                elif src == "hf":
                    master_txt = (
                        "🚀 一键全自动：上传 HF 私有仓库 + 推送 Kaggle 云端直拉开炼"
                        if hf_auto_up
                        else "🚀 云端直拉 HF 图集 + 一键推送开炼（免传本地图）"
                    )
                elif src == "r2":
                    master_txt = "🚀 一键全自动：上传 Cloudflare R2 私有桶 + 推送 Kaggle 直拉开炼"
                else:
                    master_txt = "🚀 一键全自动：打包上传图集 + 同步当前参数推送云端开炼"
                self.btn_cloud_master.config(text=master_txt)
            except Exception:
                pass
        if not self._cloud_busy and hasattr(self, "btn_cloud_upload_ds"):
            try:
                if src == "url":
                    ds_btn_txt, ds_state = "📤 1. 仅打包图集上传外链", tk.NORMAL
                elif src == "hf":
                    ds_btn_txt = "📤 1. 上传图集至 HF 私有仓"
                    ds_state = tk.NORMAL if hf_auto_up else tk.DISABLED
                elif src == "r2":
                    ds_btn_txt, ds_state = "📤 1. 上传图集至 R2 私有桶", tk.NORMAL
                else:
                    ds_btn_txt, ds_state = "1️⃣ 打包并上传图集", tk.NORMAL
                self.btn_cloud_upload_ds.config(text=ds_btn_txt, state=ds_state)
            except Exception:
                pass

    def on_cloud_dataset_source_changed(self):
        """在【临时外链(5站)】、【HF私有仓库】、【Cloudflare R2私有存储】与【Kaggle私有Dataset】间切换面板。"""
        src = self._cloud_source()
        for attr in ("cloud_url_frame", "cloud_local_slug_frame", "cloud_hf_frame", "cloud_r2_frame"):
            widget = getattr(self, attr, None)
            if widget is not None:
                try:
                    widget.pack_forget()
                except Exception:
                    pass

        anchor = getattr(self, "cloud_kernel_slug_anchor", None)
        if anchor is not None:
            try:
                if src == "url" and hasattr(self, "cloud_url_frame"):
                    self.cloud_url_frame.pack(fill=tk.X, pady=(0, 8), before=anchor)
                elif src == "hf" and hasattr(self, "cloud_hf_frame"):
                    self.cloud_hf_frame.pack(fill=tk.X, pady=(0, 8), before=anchor)
                elif src == "r2" and hasattr(self, "cloud_r2_frame"):
                    self.cloud_r2_frame.pack(fill=tk.X, pady=(0, 8), before=anchor)
                elif hasattr(self, "cloud_local_slug_frame"):
                    self.cloud_local_slug_frame.pack(fill=tk.X, pady=(0, 4), before=anchor)
            except Exception:
                pass

        self._sync_cloud_source_buttons()
        self.refresh_cloud_sync_summary()
        cloud_scroll = getattr(self, "tab_scroll_map", {}).get("cloud")
        if cloud_scroll is None and hasattr(self, "tab_scrolls") and "cloud" in getattr(self, "tab_index_map", {}):
            cloud_scroll = self.tab_scrolls[self.tab_index_map["cloud"]]
        if cloud_scroll is not None:
            self._schedule_scroll_refresh(cloud_scroll)

    def _set_cloud_busy(self, busy: bool, task_kind: str = ""):
        self._cloud_busy = busy
        if not busy and getattr(self, "_cloud_cancel_watchdog", None) is not None:
            try:
                self.root.after_cancel(self._cloud_cancel_watchdog)
            except Exception:
                pass
            self._cloud_cancel_watchdog = None
        self._cloud_task_kind = task_kind if busy else ""
        state = tk.DISABLED if busy else tk.NORMAL
        for btn in getattr(self, "cloud_action_buttons", []):
            try:
                btn.config(state=state)
            except Exception:
                pass
        stop_btn = getattr(self, "btn_cloud_stop_upload", None)
        if stop_btn is not None:
            try:
                if busy:
                    stop_txt_map = {
                        "pull": "🛑 强制中止拉回权重",
                        "upload": "🛑 强制中止当前图集上传",
                        "deploy": "🛑 强制中止云端上传 / 部署",
                    }
                    stop_btn.config(
                        state=tk.NORMAL,
                        text=stop_txt_map.get(task_kind, "🛑 强制中止当前云端任务"),
                    )
                else:
                    stop_btn.config(
                        state=tk.DISABLED,
                        text="🛑 强制中止当前上传 / 拉回权重 / 云端任务",
                    )
            except Exception:
                pass
        if not busy:
            self._sync_cloud_source_buttons()

    def _register_cloud_proc(self, proc):
        should_kill_now = False
        with getattr(self, "_cloud_proc_lock", threading.Lock()):
            if proc is None:
                self._cloud_active_proc = None
                if hasattr(self, "_cloud_active_procs"):
                    alive = set()
                    for p in self._cloud_active_procs:
                        try:
                            if p.poll() is None:
                                alive.add(p)
                        except Exception:
                            pass
                    self._cloud_active_procs = alive
            elif self._is_cloud_cancelled():
                should_kill_now = True
            else:
                self._cloud_active_proc = proc
                if hasattr(self, "_cloud_active_procs"):
                    self._cloud_active_procs.add(proc)
        if should_kill_now and proc is not None:
            try:
                force_kill_process_tree(proc.pid)
            except Exception:
                pass
            try:
                proc.kill()
            except Exception:
                pass

    def _is_cloud_cancelled(self) -> bool:
        ev = getattr(self, "_cloud_cancel_event", None)
        return bool(ev is not None and ev.is_set())

    def _recover_stuck_cloud_cancel(self, expected_gen: int):
        """取消兜底看门狗：若后台线程因外部库阻塞未在 4 秒内退出，则强杀残留句柄并强制回弹界面按钮。"""
        self._cloud_cancel_watchdog = None
        if not getattr(self, "_cloud_busy", False) or getattr(self, "_cloud_worker_gen", 0) != expected_gen:
            return
        with getattr(self, "_cloud_proc_lock", threading.Lock()):
            leftover = []
            if getattr(self, "_cloud_active_proc", None) is not None:
                leftover.append(self._cloud_active_proc)
            for p in getattr(self, "_cloud_active_procs", ()):
                if p is not None and p not in leftover:
                    leftover.append(p)
            self._cloud_active_proc = None
            if hasattr(self, "_cloud_active_procs"):
                self._cloud_active_procs.clear()
        for p in leftover:
            try:
                force_kill_process_tree(p.pid)
            except Exception:
                pass
            try:
                p.kill()
            except Exception:
                pass
        self._cloud_worker_gen = expected_gen + 1
        self.monitor.log("\n⚠️ [取消兜底] 后台传输线程关闭较慢，已强制释放界面锁并恢复全部操作按钮。\n")
        self.var_cloud_job_status.set("🟡 已强制中止并恢复界面按钮")
        self._set_cloud_busy(False)

    def cloud_stop_active_upload(self):
        """一键强制中止当前正在执行的图集上传、权重拉回或内核推送进程树，并阻止后续顺延或弹窗。"""
        if not getattr(self, "_cloud_busy", False):
            return
        ev = getattr(self, "_cloud_cancel_event", None)
        if ev is not None:
            ev.set()
        with getattr(self, "_cloud_proc_lock", threading.Lock()):
            procs_to_kill = []
            if getattr(self, "_cloud_active_proc", None) is not None:
                procs_to_kill.append(self._cloud_active_proc)
            for p in getattr(self, "_cloud_active_procs", ()):
                if p is not None and p not in procs_to_kill:
                    procs_to_kill.append(p)
            self._cloud_active_proc = None
            if hasattr(self, "_cloud_active_procs"):
                self._cloud_active_procs.clear()
        for proc in procs_to_kill:
            try:
                force_kill_process_tree(proc.pid)
            except Exception:
                pass
            try:
                proc.kill()
            except Exception:
                pass
        stop_btn = getattr(self, "btn_cloud_stop_upload", None)
        if stop_btn is not None:
            try:
                stop_btn.config(state=tk.DISABLED, text="⏳ 正在强制中止并清理...")
            except Exception:
                pass
        is_pull = getattr(self, "_cloud_task_kind", "") == "pull"
        if is_pull:
            self.monitor.log("\n🛑 [手动中止] 正在强制终止云端权重拉回进程并清理临时分片...\n")
            self.var_cloud_job_status.set("🟡 正在强制中止拉回权重...")
        else:
            self.monitor.log("\n🛑 [手动停止] 已中止当前上传/云端进程并取消后续步骤。\n")
            self.var_cloud_job_status.set("🟡 已手动停止当前任务")
        cur_gen = getattr(self, "_cloud_worker_gen", 0)
        if getattr(self, "_cloud_cancel_watchdog", None) is not None:
            try:
                self.root.after_cancel(self._cloud_cancel_watchdog)
            except Exception:
                pass
        try:
            self._cloud_cancel_watchdog = self.root.after(
                4000, lambda g=cur_gen: self._recover_stuck_cloud_cancel(g)
            )
        except Exception:
            self._cloud_cancel_watchdog = None

    cloud_stop_active_task = cloud_stop_active_upload

    def _run_cloud_worker(self, start_status: str, fn, task_kind: str = "cloud"):
        """在后台守护线程安全执行云端耗时操作并防重入，所有 UI 更新均经由 _enqueue_ui 回流主线程。"""
        if self._cloud_busy:
            messagebox.showinfo("云端操作进行中", "当前已有云端任务正在上传、推送或拉取中，请等待右侧日志提示完成或点击停止。")
            return
        self._cloud_worker_gen = getattr(self, "_cloud_worker_gen", 0) + 1
        my_gen = self._cloud_worker_gen
        self._cloud_cancel_event = threading.Event()
        self._register_cloud_proc(None)
        self._set_cloud_busy(True, task_kind=task_kind)
        if start_status:
            self.var_cloud_job_status.set(start_status)

        def _worker():
            try:
                fn()
            except OperationCancelledError:
                cancel_txt = "🟡 已强制中止拉回云端权重" if task_kind == "pull" else "🟡 已手动停止当前上传"
                self._enqueue_ui(lambda t=cancel_txt: self.var_cloud_job_status.set(t))
            except Exception as err:
                if not self._is_cloud_cancelled():
                    self._enqueue_ui(lambda e=err: self.monitor.log(f"❌ [云端操作异常] {e}\n"))
                    self._enqueue_ui(lambda e=err: self.var_cloud_job_status.set(f"🔴 云端操作失败: {e}"))
                    self._enqueue_ui(lambda e=err: messagebox.showerror("云端操作异常", str(e)))
            finally:
                self._register_cloud_proc(None)
                def _release_if_current(g=my_gen):
                    if getattr(self, "_cloud_worker_gen", 0) == g:
                        self._set_cloud_busy(False)
                self._enqueue_ui(_release_if_current)

        threading.Thread(target=_worker, daemon=True).start()

    def refresh_kaggle_env_status(self):
        """异步自检本机 Kaggle CLI 与 ~/.kaggle/kaggle.json 凭证状态（零阻塞启动）。"""
        def _probe():
            cli = find_kaggle_cli()
            creds = read_kaggle_credentials()

            def _apply():
                self._kaggle_cli_info = cli
                if creds.get("username") and not self.var_kaggle_username.get().strip():
                    self.var_kaggle_username.set(creds["username"])
                cli_txt = f"✅ {cli['version']} ({cli['source']})" if cli.get("found") else "⚠️ 未安装 Kaggle CLI"
                if creds.get("username") and creds.get("has_key"):
                    cred_txt = f"✅ 已接入账号 [{creds['username']}] (Key: {creds['key_masked']})"
                else:
                    cred_txt = "⚠️ 尚未配置 kaggle.json（点下方【📥 导入 kaggle.json】或填入 Token 保存）"
                self.var_kaggle_status.set(f"CLI 状态：{cli_txt}  |  凭据：{cred_txt}")

            self._enqueue_ui(_apply)

        threading.Thread(target=_probe, daemon=True).start()

    def refresh_cloud_sync_summary(self):
        """实时在 Tab 4 展示即将推送至 Kaggle 的 Tab 1/2 参数与算力摘要。"""
        try:
            lora_name = self.var_lora_name.get().strip() or "my_moss_lora"
            src = self._cloud_source()
            if self.var_multi_subset.get():
                enabled_subs = [s for s in self.subsets if s.get("enabled", True)]
                imgs = sum(count_images_in_dir(s.get("path", "")) for s in enabled_subs)
                base_ds = f"{len(enabled_subs)}子集/{imgs}图"
            else:
                imgs = count_images_in_dir(self.var_data_dir.get().strip())
                base_ds = f"单图集/{imgs}图"

            if src == "hf":
                repo_norm = normalize_hf_dataset_repo(self.var_hf_dataset_repo.get()) or "(待填 HF 仓库)"
                subdir = self.var_hf_dataset_subdir.get().strip().strip("/")
                sub_note = f"/{subdir}" if subdir else ""
                if self.var_hf_upload_local.get():
                    ds_txt = f"🤗 HF 私有上传→直拉 ({base_ds} → {repo_norm}{sub_note})"
                else:
                    ds_txt = f"🤗 HF 直拉 ({repo_norm}{sub_note})"
            elif src == "r2":
                bkt = self.var_r2_bucket.get().strip() or "(待填 Bucket)"
                r2_ready = "已签发7天链" if self.var_r2_dataset_url.get().strip() else "待上传R2"
                ds_txt = f"☁️ R2 私有 ({base_ds} → {bkt} · {r2_ready})"
            elif src == "url":
                cur_url = self.var_external_dataset_url.get().strip()
                url_state = "已就绪外链" if cur_url else "自动传5站"
                ds_txt = f"🔗 外链直拉 ({base_ds} · {url_state})"
            else:
                ds_txt = f"📦 Kaggle私有 ({base_ds})"
            acc_val = self.var_kaggle_accelerator.get().strip()
            adapter = self._get_active_adapter()
            guard_min = self._parse_max_run_minutes()
            guard_txt = f"{guard_min}m存盘" if guard_min > 0 else "无时限"
            if adapter.engine_id == "fizgig":
                acc_map = {"NvidiaTeslaT4": "双卡 T4 Training Share", "default_gpu": "单卡 GPU", "NvidiaTeslaP100": "单卡兼容"}
                acc_txt = acc_map.get(acc_val, "双卡 T4 Training Share")
                prec_val = (self.var_precision.get().strip() if hasattr(self, "var_precision") else "") or ("bf16" if adapter.model_family == "anima" else "nf4")
                self.var_cloud_sync_summary.set(
                    f"🔄 将同步推送：[{lora_name}] | 引擎 Fizgig/{adapter.model_family} | {ds_txt} | "
                    f"{self.var_epochs.get().strip()} Epoch | {self.var_algo.get().upper()} R{self.var_rank.get().strip()} "
                    f"LR={self.var_lr.get().strip()} @ {self.var_resolution.get()}px ({prec_val}) | 云端 {acc_txt} / {guard_txt}"
                )
            else:
                acc_map = {"NvidiaTeslaT4": "双卡 T4 DDP", "default_gpu": "单卡 GPU", "NvidiaTeslaP100": "兼容队列"}
                acc_txt = acc_map.get(acc_val, "双卡 T4 DDP")
                sim_tc = "kaggle_t4x2" if acc_val == "NvidiaTeslaT4" else "kaggle_t4x1"
                _, _, _, _, _, _, cloud_batch, _, _, _, _ = self._compute_math_summary(target_override=sim_tc)
                dora_txt = "+DoRA" if self.var_dora.get() else ""
                self.var_cloud_sync_summary.set(
                    f"🔄 将同步推送：[{lora_name}] | {ds_txt} | {self.var_steps.get().strip()}步 | "
                    f"{self.var_algo.get().upper()}{dora_txt} R{self.var_rank.get().strip()} LR={self.var_lr.get().strip()} @ {self.var_resolution.get()}px "
                    f"| 云端 {acc_txt} ({cloud_batch}张/步) / {self.var_kaggle_variant.get().upper()} / {guard_txt}"
                )
        except Exception:
            pass

    def _resolve_kaggle_identity(self, require_creds: bool = True) -> tuple:
        """校验并返回规范化后的 (username, dataset_slug, kernel_slug, dataset_id, kernel_id)。"""
        creds = read_kaggle_credentials()
        username = (self.var_kaggle_username.get().strip() or creds.get("username", "")).strip()
        if not username:
            messagebox.showwarning("缺少 Kaggle 用户名", "请先在第 1 步导入 kaggle.json 或填写 Kaggle 用户名！")
            return None
        self.var_kaggle_username.set(username)
        if require_creds and not (creds.get("exists") and creds.get("has_key")):
            messagebox.showwarning("尚未保存 API 凭据", "请先点击【📥 导入 kaggle.json】或填入 API Key 后点击【💾 保存凭证】！")
            return None

        lora_name = self.var_lora_name.get().strip() or "my-moss-lora"
        if self._cloud_source() in ("url", "r2", "hf"):
            raw_ds = f"{lora_name}-data"
        else:
            raw_ds = self.var_kaggle_dataset_slug.get().strip() or f"{lora_name}-data"
        raw_kn = self.var_kaggle_kernel_slug.get().strip() or f"{lora_name}-train"
        if "/" in raw_ds:
            raw_ds = raw_ds.split("/", 1)[1]
        if "/" in raw_kn:
            raw_kn = raw_kn.split("/", 1)[1]
        ds_slug = sanitize_kaggle_slug(raw_ds, prefix="moss-data")
        kn_slug = sanitize_kaggle_slug(raw_kn, prefix="moss-train")
        self.var_kaggle_dataset_slug.set(ds_slug)
        self.var_kaggle_kernel_slug.set(kn_slug)
        return username, ds_slug, kn_slug, f"{username}/{ds_slug}", f"{username}/{kn_slug}"

    def auto_generate_cloud_slugs(self):
        lora_name = self.var_lora_name.get().strip() or "my_moss_lora"
        ds_slug = sanitize_kaggle_slug(f"{lora_name}-data", prefix="moss-data")
        base_kn = sanitize_kaggle_slug(f"{lora_name}-train", prefix="moss-train")
        cur_kn = self.var_kaggle_kernel_slug.get().strip()
        if cur_kn.startswith(base_kn):
            kn_slug = sanitize_kaggle_slug(f"{lora_name}-train-{secrets.token_hex(2)[:3]}", prefix="moss-train")
        else:
            kn_slug = base_kn
        self.var_kaggle_dataset_slug.set(ds_slug)
        self.var_kaggle_kernel_slug.set(kn_slug)
        self.save_local_config()
        self.refresh_cloud_sync_summary()
        self.monitor.log(
            f"[云端 Slug] 已生成合法 Kaggle 标识：图集={self.var_kaggle_dataset_slug.get()} | 任务={self.var_kaggle_kernel_slug.get()}\n"
        )

    def import_kaggle_json_dialog(self):
        src = filedialog.askopenfilename(
            title="选择从 Kaggle 下载的 kaggle.json 凭证文件",
            filetypes=[("Kaggle Token JSON", "*.json"), ("所有文件", "*.*")],
        )
        if not src:
            return
        ok, username, msg = import_kaggle_json(src)
        if ok:
            self.var_kaggle_username.set(username)
            self.var_kaggle_api_key.set("")
            self.save_local_config()
            self.refresh_kaggle_env_status()
            self.monitor.log(f"[Kaggle 凭证] {msg}\n")
            messagebox.showinfo("导入成功", msg)
        else:
            messagebox.showerror("导入失败", msg)

    def save_kaggle_credentials_ui(self):
        user = self.var_kaggle_username.get().strip()
        key = self.var_kaggle_api_key.get().strip()
        ok, msg = save_kaggle_credentials(user, key)
        if ok:
            self.var_kaggle_api_key.set("")
            self.save_local_config()
            self.refresh_kaggle_env_status()
            self.monitor.log(f"[Kaggle 凭证] {msg}\n")
            messagebox.showinfo("保存成功", msg)
        else:
            messagebox.showwarning("凭证信息不完整", msg)

    def test_kaggle_connection_ui(self):
        def _worker():
            self._enqueue_ui(lambda: self.monitor.log("[Kaggle 诊断] 正在测试 Kaggle API 连通性与账户权限...\n"))
            ok, msg = test_kaggle_connection(cli_info=self._kaggle_cli_info)
            self._enqueue_ui(lambda m=msg: self.monitor.log(f"[Kaggle 诊断] {m}\n"))
            if ok:
                self._enqueue_ui(lambda m=msg: self.var_kaggle_status.set(m))
                self._enqueue_ui(lambda m=msg: messagebox.showinfo("连通性检测通过", m))
            else:
                self._enqueue_ui(lambda m=msg: messagebox.showwarning("连通性检测未通过", m))

        self._run_cloud_worker("⏳ 正在检测 Kaggle API 连通性...", _worker)

    def install_kaggle_cli_ui(self):
        cancel_evt = threading.Event()
        prog = create_download_progress_dialog(
            self.root,
            title="⬇️ 安装官方 Kaggle CLI",
            stage="正在通过 .part 断点预缓存并安装 kaggle CLI...",
            detail="支持精确大小展示、断点续传、取消或隐藏到后台",
            cancel_event=cancel_evt,
        )

        def _worker():
            def _on_prog(info):
                if isinstance(info, dict):
                    self._enqueue_ui(
                        lambda s=info.get("stage"), d=info.get("detail"), g=int(info.get("downloaded", 0) or 0), t=int(info.get("total", 0) or 0), bl=(info.get("byte_label") or "已下载"): prog.set_progress(
                            g, t, stage=s, detail=d, byte_label=bl
                        )
                    )

            def _on_log(s: str):
                def _ui(txt=s):
                    self.monitor.log(txt)
                    line = txt.strip()
                    if line:
                        prog.set_detail(line)

                self._enqueue_ui(_ui)

            try:
                ok, msg = install_kaggle_cli(on_log=_on_log, on_progress=_on_prog, cancel_event=cancel_evt)
                self._enqueue_ui(self.refresh_kaggle_env_status)
                self._enqueue_ui(lambda m=msg: self.monitor.log(f"[Kaggle CLI] {m}\n"))
                self._enqueue_ui(prog.close)
                if ok:
                    self._enqueue_ui(lambda m=msg: messagebox.showinfo("安装成功", m))
                elif cancel_evt.is_set():
                    self._enqueue_ui(lambda m=msg: messagebox.showinfo("已取消安装", m))
                else:
                    self._enqueue_ui(lambda m=msg: messagebox.showerror("安装失败", m))
            except Exception as err:
                self._enqueue_ui(prog.close)
                self._enqueue_ui(lambda e=err: messagebox.showerror("安装失败", str(e)))

        self._run_cloud_worker("⏳ 正在安装官方 Kaggle CLI...", _worker)

    def _upload_external_step(self, raw_params: dict, ds_slug: str, log_cb) -> tuple:
        """打包本地图集并按序上传至 5 站候选外链（成功 1 站即止，失败自动顺延），成功后回填直链并持久化配置。"""
        log_cb("\n[云端流水线 · 外链中转] 正在打包本地图集并按序上传候选外链站（成功 1 站即止）...\n")
        ok, url_or_err, stats = upload_external_dataset(
            raw_params,
            dataset_slug=ds_slug,
            on_log=log_cb,
            cancel_event=self._cloud_cancel_event,
            on_proc=self._register_cloud_proc,
        )
        if ok:
            def _save_url():
                self.var_external_dataset_url.set(url_or_err)
                self.save_local_config()
                self.refresh_cloud_sync_summary()

            self._enqueue_ui(_save_url)
        return ok, url_or_err, stats

    def _upload_r2_step(self, raw_params: dict, r2_cfg: dict, ds_slug: str, log_cb) -> tuple:
        """打包本地图集并上传至私有 Cloudflare R2 桶，成功后在 UI 线程回填 7 天预签名直链。"""
        log_cb("\n[云端流水线 · Cloudflare R2] 正在打包本地图集并上传至 R2 私有存储桶...\n")
        ok, url_or_err, stats = upload_dataset_to_cloudflare_r2(
            raw_params,
            r2_cfg,
            dataset_slug=ds_slug,
            on_log=log_cb,
            cancel_event=self._cloud_cancel_event,
            on_proc=self._register_cloud_proc,
        )
        if ok:
            def _save_r2_url():
                self.var_r2_dataset_url.set(url_or_err)
                self.save_local_config()
                self.refresh_cloud_sync_summary()

            self._enqueue_ui(_save_r2_url)
        return ok, url_or_err, stats

    def _upload_hf_step(self, raw_params: dict, repo_id: str, hf_token: str, subdir: str, log_cb) -> tuple:
        """创建或更新 Hugging Face Private Dataset 永久私有仓库（支持仓库框留空自动建库）。"""
        repo_hint = repo_id or "<按Token自动创建私有库>"
        log_cb(f"\n[云端流水线 · HF 私有仓库] 正在创建并上传至私有数据集 {repo_hint}...\n")
        ok, repo_or_err, stats = upload_dataset_to_hf_repo(
            raw_params,
            repo_id=repo_id,
            hf_token=hf_token,
            subdir=subdir,
            private=True,
            on_log=log_cb,
            cancel_event=self._cloud_cancel_event,
            on_proc=self._register_cloud_proc,
        )
        if ok:
            resolved_sub = str((stats or {}).get("subdir", "") or "").strip().strip("/")

            def _save_hf_fields(r=repo_or_err, sub=resolved_sub):
                self.var_hf_dataset_repo.set(r)
                if sub and not self.var_hf_dataset_subdir.get().strip():
                    self.var_hf_dataset_subdir.set(sub)
                self.save_local_config()
                self.refresh_cloud_sync_summary()

            self._enqueue_ui(_save_hf_fields)
        return ok, repo_or_err, stats

    def cloud_upload_dataset_only(self):
        src = self._cloud_source()
        if src == "hf":
            if not self.var_hf_upload_local.get():
                messagebox.showinfo(
                    "当前为 HF 免上传直拉模式",
                    "您取消勾选了【自动上传本地图集至 HF 私有仓】。\n"
                    "若需将当前本地图集上传至 Hugging Face Private 仓库，请先勾选该开关后重试，或直接点【🚀 云端直拉 HF 图集】。",
                )
                return
            if not self._check_dataset_inputs_ready():
                return
            hf_check = self._validate_hf_repo_ui(require_token=True)
            if not hf_check:
                return
            repo_id, subdir, hf_tok = hf_check
            raw_params = self._collect_raw_params()
            self.save_local_config()

            def _hf_worker():
                log_cb = lambda s: self._enqueue_ui(lambda txt=s: self.monitor.log(txt))
                ok, repo_or_err, stats = self._upload_hf_step(raw_params, repo_id, hf_tok, subdir, log_cb)
                if ok:
                    self._enqueue_ui(
                        lambda r=repo_or_err: self.var_cloud_job_status.set(
                            f"✅ 已同步至 HF 私有仓库 {r}（下一步可点【2️⃣ 仅推送参数开炼】）"
                        )
                    )
                    self._enqueue_ui(
                        lambda r=repo_or_err, st=stats: messagebox.showinfo(
                            "🤗 HF 私有仓库同步成功",
                            f"已将 {st['images']} 张图 / {st['captions']} 份标注（{st['total_mb']} MB）"
                            f"同步至 Hugging Face Private 数据集仓库：\n\nhttps://huggingface.co/datasets/{r}",
                        )
                    )
                elif self._is_cloud_cancelled():
                    self._enqueue_ui(lambda: self.var_cloud_job_status.set("🟡 已手动停止当前上传"))
                else:
                    self._enqueue_ui(lambda: self.var_cloud_job_status.set("🔴 上传至 HF 私有仓库失败，请查看控制台报错"))
                    self._enqueue_ui(lambda m=repo_or_err: messagebox.showerror("HF 私有仓上传失败", m))

            self._run_cloud_worker(f"⏳ 正在上传本地图集至 HF 私有仓 {repo_id}...", _hf_worker, task_kind="upload")
            return

        if not self._check_dataset_inputs_ready():
            return

        if src == "r2":
            r2_cfg = self._validate_r2_config_ui()
            if not r2_cfg:
                return
            raw_params = self._collect_raw_params()
            ds_slug = sanitize_kaggle_slug(
                self.var_kaggle_dataset_slug.get().strip() or raw_params.get("lora_name", "") or "moss-data",
                prefix="moss-data",
            )
            self.save_local_config()

            def _r2_worker():
                log_cb = lambda s: self._enqueue_ui(lambda txt=s: self.monitor.log(txt))
                ok, url_or_err, stats = self._upload_r2_step(raw_params, r2_cfg, ds_slug, log_cb)
                if ok:
                    self._enqueue_ui(
                        lambda: self.var_cloud_job_status.set(
                            "✅ 已上传至 Cloudflare R2 私有桶并生成 7 天预签名直链（下一步可点【2️⃣ 仅推送参数开炼】）"
                        )
                    )
                    self._enqueue_ui(
                        lambda st=stats: messagebox.showinfo(
                            "☁️ Cloudflare R2 私有上传成功",
                            f"已将 {st['images']} 张图 / {st['captions']} 份标注（{st['zip_mb']} MB）"
                            f"上传至私有 R2 对象：\nr2://{st.get('r2_bucket')}/{st.get('r2_object_key')}\n\n"
                            f"已自动回填 7 天有效预签名直链至面板！",
                        )
                    )
                elif self._is_cloud_cancelled():
                    self._enqueue_ui(lambda: self.var_cloud_job_status.set("🟡 已手动停止当前上传"))
                else:
                    self._enqueue_ui(lambda: self.var_cloud_job_status.set("🔴 上传至 Cloudflare R2 失败，请查看控制台报错"))
                    self._enqueue_ui(lambda m=url_or_err: messagebox.showerror("Cloudflare R2 上传失败", m))

            self._run_cloud_worker("⏳ 正在打包并上传至 Cloudflare R2 私有存储...", _r2_worker, task_kind="upload")
            return

        if src == "url":
            raw_params = self._collect_raw_params()
            ds_slug = sanitize_kaggle_slug(
                self.var_kaggle_dataset_slug.get().strip() or raw_params.get("lora_name", "") or "moss-data",
                prefix="moss-data",
            )
            self.save_local_config()

            def _url_worker():
                log_cb = lambda s: self._enqueue_ui(lambda txt=s: self.monitor.log(txt))
                ok, url_or_err, stats = self._upload_external_step(raw_params, ds_slug, log_cb)
                if ok:
                    mirrors_ok = stats.get("mirrors", [])
                    host_desc = (
                        f"站 [{mirrors_ok[0].get('host', '外链')}]"
                        if len(mirrors_ok) == 1
                        else f"至 {len(mirrors_ok)} 条外链中转站"
                    )
                    self._enqueue_ui(
                        lambda: self.var_cloud_job_status.set(
                            "✅ 外链图集已上传并回填（下一步可点【2️⃣ 仅推送参数开炼】）"
                        )
                    )
                    self._enqueue_ui(
                        lambda u=url_or_err, st=stats, hd=host_desc: messagebox.showinfo(
                            "🔗 外链图集上传成功",
                            f"已打包 {st['images']} 张图 / {st['captions']} 份标注（{st['zip_mb']} MB），\n"
                            f"并已成功上传{hd}：\n\n{u}",
                        )
                    )
                elif self._is_cloud_cancelled():
                    self._enqueue_ui(lambda: self.var_cloud_job_status.set("🟡 已手动停止当前上传"))
                else:
                    self._enqueue_ui(lambda: self.var_cloud_job_status.set("🔴 外链图集上传失败，请查看控制台报错"))
                    self._enqueue_ui(lambda m=url_or_err: messagebox.showerror("外链上传失败", m))

            self._run_cloud_worker("⏳ 正在打包并上传图集至外链中转站（成功 1 站即止）...", _url_worker, task_kind="upload")
            return

        ident = self._resolve_kaggle_identity(require_creds=True)
        if not ident:
            return
        username, ds_slug, _kn_slug, ds_id, _kn_id = ident
        raw_params = self._collect_raw_params()
        self.save_local_config()

        def _worker():
            log_cb = lambda s: self._enqueue_ui(lambda txt=s: self.monitor.log(txt))
            log_cb(f"\n[云端流水线 1/2] 正在打包本地图集为 Kaggle 私有数据集 {ds_id}...\n")
            try:
                stage_dir, stats = stage_dataset_bundle(
                    raw_params,
                    username,
                    ds_slug,
                    cancel_event=self._cloud_cancel_event,
                    on_log=log_cb,
                )
            except OperationCancelledError:
                self._enqueue_ui(lambda: self.var_cloud_job_status.set("🟡 已手动停止当前上传"))
                return
            log_cb(
                f"[图集打包完成] 模式={stats['mode']} | {stats['images']} 张图 / {stats['captions']} 份标注 "
                f"| 约 {stats['total_mb']} MB -> {stage_dir}\n"
            )
            ok, msg = upload_kaggle_dataset(
                stage_dir,
                ds_id,
                version_notes=f"MOSS-Image GUI sync ({stats['images']} images)",
                cli_info=self._kaggle_cli_info,
                on_log=log_cb,
                cancel_event=self._cloud_cancel_event,
                on_proc=self._register_cloud_proc,
            )
            if ok:
                self._enqueue_ui(lambda m=msg: self.var_cloud_job_status.set(f"✅ {m}（下一步可点【2️⃣ 仅推送参数开炼】）"))
                self._enqueue_ui(lambda m=msg: messagebox.showinfo("图集上传成功", f"{m}\n\n共打包 {stats['images']} 张图 / {stats['captions']} 份标注。"))
            elif self._is_cloud_cancelled():
                self._enqueue_ui(lambda: self.var_cloud_job_status.set("🟡 已手动停止当前上传"))
            else:
                self._enqueue_ui(lambda m=msg: self.var_cloud_job_status.set("🔴 图集上传失败，请查看控制台报错"))
                self._enqueue_ui(lambda m=msg: messagebox.showerror("图集上传失败", m))

        self._run_cloud_worker(f"⏳ 正在打包并上传图集 {ds_id}...", _worker, task_kind="upload")

    def _confirm_cloud_batch_sanity(self, cleaned: dict, cloud_opts: dict) -> bool:
        """推送/导出至 Kaggle 双卡 T4 DDP 前拦截潜在过曝配置；Fizgig 引擎使用 Epoch Training Share 直接放行。"""
        if str(cloud_opts.get("engine") or self._get_active_adapter().engine_id).strip().lower() == "fizgig":
            return True
        if (cloud_opts.get("accelerator") or "NvidiaTeslaT4").strip() != "NvidiaTeslaT4":
            return True

        res_int = max(256, int(cleaned.get("resolution", 1024)))
        est_tok = (res_int // 16) ** 2 + 160
        imgs_per_pack = max(1, 9216 // est_tok)
        cur_ga = max(1, int(cleaned.get("grad_acc", 1)))
        cur_batch = imgs_per_pack * 2 * cur_ga
        ga1_batch = imgs_per_pack * 2
        cur_steps = max(1, int(cleaned.get("steps", 1)))

        import math as _math
        from core.presets import recommend_min_steps

        _, img_count, _, _, total_exp, _, _, _, _, _, _ = self._compute_math_summary(target_override="kaggle_t4x2")
        floor_steps = recommend_min_steps(algo=str(cleaned.get("algo", "lora")), multi_subset=bool(self.var_multi_subset.get()))
        rec_ga1 = max(floor_steps, _math.ceil(total_exp / ga1_batch)) if img_count > 0 else 0
        baseline_exp = max(total_exp, rec_ga1 * ga1_batch)

        high_ga = cur_ga >= 2 and cur_batch >= 8
        over_exposed = img_count > 0 and (cur_steps * cur_batch >= baseline_exp * 1.8)
        if not (high_ga or over_exposed):
            return True

        plan_steps_desc = f"{rec_ga1} 步" if rec_ga1 > 0 else f"保持 {cur_steps} 步但 GradAcc 归 1"
        exposure_desc = (
            f"• 预期曝光 {total_exp} 次（{img_count} 图）→ 按当前参数将跑出 {cur_steps * cur_batch} 次（过曝隐患）！\n"
            if img_count > 0
            else ""
        )
        ans = messagebox.askyesnocancel(
            "⚠️ 云端双卡 T4 曝光倍率提醒",
            f"当前准备推送至【Kaggle 双卡 T4 DDP】，容器实测并发吞吐较高：\n"
            f"• 双卡 DDP 下 MAX_TOKENS=9216×2卡（{res_int}px 单步并发 = {imgs_per_pack}×2×GradAcc {cur_ga} = {cur_batch} 张/步）\n"
            f"{exposure_desc}"
            f"\n是否按双卡标准（GradAcc=1 -> {ga1_batch} 张/步，{plan_steps_desc}）自动重算并同步左侧界面后推送？\n\n"
            f"• [是 (Y)]：自动按双卡 T4 重算后继续推送/导出\n"
            f"• [否 (N)]：保持当前 {cur_steps} 步 / GradAcc={cur_ga} 原参数强推\n"
            f"• [取消]：中止本次操作返回修改",
            icon="warning",
        )
        if ans is None:
            return False
        if ans is True:
            if cur_ga > 1:
                cleaned["grad_acc"] = 1
                self.var_grad_acc.set("1")
            if rec_ga1 > 0:
                cleaned["steps"] = rec_ga1
                self.var_steps.set(str(rec_ga1))
                save_ev, ema_adj, _ = recommend_save_every_and_ema(rec_ga1, self.var_ema.get())
                cleaned["save_every"] = int(save_ev)
                self.var_save_every.set(save_ev)
                cleaned["ema"] = float(ema_adj)
                self.var_ema.set(ema_adj)
            self.var_target_compute.set("kaggle_t4x2")
            self.on_target_compute_changed(silent=True, from_cloud_tab=True)
            self.save_local_config()
            self.monitor.log(
                f"[双卡防呆校准] 已按 T4×2 DDP 重算：GradAcc={cleaned['grad_acc']}, Steps={cleaned['steps']}, SaveEvery={cleaned['save_every']}\n"
            )
        return True

    def _push_kernel_and_report(
        self,
        cleaned: dict,
        cloud_opts: dict,
        username: str,
        ds_id: str,
        kn_slug: str,
        src_note: str,
        queued_prefix: str,
        success_title: str,
        success_summary: str,
        fail_status: str,
        log_cb,
    ):
        """统一执行阶段化内核组装、推送至 Kaggle 队列及界面状态回执弹窗。"""
        stage_dir, info = stage_kernel_bundle(cleaned, cloud_opts, username, ds_id, kn_slug)
        log_cb(
            f"\n[云端流水线 2/2] 已注入 Tab 1/2 全量超参数，准备推送 {info['kernel_id']} "
            f"(算力: {cloud_opts['accelerator']} | {src_note} | 自动存盘时限: {cloud_opts['max_run_minutes']} 分钟)...\n"
        )
        ok, url, msg = push_kaggle_kernel(
            stage_dir,
            accelerator=cloud_opts["accelerator"],
            cli_info=self._kaggle_cli_info,
            on_log=log_cb,
            cancel_event=self._cloud_cancel_event,
            on_proc=self._register_cloud_proc,
        )
        if ok:
            self._enqueue_ui(
                lambda kid=info["kernel_id"], u=url, ln=cleaned.get("lora_name", ""), acc=cloud_opts.get("accelerator", ""): self._record_active_profile_kaggle_project(
                    kernel_id=kid,
                    url=u,
                    lora_name=ln,
                    mode="batch",
                    accelerator=acc,
                    status="QUEUED",
                )
            )
            self._enqueue_ui(lambda m=msg, p=queued_prefix: self.var_cloud_job_status.set(f"{p}{m}"))
            self._enqueue_ui(
                lambda u=url, m=msg, t=success_title, body=success_summary: messagebox.showinfo(
                    t,
                    f"{body}\n\n{m}\n\n可在第 4 步开启【自动轮询 (30s)】或点【📜 拉取云端日志】追踪进度：\n{u}",
                )
            )
        elif self._is_cloud_cancelled():
            self._enqueue_ui(lambda: self.var_cloud_job_status.set("🟡 已手动停止当前云端推送"))
        else:
            self._enqueue_ui(lambda fs=fail_status: self.var_cloud_job_status.set(fs))
            self._enqueue_ui(lambda m=msg: messagebox.showerror("推送训练任务失败", m))

    def cloud_push_kernel_only(self):
        src = self._cloud_source()
        if src == "hf" and not self._validate_hf_repo_ui(require_token=False):
            return
        r2_cfg = {}
        if src == "url" and not self.var_external_dataset_url.get().strip():
            if not self._check_dataset_inputs_ready():
                return
        elif src == "r2" and not self.var_r2_dataset_url.get().strip():
            if not self._check_dataset_inputs_ready():
                return
            r2_cfg = self._validate_r2_config_ui()
            if not r2_cfg:
                return

        ident = self._resolve_kaggle_identity(require_creds=True)
        if not ident:
            return
        username, ds_slug, kn_slug, ds_id, _kn_id = ident
        raw_params = self._collect_raw_params()
        adapter = self._get_active_adapter()
        cleaned, err_msg = validate_engine_params(raw_params, adapter.model_family, adapter.engine_id)
        if err_msg:
            messagebox.showerror("参数格式错误", err_msg)
            return
        cloud_opts = self._cloud_opts()
        if not self._confirm_cloud_batch_sanity(cleaned, cloud_opts):
            return
        self.save_local_config()

        def _worker():
            log_cb = lambda s: self._enqueue_ui(lambda txt=s: self.monitor.log(txt))
            if src == "url" and not cloud_opts.get("dataset_url"):
                ok_ext, url_or_err, _ext_stats = self._upload_external_step(raw_params, ds_slug, log_cb)
                if not ok_ext:
                    if self._is_cloud_cancelled():
                        self._enqueue_ui(lambda: self.var_cloud_job_status.set("🟡 已手动停止当前上传"))
                    else:
                        self._enqueue_ui(lambda: self.var_cloud_job_status.set("🔴 自动上传外链图集失败，已中止推送"))
                        self._enqueue_ui(lambda m=url_or_err: messagebox.showerror("外链上传失败", m))
                    return
                cloud_opts["dataset_url"] = url_or_err
            elif src == "r2" and not cloud_opts.get("dataset_url"):
                ok_r2, url_or_err, _r2_stats = self._upload_r2_step(raw_params, r2_cfg, ds_slug, log_cb)
                if not ok_r2:
                    if self._is_cloud_cancelled():
                        self._enqueue_ui(lambda: self.var_cloud_job_status.set("🟡 已手动停止当前上传"))
                    else:
                        self._enqueue_ui(lambda: self.var_cloud_job_status.set("🔴 自动上传 R2 图集失败，已中止推送"))
                        self._enqueue_ui(lambda m=url_or_err: messagebox.showerror("R2 上传失败", m))
                    return
                cloud_opts["dataset_url"] = url_or_err

            if self._is_cloud_cancelled():
                self._enqueue_ui(lambda: self.var_cloud_job_status.set("🟡 已手动停止当前上传"))
                return

            if src == "hf":
                src_note = f"🤗 云端直拉 HF: {cloud_opts.get('hf_dataset_repo')}"
            elif src == "r2":
                src_note = "☁️ Cloudflare R2 私有预签名直拉 (dataset_sources=[])"
            elif src == "url":
                src_note = f"🔗 5站外链直拉 ({len(cloud_opts.get('dataset_url', '').split('|'))}条线路, dataset_sources=[])"
            else:
                src_note = f"📦 挂载 Kaggle 图集: {ds_id}"

            self._push_kernel_and_report(
                cleaned, cloud_opts, username, ds_id, kn_slug,
                src_note=src_note,
                queued_prefix="🟡 已提交至 Kaggle 云端队列：",
                success_title="云端开炼已启动",
                success_summary=f"数据来源：{src_note}",
                fail_status="🔴 推送任务失败，请检查权限或 CLI 输出",
                log_cb=log_cb,
            )

        self._run_cloud_worker("⏳ 正在推送训练内核至 Kaggle...", _worker, task_kind="deploy")

    def _prepare_cloud_deploy_request(self):
        """校验数据源、Kaggle 身份与训练超参数，并确认云端等效 Batch 后返回部署上下文。"""
        src = self._cloud_source()
        hf_auto_up = bool(self.var_hf_upload_local.get())
        has_local = self._has_local_dataset_images()
        r2_cfg = {}
        hf_check = None

        if src == "hf":
            if hf_auto_up and not self._check_dataset_inputs_ready():
                return None
            hf_check = self._validate_hf_repo_ui(require_token=hf_auto_up)
            if not hf_check:
                return None
        elif src == "r2":
            has_r2_url = bool(self.var_r2_dataset_url.get().strip())
            if not has_local and not has_r2_url:
                self._check_dataset_inputs_ready()
                return None
            if has_local:
                r2_cfg = self._validate_r2_config_ui()
                if not r2_cfg:
                    return None
        elif src == "url":
            if not has_local and not bool(self.var_external_dataset_url.get().strip()):
                self._check_dataset_inputs_ready()
                return None
        elif not self._check_dataset_inputs_ready():
            return None

        ident = self._resolve_kaggle_identity(require_creds=True)
        if not ident:
            return None
        username, ds_slug, kn_slug, ds_id, kn_id = ident
        raw_params = self._collect_raw_params()
        adapter = self._get_active_adapter()
        cleaned, err_msg = validate_engine_params(raw_params, adapter.model_family, adapter.engine_id)
        if err_msg:
            messagebox.showerror("参数格式错误", err_msg)
            return None
        cloud_opts = self._cloud_opts()
        if not self._confirm_cloud_batch_sanity(cleaned, cloud_opts):
            return None
        self.save_local_config()
        return {
            "src": src,
            "hf_auto_up": hf_auto_up,
            "has_local": has_local,
            "r2_cfg": r2_cfg,
            "hf_check": hf_check,
            "username": username,
            "ds_slug": ds_slug,
            "kn_slug": kn_slug,
            "ds_id": ds_id,
            "kn_id": kn_id,
            "raw_params": raw_params,
            "cleaned": cleaned,
            "cloud_opts": cloud_opts,
        }

    def _sync_cloud_dataset_for_deploy(self, ctx: dict, log_cb) -> tuple:
        """按当前选择的数据源完成打包上传或直拉地址注入，返回 `(ok, summary_meta)`。"""
        src = ctx["src"]
        raw_params = ctx["raw_params"]
        cloud_opts = ctx["cloud_opts"]
        username = ctx["username"]
        ds_slug = ctx["ds_slug"]
        ds_id = ctx["ds_id"]
        kn_id = ctx["kn_id"]

        if src == "hf":
            hf_repo_target, hf_sub_target, hf_tok_target = ctx["hf_check"]
            sub_hint = f" (子目录: {hf_sub_target})" if hf_sub_target else ""
            if ctx["hf_auto_up"]:
                repo_disp = hf_repo_target or "<按Token自动创建私有库>"
                log_cb(f"\n{'='*70}\n🤗 [一键 HF 私有仓库流水线] 1/2 创建并同步图集至私有仓 `{repo_disp}`{sub_hint}\n")
                ok_hf, repo_or_err, hf_stats = self._upload_hf_step(
                    raw_params, hf_repo_target, hf_tok_target, hf_sub_target, log_cb
                )
                if not ok_hf:
                    if self._is_cloud_cancelled():
                        self._enqueue_ui(lambda: self.var_cloud_job_status.set("🟡 已手动停止当前上传"))
                    else:
                        self._enqueue_ui(lambda: self.var_cloud_job_status.set("🔴 上传 HF 私有仓失败，已中止推送"))
                        self._enqueue_ui(lambda m=repo_or_err: messagebox.showerror("HF 私有仓上传失败", m))
                    return False, {}
                cloud_opts["hf_dataset_repo"] = repo_or_err
                resolved_sub = str((hf_stats or {}).get("subdir", hf_sub_target) or "").strip().strip("/")
                if resolved_sub:
                    cloud_opts["hf_dataset_subdir"] = resolved_sub
                sub_hint = f" (子目录: {resolved_sub})" if resolved_sub else ""
                summary_txt = f"已将 {hf_stats['images']} 张图同步至 Hugging Face Private 仓库 `{repo_or_err}`{sub_hint}，\n并跳过 Kaggle Dataset 审核推入云端！"
            else:
                summary_txt = f"已跳过本地上传，并配置容器开机直拉 Hugging Face `{hf_repo_target}`{sub_hint}！"
            return True, {
                "src_note": f"🤗 云端直拉 HF: {cloud_opts.get('hf_dataset_repo')}{sub_hint}",
                "queued_prefix": "🟡 云端 HF 直拉任务已排队：",
                "success_title": "🚀 云端 HF 私有直拉部署成功！",
                "success_summary": summary_txt,
                "fail_status": "🔴 推送 HF 直拉训练任务失败",
            }

        if src == "r2":
            r2_stats = None
            if ctx["has_local"]:
                log_cb(f"\n{'='*70}\n☁️ [一键 R2 私有存储流水线] 1/2 打包图集并上传至 Cloudflare R2 私有桶\n")
                ok_r2, url_or_err, r2_stats = self._upload_r2_step(raw_params, ctx["r2_cfg"], ds_slug, log_cb)
                if not ok_r2:
                    if self._is_cloud_cancelled():
                        self._enqueue_ui(lambda: self.var_cloud_job_status.set("🟡 已手动停止当前上传"))
                    else:
                        self._enqueue_ui(lambda: self.var_cloud_job_status.set("🔴 上传至 Cloudflare R2 失败，已中止推送"))
                        self._enqueue_ui(lambda m=url_or_err: messagebox.showerror("R2 上传失败", m))
                    return False, {}
                cloud_opts["dataset_url"] = url_or_err
            summary_txt = (
                f"已将 {r2_stats['images']} 张图上传至私有 Cloudflare R2（r2://{r2_stats.get('r2_bucket')}/{r2_stats.get('r2_object_key')}），\n并签发 7 天免密预签名直链推送 Kaggle 开炼（dataset_sources=[]）！"
                if r2_stats
                else "已使用当前 R2 预签名直链推送无数据集挂载训练任务至 Kaggle！"
            )
            return True, {
                "src_note": "☁️ Cloudflare R2 私有预签名直拉 (dataset_sources=[])",
                "queued_prefix": "🟡 R2 私有直拉训练已排队：",
                "success_title": "🚀 Cloudflare R2 私有直拉部署成功！",
                "success_summary": summary_txt,
                "fail_status": "🔴 R2 已上传，但推送训练任务失败",
            }

        if src == "url":
            ext_stats = None
            if ctx["has_local"]:
                log_cb(f"\n{'='*70}\n🔗 [一键外链直拉流水线] 1/2 打包图集并按序上传候选外链（成功 1 站即止，免 Kaggle 审核）\n")
                ok_ext, url_or_err, ext_stats = self._upload_external_step(raw_params, ds_slug, log_cb)
                if not ok_ext:
                    if self._is_cloud_cancelled():
                        self._enqueue_ui(lambda: self.var_cloud_job_status.set("🟡 已手动停止当前上传"))
                    else:
                        self._enqueue_ui(lambda: self.var_cloud_job_status.set("🔴 第一步上传外链失败，已中止推送"))
                        self._enqueue_ui(lambda m=url_or_err: messagebox.showerror("外链上传失败", m))
                    return False, {}
                cloud_opts["dataset_url"] = url_or_err
            url_parts = [u.strip() for u in cloud_opts.get("dataset_url", "").split("|") if u.strip()]
            mirror_cnt = len(url_parts)
            mirrors_list = (ext_stats or {}).get("mirrors", [])
            host_tag = (
                mirrors_list[0].get("host", "外链直拉")
                if len(mirrors_list) == 1
                else f"{mirror_cnt}条镜像"
            )
            if ext_stats:
                summary_txt = (
                    f"已将 {ext_stats['images']} 张图上传至 [{host_tag}]，并推送无数据集挂载（dataset_sources=[]）训练任务！"
                    if mirror_cnt == 1
                    else f"已将 {ext_stats['images']} 张图上传至 {mirror_cnt} 条外链镜像，并推送无数据集挂载（dataset_sources=[]）训练任务！"
                )
            else:
                summary_txt = (
                    "已注入外链直拉地址并推送任务！"
                    if mirror_cnt == 1
                    else f"已注入外链直拉地址（{mirror_cnt} 条镜像）并推送任务！"
                )
            note_desc = host_tag if mirror_cnt == 1 else f"{mirror_cnt}条镜像"
            return True, {
                "src_note": f"🔗 外链直拉 ({note_desc}, dataset_sources=[])",
                "queued_prefix": "🟡 外链直拉训练已排队：",
                "success_title": "🚀 外链直拉云端部署成功！",
                "success_summary": summary_txt,
                "fail_status": "🔴 外链已就绪，但推送训练任务失败",
            }

        log_cb(f"\n{'='*70}\n🚀 [一键云端流水线] 1/2 打包并上传图集 -> {ds_id}\n")
        try:
            ds_stage, stats = stage_dataset_bundle(
                raw_params,
                username,
                ds_slug,
                cancel_event=self._cloud_cancel_event,
                on_log=log_cb,
            )
        except OperationCancelledError:
            self._enqueue_ui(lambda: self.var_cloud_job_status.set("🟡 已手动停止当前上传"))
            return False, {}
        ok_ds, msg_ds = upload_kaggle_dataset(
            ds_stage,
            ds_id,
            version_notes=f"Auto-sync {stats['images']} imgs from GUI",
            cli_info=self._kaggle_cli_info,
            on_log=log_cb,
            cancel_event=self._cloud_cancel_event,
            on_proc=self._register_cloud_proc,
        )
        if not ok_ds:
            if self._is_cloud_cancelled():
                self._enqueue_ui(lambda: self.var_cloud_job_status.set("🟡 已手动停止当前上传"))
            else:
                self._enqueue_ui(lambda: self.var_cloud_job_status.set("🔴 第一步上传图集失败，已中止推送"))
                self._enqueue_ui(lambda m=msg_ds: messagebox.showerror("上传图集失败", m))
            return False, {}
        return True, {
            "src_note": f"📦 挂载 Kaggle 图集: {ds_id}",
            "queued_prefix": "🟡 云端训练已排队：",
            "success_title": "🚀 云端全自动部署成功！",
            "success_summary": f"已上传 {stats['images']} 张图至私有数据集 {ds_id} 并推送任务 {kn_id}！",
            "fail_status": "🔴 图集已上传，但推送训练任务失败",
        }

    def cloud_one_click_deploy(self):
        ctx = self._prepare_cloud_deploy_request()
        if not ctx:
            return

        def _worker():
            log_cb = lambda s: self._enqueue_ui(lambda txt=s: self.monitor.log(txt))
            ok_sync, meta = self._sync_cloud_dataset_for_deploy(ctx, log_cb)
            if not ok_sync:
                return
            self._push_kernel_and_report(
                ctx["cleaned"],
                ctx["cloud_opts"],
                ctx["username"],
                ctx["ds_id"],
                ctx["kn_slug"],
                src_note=meta["src_note"],
                queued_prefix=meta["queued_prefix"],
                success_title=meta["success_title"],
                success_summary=meta["success_summary"],
                fail_status=meta["fail_status"],
                log_cb=log_cb,
            )

        title_map = {
            "hf": f"⏳ 正在执行 HF 私有仓流水线 ({ctx['cloud_opts'].get('hf_dataset_repo', '')})...",
            "r2": "⏳ 正在执行 Cloudflare R2 私有上传 + 推云端...",
            "url": "⏳ 正在执行外链中转（成功 1 站即止）+ 推云端直拉开炼...",
            "local": "⏳ 全自动流水线执行中：传图集 + 推云端...",
        }
        self._run_cloud_worker(title_map.get(ctx["src"], title_map["local"]), _worker, task_kind="deploy")

    def cloud_push_interactive_notebook(self):
        """打包并推送为 `--no-run` 交互式 `.ipynb` Notebook，绕过 Kaggle 后台批处理排队池并打开编辑页直接 Run All。"""
        ctx = self._prepare_cloud_deploy_request()
        if not ctx:
            return

        nb_slug = derive_interactive_kernel_slug(ctx["kn_slug"])
        nb_id = f"{ctx['username']}/{nb_slug}"

        def _worker():
            log_cb = lambda s: self._enqueue_ui(lambda txt=s: self.monitor.log(txt))
            ok_sync, meta = self._sync_cloud_dataset_for_deploy(ctx, log_cb)
            if not ok_sync:
                return

            diag = diagnose_kaggle_queue_blockers(nb_id, cli_info=self._kaggle_cli_info)
            if diag.get("hint"):
                log_cb(f"[免排队前置巡检] ⚠️ {diag['hint']}\n")

            stage_dir, info = stage_interactive_notebook_bundle(
                ctx["cleaned"],
                ctx["cloud_opts"],
                ctx["username"],
                ctx["ds_id"],
                nb_slug,
            )
            log_cb(
                f"\n[云端流水线 2/2 · 免排队交互模式] 已注入全量超参数，准备 Quick-Save 为交互式 Notebook：{info['kernel_id']} "
                f"(算力: {ctx['cloud_opts']['accelerator']} | {meta['src_note']} | --no-run 绕过后台排队)...\n"
            )
            ok, url, msg = push_kaggle_kernel(
                stage_dir,
                accelerator=ctx["cloud_opts"]["accelerator"],
                cli_info=self._kaggle_cli_info,
                on_log=log_cb,
                no_run=True,
                cancel_event=self._cloud_cancel_event,
                on_proc=self._register_cloud_proc,
            )
            if ok:
                accel_lbl = ctx["cloud_opts"]["accelerator"]
                blocker_line = f"\n\n⚠️ 检测到同账号有其它占槽任务：{diag['hint']}" if diag.get("hint") else ""
                self._enqueue_ui(
                    lambda kid=nb_id, u=url, ln=ctx["cleaned"].get("lora_name", ""), acc=accel_lbl: self._record_active_profile_kaggle_project(
                        kernel_id=kid,
                        url=u,
                        lora_name=ln,
                        mode="interactive",
                        accelerator=acc,
                        status="QUICK_SAVE",
                    )
                )
                self._enqueue_ui(lambda k=nb_id: self.var_cloud_job_status.set(f"🟢 免排队交互 Notebook 已保存：{k}（请在网页点击 Run All）"))
                self._enqueue_ui(lambda u=url: webbrowser.open(u))
                self._enqueue_ui(
                    lambda u=url, m=msg, s=meta["success_summary"], a=accel_lbl, b=blocker_line: messagebox.showinfo(
                        "⚡ 免排队交互式 Notebook 已就绪！",
                        f"{s}\n\n{m}\n\n已绕过拥堵的后台批处理排队（--no-run Quick Save），并已在浏览器为你打开页面：\n{u}"
                        f"{b}\n\n"
                        f"⚠️ 重要提示：若网页显示 Version 1 of 1、Runtime: 9s、代码未执行 (In [ ]:) 且右上角有黑色【Edit】按钮，"
                        f"这表示快速保存已成功（尚未开始训练，绝非出错！）。\n\n"
                        f"请按以下 4 步立即开炼：\n"
                        f"1. 先点击网页右上角黑色 【Edit】 按钮进入编辑器；\n"
                        f"2. 看左下角 View Active Events，确认没有其它占满 GPU 的旧会话或正在跑的任务；\n"
                        f"3. 确认右侧 Settings -> Accelerator = {a} 且 Internet = ON；\n"
                        f"4. 点击顶部 【Run All】 按钮即可直接在交互式 GPU 池开机训练！",
                    )
                )
            elif self._is_cloud_cancelled():
                self._enqueue_ui(lambda: self.var_cloud_job_status.set("🟡 已手动停止免排队推送"))
            else:
                self._enqueue_ui(lambda fs=meta["fail_status"]: self.var_cloud_job_status.set(fs))
                self._enqueue_ui(lambda m=msg: messagebox.showerror("推送免排队交互 Notebook 失败", m))

        self._run_cloud_worker("⏳ 正在同步数据并免排队保存为交互式 Notebook...", _worker, task_kind="deploy")

    def cloud_refresh_status(self, silent: bool = False):
        ident = self._resolve_kaggle_identity(require_creds=True) if not silent else None
        if silent:
            creds = read_kaggle_credentials()
            user = (self.var_kaggle_username.get().strip() or creds.get("username", "")).strip()
            kn_slug = sanitize_kaggle_slug(
                self.var_kaggle_kernel_slug.get().strip() or self.var_lora_name.get().strip() or "moss-train",
                prefix="moss-train",
            )
            if not user:
                return
            kn_id = f"{user}/{kn_slug}"
        else:
            if not ident:
                return
            _u, _ds, _kn, _ds_id, kn_id = ident

        def _worker():
            st = fetch_kaggle_kernel_status(kn_id, cli_info=self._kaggle_cli_info)
            self._enqueue_ui(lambda s=st: self.var_cloud_job_status.set(s["label"]))
            if not silent:
                self._enqueue_ui(lambda s=st: self.monitor.log(f"[Kaggle 状态] {kn_id} -> {s['label']}\n"))

        threading.Thread(target=_worker, daemon=True).start()

    def toggle_cloud_auto_poll(self):
        if self._cloud_poll_job is not None:
            try:
                self.root.after_cancel(self._cloud_poll_job)
            except Exception:
                pass
            self._cloud_poll_job = None

        if not self.var_cloud_auto_poll.get():
            self.monitor.log("[Kaggle 监控] 已停止 30 秒自动轮询。\n")
            return

        self.monitor.log("[Kaggle 监控] 已开启每 30 秒自动查询云端作业状态。\n")
        self.cloud_refresh_status(silent=True)

        def _tick():
            if self._closing or not self.var_cloud_auto_poll.get():
                self._cloud_poll_job = None
                return
            self.cloud_refresh_status(silent=True)
            self._cloud_poll_job = self.root.after(30000, _tick)

        self._cloud_poll_job = self.root.after(30000, _tick)

    def open_kaggle_kernel_page(self):
        creds = read_kaggle_credentials()
        user = (self.var_kaggle_username.get().strip() or creds.get("username", "")).strip()
        kn_slug = self.var_kaggle_kernel_slug.get().strip()
        if user and kn_slug:
            webbrowser.open(f"https://www.kaggle.com/code/{user}/{sanitize_kaggle_slug(kn_slug, prefix='moss-train')}")
        else:
            webbrowser.open("https://www.kaggle.com/code")

    def cloud_fetch_logs(self):
        """从 Kaggle CLI 拉取云端任务最新日志尾部并直接打印至右侧实时控制台。"""
        ident = self._resolve_kaggle_identity(require_creds=True)
        if not ident:
            return
        _u, _ds, _kn, _ds_id, kn_id = ident

        def _worker():
            res = fetch_kaggle_kernel_logs(kn_id, cli_info=self._kaggle_cli_info, tail_lines=220)
            if not res.get("ok"):
                err = res.get("error", "拉取云端日志失败")
                self._enqueue_ui(lambda m=err: self.monitor.log(f"⚠️ [云端日志] {kn_id}: {m}\n"))
                self._enqueue_ui(lambda m=err: messagebox.showwarning("暂未获取到云端日志", m))
                return

            tail = res.get("tail", "")
            total = res.get("line_count", 0)

            def _apply():
                self.monitor.log(
                    f"\n{'='*70}\n📜 [Kaggle 云端日志] {kn_id}（共 {total} 行，展示末尾片段）\n"
                    f"{'-'*70}\n{tail}\n{'='*70}\n"
                )
                self.var_cloud_job_status.set(f"📜 已拉取 {kn_id} 最新云端日志（共 {total} 行，见右侧控制台）")

            self._enqueue_ui(_apply)

        self._run_cloud_worker(f"📜 正在拉取 {kn_id} 云端执行日志...", _worker)

    def _stop_cloud_poll_timer(self):
        if self._cloud_poll_job is not None:
            try:
                self.root.after_cancel(self._cloud_poll_job)
            except Exception:
                pass
            self._cloud_poll_job = None
        self.var_cloud_auto_poll.set(False)

    def cloud_stop_and_open_kaggle(self):
        """立即关闭本地 30 秒自动轮询，并在浏览器打开 Kaggle 任务页指导点 Cancel Run 安全停机。"""
        self._stop_cloud_poll_timer()
        creds = read_kaggle_credentials()
        user = (self.var_kaggle_username.get().strip() or creds.get("username", "")).strip()
        kn_slug = sanitize_kaggle_slug(
            self.var_kaggle_kernel_slug.get().strip() or self.var_lora_name.get().strip() or "moss-train",
            prefix="moss-train",
        )
        kn_id = f"{user}/{kn_slug}" if user else kn_slug
        self.var_cloud_job_status.set("🛑 已停本地监控：请在打开的 Kaggle 网页点 Cancel Run（已设超时则到点自动存盘）")
        self.monitor.log(
            f"\n🛑 [停机引导] 已取消本地 30s 自动轮询（目标任务：{kn_id}）。\n"
            f" • Kaggle 公开 CLI 未开放按 slug 中止正在跑的 Batch 会话（`cancel_kernel_session` 仅接受运行时动态 session_id）；\n"
            f" • 请在刚刚打开的 Kaggle 任务页点击顶部/右侧【Cancel Run】或【Stop Session】立刻释放云端 GPU！\n"
            f" • 若训练已配置【自动存盘时限】，容器到达设定分钟数也会自动触发优雅存盘并归档最新权重。\n"
        )
        self.open_kaggle_kernel_page()
        messagebox.showinfo(
            "🛑 已停止本地监控并打开任务页",
            f"已停止本地 30 秒自动轮询。\n\n"
            f"请在浏览器打开的 Kaggle 任务页中点击【Cancel Run】/【Stop Session】即可立刻终止云端作业：\n"
            f"（注意：直接网页 Cancel 通常不会留存 ZIP，若希望留存最新检查点，建议等待设定的【自动存盘时限】自动收尾。）",
        )

    def cloud_delete_kernel_ui(self):
        """高危二次确认后，执行 `kaggle kernels delete <owner>/<slug> --yes` 彻底清除云端任务。"""
        ident = self._resolve_kaggle_identity(require_creds=True)
        if not ident:
            return
        _u, _ds, _kn, _ds_id, kn_id = ident
        confirmed = messagebox.askyesno(
            "⚠️ 高危确认：彻底删除云端任务",
            f"确定要永久删除 Kaggle 云端任务 `{kn_id}` 吗？\n\n"
            f"• 该操作会清空该任务在 Kaggle 的全部历史版本与未拉回的输出文件，且无法撤销！\n"
            f"• 若仅想中止本轮运行并保留已完成权重，建议改用【🛑 停监控 & 去网页点 Stop】或先拉回权重再删除。\n\n"
            f"仍要立即执行 `kaggle kernels delete {kn_id} --yes` 吗？",
            icon="warning",
            default="no",
        )
        if not confirmed:
            return

        self._stop_cloud_poll_timer()

        def _worker():
            log_cb = lambda s: self._enqueue_ui(lambda txt=s: self.monitor.log(txt))
            ok, msg = delete_kaggle_kernel(kn_id, cli_info=self._kaggle_cli_info, on_log=log_cb)
            if ok:
                self._enqueue_ui(lambda kid=kn_id: self._remove_active_profile_kaggle_project_if_present(kid))
                self._enqueue_ui(lambda m=msg: self.var_cloud_job_status.set(f"🗑️ {m}"))
                self._enqueue_ui(lambda m=msg: messagebox.showinfo("删除成功", m))
            else:
                self._enqueue_ui(lambda: self.var_cloud_job_status.set("🔴 删除云端任务失败，请查看右侧日志"))
                self._enqueue_ui(lambda m=msg: messagebox.showerror("删除失败", m))

        self._run_cloud_worker(f"🗑️ 正在彻底删除云端任务 {kn_id}...", _worker)

    def cloud_pull_outputs(self):
        ident = self._resolve_kaggle_identity(require_creds=True)
        if not ident:
            return
        _u, _ds, _kn, _ds_id, kn_id = ident
        lora_name = self.var_lora_name.get().strip() or "my_moss_lora"
        output_dir = self.var_output_dir.get().strip() or str((PROJECT_ROOT / "output").resolve())
        comfy_dir = self.var_comfy_dir.get().strip()
        copy_comfy = bool(self.var_copy_comfy.get())
        pull_scope = self.var_kaggle_pull_scope.get().strip().lower() or "comfy"
        if pull_scope not in ("comfy", "all_exports", "full"):
            pull_scope = "comfy"
        scope_label = {"comfy": "仅最终 ComfyUI 成品", "all_exports": "全部导出权重", "full": "完整原始输出"}.get(pull_scope, pull_scope)
        self.save_local_config()
        prog = create_download_progress_dialog(
            self.root,
            title=f"⬇️ 拉回云端成品 ({lora_name})",
            stage=f"正在按需拉取 {kn_id} ({scope_label})...",
            detail="请稍候，详细传输进度同步输出至右侧日志",
            on_cancel=self.cancel_cloud_operation,
        )

        def _worker():
            try:
                def _log_cb(s: str):
                    def _ui(txt=s):
                        self.monitor.log(txt)
                        line = txt.strip()
                        if line:
                            prog.set_detail(line)

                    self._enqueue_ui(_ui)

                def _pull_prog(info: dict):
                    if isinstance(info, dict):
                        self._enqueue_ui(
                            lambda s=info.get("stage"), d=info.get("detail"), g=int(info.get("downloaded", 0) or 0), t=int(info.get("total", 0) or 0), bl=(info.get("byte_label") or "已拉回"): prog.set_progress(
                                g, t, stage=s, detail=d, byte_label=bl
                            )
                        )

                res = pull_and_extract_kaggle_outputs(
                    kn_id,
                    lora_name=lora_name,
                    output_dir=output_dir,
                    comfy_models_dir=comfy_dir,
                    copy_to_comfy=copy_comfy,
                    cli_info=self._kaggle_cli_info,
                    on_log=_log_cb,
                    on_progress=_pull_prog,
                    pull_scope=pull_scope,
                    cancel_event=self._cloud_cancel_event,
                    on_proc=self._register_cloud_proc,
                )
                if res.get("cancelled") or self._is_cloud_cancelled():
                    msg_cancel = (
                        "🟡 已中止拉回云端权重（已保留 .part 断点，下次可续传）"
                        if res.get("resumable")
                        else "🟡 已强制中止拉回云端权重"
                    )
                    self._enqueue_ui(lambda m=msg_cancel: self.var_cloud_job_status.set(m))
                    return
                if not res.get("ok"):
                    err = res.get("error", "拉回失败，请先点击【刷新云端状态】确认云端任务是否显示 COMPLETE。")
                    self._enqueue_ui(lambda m=err: self.var_cloud_job_status.set("🔴 拉回云端产物失败"))
                    self._enqueue_ui(lambda m=err: messagebox.showerror("拉回产物失败", m))
                    return

                def _on_ok():
                    warn_line = f"\n\n{res['partial_warning']}" if res.get("partial_warning") else ""
                    status_prefix = "🟡 已恢复拉回" if res.get("partial_warning") else "🟢 已成功拉回"
                    self.var_cloud_job_status.set(f"{status_prefix} {len(res['safetensors'])} 个权重 [{scope_label}] 至 {res['output_dir']}")
                    if res.get("metrics_path"):
                        self.monitor.load_metrics_from_path(Path(res["metrics_path"]), label=f"云端 {lora_name}", silent=False)
                    comfy_note = f"\n已自动同步 ComfyUI loras：{len(res['comfy_synced'])} 个文件" if res["comfy_synced"] else ""
                    messagebox.showinfo(
                        "🎉 云端成品拉回成功！",
                        f"已完成按需拉取（{scope_label}）并归档至：\n{res['output_dir']}\n\n"
                        f"权重文件数：{len(res['safetensors'])} 个{comfy_note}\n"
                        f"{'已同步在右侧绘出云端 Loss 收敛曲线！' if res.get('metrics_path') else ''}{warn_line}",
                    )

                self._enqueue_ui(_on_ok)
            finally:
                self._enqueue_ui(prog.close)

        self._run_cloud_worker(f"⏳ 正在按需拉回并解压 {kn_id} ({scope_label})...", _worker, task_kind="pull")

    def cloud_export_manual_bundle(self):
        src = self._cloud_source()
        is_hf = (src == "hf")
        is_url = (src == "url")
        is_r2 = (src == "r2")
        if is_hf:
            if not self._validate_hf_repo_ui(require_token=False):
                return
        elif is_url:
            if not self.var_external_dataset_url.get().strip():
                messagebox.showwarning(
                    "尚未填写或生成外链直拉地址",
                    "请先点击【📤 1. 仅打包图集上传外链】生成外链，或手动填入 .zip 直拉链接后再导出免本地传图 Notebook；\n"
                    "若需导出传统本地 ZIP 上传包，请切回【📦 Kaggle 私有集】。",
                )
                return
        elif is_r2:
            if not self.var_r2_dataset_url.get().strip():
                messagebox.showwarning(
                    "尚未生成 R2 预签名直链",
                    "请先点击【📤 1. 上传图集至 R2 私有桶】生成 7 天预签名直链，或粘贴有效 R2 直链后再导出 Notebook。",
                )
                return
        elif not self._check_dataset_inputs_ready():
            return

        raw_params = self._collect_raw_params()
        adapter = self._get_active_adapter()
        cleaned, err_msg = validate_engine_params(raw_params, adapter.model_family, adapter.engine_id)
        if err_msg:
            messagebox.showerror("参数格式错误", err_msg)
            return
        cloud_opts = self._cloud_opts()
        if not self._confirm_cloud_batch_sanity(cleaned, cloud_opts):
            return
        self.save_local_config()
        try:
            res = export_manual_upload_bundle(cleaned, raw_params, cloud_opts)
            if res.get("zip_path"):
                zip_note = f" • 图集 ZIP: {res['zip_path']}\n"
            elif is_r2:
                zip_note = " • 图集模式: ☁️ Cloudflare R2 预签名直拉（请注意预签名直链有效期为 7 天）\n"
            elif is_url:
                zip_note = " • 图集模式: 🔗 外链 ZIP 云端直拉（免导出本地图集 ZIP）\n"
            else:
                zip_note = " • 图集模式: 🤗 HF 云端直拉（免导出本地图集 ZIP）\n"
            tok_warn = (
                " • ⚠️ 安全提示：导出包未内置您填写的 HF Token；若为私有仓库，请在 Kaggle Add-ons -> Secrets 中配置 `HF_TOKEN`。\n"
                if (is_hf and self.var_hf_token.get().strip())
                else ""
            )
            self.monitor.log(
                f"\n[免 API 导出包] 已生成手动上传包：\n"
                f"{zip_note}"
                f" • 预填参数本: {res['notebook_path']}\n"
                f" • 操作指南: {res['guide_path']}\n"
                f"{tok_warn}"
            )
            open_in_explorer(res["export_dir"])
            if res.get("zip_path"):
                files_desc = f"{Path(res['zip_path']).name}、{Path(res['notebook_path']).name} 与 README_操作步骤.txt"
            else:
                direct_desc = "Cloudflare R2 直拉地址" if is_r2 else ("外链 ZIP 直拉地址" if is_url else "HF 云端直拉仓库")
                files_desc = f"{Path(res['notebook_path']).name} 与 README_操作步骤.txt（已预填{direct_desc}，无需上传图片）"
            messagebox.showinfo(
                "📦 免 API 手动上传包已就绪",
                f"已自动打开导出目录：\n{res['export_dir']}\n\n"
                f"目录内含：{files_desc}。\n"
                f"无需配置 Kaggle API，按文本里的步骤直接导入 Kaggle 网页即可开炼！",
            )
        except Exception as err:
            messagebox.showerror("导出失败", str(err))

    # ==================== 启动、优雅暂停、强杀与收尾工作 ====================
    def _check_dataset_inputs_ready(self) -> bool:
        """校验单图集或多子集目录与有效图片就绪状态，不通过时自动跳转并提示。"""
        if bool(self.var_multi_subset.get()):
            enabled_subs = [s for s in self.subsets if s.get("enabled", True)]
            if not enabled_subs:
                messagebox.showwarning("未启用子集", "多子集模式下至少需要启用 1 个包含有效图片的子集！")
                self.select_tab("dataset")
                return False
            for sub in enabled_subs:
                if not Path(sub.get("path", "")).is_dir() or count_images_in_dir(sub.get("path", "")) == 0:
                    messagebox.showwarning("子集无图片", f"子集 [{sub.get('name', '')}] 目录无效或无图片，请前往【📂 数据与续炼】修正！")
                    self.select_tab("dataset")
                    return False
            return True

        d_dir = self.var_data_dir.get().strip()
        if not Path(d_dir).exists() or count_images_in_dir(d_dir) == 0:
            messagebox.showwarning("图集为空", f"目录 {d_dir} 中未找到图片（支持 jpg/png/webp/bmp），请先选择包含图片与 .txt 标注的文件夹！")
            self.select_tab("dataset")
            return False
        return True

    def start_training(self):
        if self.is_training:
            return

        adapter = self._get_active_adapter()
        trainer_dir = adapter.get_trainer_dir(PROJECT_ROOT)
        if not adapter.is_installed(PROJECT_ROOT):
            messagebox.showerror(
                "引擎未安装",
                f"未发现完整的 {adapter.display_name} 引擎（目录：{trainer_dir.name}），请先切换到【📦 底模与框架】选项卡并点击【一键安装 / 同步引擎】！",
            )
            self.select_tab("models")
            return

        train_py = self.var_train_python.get().strip() or resolve_train_python(
            "",
            self.var_comfy_dir.get().strip(),
            engine_id=adapter.engine_id,
            engine_runtimes=self._engine_runtimes,
        )
        if not train_py or not is_project_isolated_python(train_py, PROJECT_ROOT, require_exists=True):
            if messagebox.askyesno(
                "独立运行环境未安装",
                f"尚未检测到 {adapter.display_name} 的项目专属独立 Python 环境。\n\n是否立即打开【⚡ 一键安装独立环境】向导进行自动部署？",
            ):
                self.select_tab("models")
                self.run_runtime_bootstrap_dialog()
            return

        if not self._check_dataset_inputs_ready():
            return

        multi_mode = bool(self.var_multi_subset.get())

        cleaned, err_msg = validate_engine_params(
            self._collect_raw_params(),
            model_family=adapter.model_family,
            engine_id=adapter.engine_id,
        )
        if err_msg:
            messagebox.showerror("参数格式错误", err_msg)
            return

        if adapter.engine_id == "fizgig":
            missing_slots = []
            for slot in adapter.get_model_slots():
                if not slot.required:
                    continue
                val_p = str(cleaned.get(slot.config_key, "") or "").strip()
                if not val_p or not Path(val_p).is_file():
                    missing_slots.append(slot.label)
            if missing_slots:
                if messagebox.askyesno(
                    "缺少必需底模权重",
                    f"以下 {adapter.display_name} 必需底模尚未配置或文件不存在：\n• "
                    + "\n• ".join(missing_slots)
                    + "\n\n是否立即打开【📥 一键拉取缺失底模】窗口补齐？",
                ):
                    self.select_tab("models")
                    self.open_model_download_dialog()
                return

        mode_code = (self.var_train_mode.get() or "fresh").strip()
        if mode_code == "fresh" and adapter.engine_id == "kohaku":
            try:
                import train_local

                existing = train_local.list_lora_checkpoints(trainer_dir, cleaned["lora_name"], "")
                if existing:
                    latest_step, _ = existing[-1]
                    choice = messagebox.askyesnocancel(
                        "发现同名历史断点！",
                        f"在任务 [{cleaned['lora_name']}] 下发现已存在【第 {latest_step} 步】的完整断点！\n\n"
                        "• 点击【是】：改为接着历史进度继续训练 (Resume，强烈推荐)\n"
                        "• 点击【否】：按当前【全新训练】覆盖清空旧日志与断点重新开始\n"
                        "• 点击【取消】：暂不启动，返回检查设置",
                    )
                    if choice is None:
                        return
                    if choice is True:
                        mode_code = "resume"
                        self.var_train_mode.set("resume")
                        self.refresh_resume_status()
            except Exception:
                pass
        elif mode_code == "fresh" and adapter.engine_id == "fizgig":
            try:
                import train_fizgig_local

                f_slug = train_fizgig_local.safe_run_slug(cleaned["lora_name"])
                f_run_dir = PROJECT_ROOT / "workspace" / "fizgig_runs" / f_slug
                f_states = train_fizgig_local.list_fizgig_states(f_run_dir, cleaned["lora_name"], "")
                if f_states:
                    latest_ep, _ = f_states[-1]
                    choice = messagebox.askyesnocancel(
                        "发现同名 Fizgig 历史断点！",
                        f"在任务 [{cleaned['lora_name']}] 下发现已存在【第 {latest_ep} Epoch】的完整断点！\n\n"
                        "• 点击【是】：改为接着历史进度继续训练 (Resume，强烈推荐)\n"
                        "• 点击【否】：按当前【全新训练】覆盖重新开始\n"
                        "• 点击【取消】：暂不启动，返回检查设置",
                    )
                    if choice is None:
                        return
                    if choice is True:
                        mode_code = "resume"
                        self.var_train_mode.set("resume")
                        self.refresh_resume_status()
            except Exception:
                pass

        self.save_local_config()
        (PROJECT_ROOT / "workspace" / ".pause_request").unlink(missing_ok=True)
        if adapter.engine_id == "fizgig":
            import train_fizgig_local

            f_slug = train_fizgig_local.safe_run_slug(cleaned["lora_name"])
            (PROJECT_ROOT / "workspace" / "fizgig_runs" / f_slug / "output" / ".pause_requested").unlink(missing_ok=True)

        subsets_manifest_path = None
        if multi_mode:
            safe_name = re.sub(r"[^a-zA-Z0-9_-]", "_", cleaned["lora_name"])
            subsets_manifest_path = (PROJECT_ROOT / "workspace" / f"{safe_name}_subsets.json").resolve()
            subsets_manifest_path.parent.mkdir(parents=True, exist_ok=True)
            subsets_manifest_path.write_text(json.dumps(self.subsets, indent=2, ensure_ascii=False), encoding="utf-8")

        gpu_idx = self._extract_gpu_device_id(self.var_gpu_device.get())
        cmd = build_engine_train_command(
            cleaned,
            mode_code,
            subsets_manifest_path,
            train_python=train_py,
            gpu_device=gpu_idx,
            model_family=adapter.model_family,
            engine_id=adapter.engine_id,
        )

        self.is_training = True
        self._active_train_engine_id = adapter.engine_id
        self._pause_requested = False
        self._user_stopped = False
        self.monitor.set_running_state(True)
        self.monitor.log(
            f"\n[{datetime.datetime.now().strftime('%H:%M:%S')}] 🚀 触发训练指令 ({adapter.display_name} · 模式: {mode_code})：\n"
            f"{' '.join(cmd)}\n" + "=" * 75 + "\n"
        )
        self.monitor.start_metrics_polling(reset_chart=(mode_code != "resume"))

        threading.Thread(target=self.run_subprocess_worker, args=(cmd,), daemon=True).start()

    def run_subprocess_worker(self, cmd: list):
        try:
            adapter = self._get_active_adapter()
            env = os.environ.copy()
            env["PYTHONUNBUFFERED"] = "1"
            env["PYTHONIOENCODING"] = "utf-8"
            env["PYTHONUTF8"] = "1"
            gpu_idx = self._extract_gpu_device_id(self.var_gpu_device.get())
            env.update(get_safe_ascii_cache_env(PROJECT_ROOT, gpu_idx))
            env["PYTHONPATH"] = build_runtime_pythonpath(
                adapter.get_trainer_dir(PROJECT_ROOT),
                PROJECT_ROOT,
                env.get("PYTHONPATH", ""),
                engine_id=adapter.engine_id,
            )

            self.process = subprocess.Popen(
                cmd,
                cwd=str(PROJECT_ROOT),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                env=env,
                creationflags=NO_WINDOW,
            )

            for line in iter(self.process.stdout.readline, ""):
                if line:
                    self._enqueue_ui(lambda l=line: self.monitor.log(l))

            self.process.stdout.close()
            rc = self.process.wait()
            self._enqueue_ui(lambda code=rc: self.training_finished(code))
        except Exception as err:
            self._enqueue_ui(lambda e=err: self.monitor.log(f"\n❌ 运行异常崩溃: {e}\n"))
            self._enqueue_ui(lambda: self.training_finished(-1))

    def pause_and_save_training(self):
        if not self.is_training:
            return
        self._pause_requested = True
        request_graceful_pause(PROJECT_ROOT / "workspace")
        eng_id = getattr(self, "_active_train_engine_id", self._get_active_adapter().engine_id)
        if eng_id == "fizgig":
            try:
                import train_fizgig_local

                f_slug = train_fizgig_local.safe_run_slug(self.var_lora_name.get().strip() or "my_anima_lora")
                fiz_pause = PROJECT_ROOT / "workspace" / "fizgig_runs" / f_slug / "output" / ".pause_requested"
                fiz_pause.parent.mkdir(parents=True, exist_ok=True)
                fiz_pause.write_text("pause", encoding="utf-8")
            except Exception:
                pass
        self.monitor.set_pause_pending()
        wait_unit = "当前 Epoch" if eng_id == "fizgig" else "当前步"
        self.monitor.log(f"\n⏳ [安全暂停指令已下发] 正在等待{wait_unit}计算完成并完整保存断点，请勿强行关窗...\n")

    def stop_training(self):
        if not self.is_training or self.process is None:
            return
        if not messagebox.askyesno("确认强制终止", "强制终止会立即杀死训练进程！建议改用【保存当前进度并暂停】。\n确定仍要强行结束吗？"):
            return
        self._user_stopped = True
        self.monitor.log("\n⏹ 正在强制终止训练进程树...\n")
        try:
            force_kill_process_tree(self.process.pid)
        except Exception as err:
            self.monitor.log(f"⚠️ 结束进程异常: {err}\n")

    def training_finished(self, returncode: int):
        self.is_training = False
        self.process = None
        self.monitor.stop_metrics_polling()
        self.monitor.set_running_state(False)
        self.monitor.load_history_metrics(silent=True)

        lora_name = self.var_lora_name.get().strip() or "my_moss_lora"
        output_dir = self.var_output_dir.get().strip() or str((PROJECT_ROOT / "output").resolve())

        if self._pause_requested:
            self._pause_requested = False
            self.monitor.log("\n✅ [已安全保存并暂停] 下次选择【断点续炼 (Resume)】即可接着继续训练！\n")
            self.refresh_resume_status()
            messagebox.showinfo("⏸️ 已安全保存进度", "当前步检查点与状态已完整保存！随时可在【📂 数据与续炼】选 Resume 接着练。")
        elif self._user_stopped:
            self._user_stopped = False
            eng_id = getattr(self, "_active_train_engine_id", self._get_active_adapter().engine_id)
            rescued = rescue_latest_weights(
                lora_name,
                output_dir,
                self.var_comfy_dir.get().strip(),
                bool(self.var_copy_comfy.get()),
                engine_id=eng_id,
            )
            unit_lbl = "Epoch" if eng_id == "fizgig" else "步"
            msg = f"⏹ 训练已被用户强制中断（已抢救至第 {rescued} {unit_lbl}权重）。" if rescued else "⏹ 训练已被用户强制中断。"
            self.monitor.log(f"\n{msg}\n")
            self.refresh_resume_status()
        elif returncode == 0:
            self.monitor.log("\n🎉 [任务圆满完成] 成品 LoRA 与合并格式已自动同步到输出归档文件夹！\n")
            self.refresh_resume_status()
            messagebox.showinfo("🎉 训练圆满完成", f"任务 [{lora_name}] 训练与成品导出已完成！")
        else:
            self.monitor.log(f"\n❌ 训练进程异常退出 (Exit Code={returncode})，请检查控制台末尾报错。\n")
            messagebox.showerror("训练异常结束", f"训练进程退出码：{returncode}\n请查看右侧终端日志排查问题，或到【📖 指南与工具】查看排障矩阵。")

    # ==================== 任务档案管理（每 LoRA 独立本地 + 云端配置） ====================
    def _bind_dirty_check_traces(self):
        """为所有配置变量挂载轻量防抖脏检查监听。"""
        tracked_vars = [
            self.var_data_dir, self.var_multi_subset, self.var_comfy_dir, self.var_output_dir,
            self.var_lora_name, self.var_trigger, self.var_transformer_path, self.var_text_encoder_path,
            self.var_vae_path, self.var_copy_comfy, self.var_precision, self.var_base_precision,
            self.var_vram_preset, self.var_resolution, self.var_text_device, self.var_vae_device,
            self.var_algo, self.var_dora, self.var_target_preset, self.var_loraplus_ratio,
            self.var_rank, self.var_alpha, self.var_lr, self.var_repeats, self.var_epochs,
            self.var_steps, self.var_save_every, self.var_grad_acc, self.var_timestep_mu,
            self.var_tune, self.var_lokr_factor, self.var_lokr_full_matrix, self.var_lokr_decompose_both,
            self.var_train_norms, self.var_rank_dropout, self.var_module_dropout, self.var_input_dropout,
            self.var_optimizer, self.var_lr_scheduler, self.var_warmup_steps, self.var_weight_decay,
            self.var_wd_rules, self.var_ema, self.var_timestep, self.var_timestep_mu_end, self.var_timestep_slide_window, self.var_text_drop, self.var_flip,
            self.var_seed, self.var_save_format,
            self.var_caption_template, self.var_caption_p_nl, self.var_caption_variants,
            self.var_int8_compute, self.var_compile_mode, self.var_step_release,
            self.var_sample_every, self.var_sample_prompt,
            self.var_teacher_mode, self.var_distill_weight, self.var_resample,
            self.var_background, self.var_tlora_min_rank, self.var_tlora_alpha,
            self.var_train_mode, self.var_resume_path,
            self.var_kaggle_username, self.var_kaggle_dataset_slug, self.var_kaggle_kernel_slug,
            self.var_kaggle_accelerator, self.var_kaggle_variant, self.var_kaggle_base_quant,
            self.var_kaggle_dataset_source, self.var_external_dataset_url, self.var_hf_dataset_repo,
            self.var_hf_dataset_subdir, self.var_hf_upload_local, self.var_r2_account_id,
            self.var_r2_bucket, self.var_r2_prefix, self.var_r2_access_key_id,
            self.var_kaggle_max_run_min, self.var_kaggle_keep_resume, self.var_kaggle_pull_scope,
            self.var_target_compute, self.var_manual_img_count,
            self.var_model_family, self.var_engine_id,
        ]
        for var in tracked_vars:
            var.trace_add("write", lambda *_: self._schedule_dirty_check())

    def _schedule_dirty_check(self):
        if getattr(self, "_suppress_var_traces", False) or getattr(self, "_closing", False):
            return
        dirty_job = getattr(self, "_dirty_check_job", None)
        if dirty_job is not None:
            try:
                self.root.after_cancel(dirty_job)
            except Exception:
                pass
        if hasattr(self, "root") and not self._closing:
            self._dirty_check_job = self._schedule_after(150, self._update_active_profile_bar)

    def has_unsaved_profile_changes(self) -> bool:
        return self.profile_ctrl.has_unsaved_profile_changes()

    def _confirm_unsaved_profile_before_switch(self) -> bool:
        return self.profile_ctrl.confirm_unsaved_profile_before_switch()

    def _update_active_profile_bar(self):
        return self.profile_ctrl.update_active_profile_bar()

    @staticmethod
    def _format_quick_choice_label(record: dict) -> str:
        return ProfileController.format_quick_choice_label(record)

    def _sync_quick_profile_combobox(self, all_records: list):
        return self.profile_ctrl.sync_quick_profile_combobox(all_records)

    def _restore_active_profile_state(self):
        return self.profile_ctrl.restore_active_profile_state()

    def _resolve_profile_category_filter_key(self) -> str:
        return self.profile_ctrl.resolve_profile_category_filter_key()

    def _resolve_profile_family_filter_key(self) -> str:
        return self.profile_ctrl.resolve_profile_family_filter_key()

    def refresh_profile_list(self, select_id: str = None):
        return self.profile_ctrl.refresh_profile_list(select_id=select_id)

    def reset_profile_filters(self):
        return self.profile_ctrl.reset_profile_filters()

    def _get_selected_profile_id(self) -> str:
        return self.profile_ctrl.get_selected_profile_id()

    def _find_cached_profile(self, profile_id: str):
        return self.profile_ctrl.find_cached_profile(profile_id)

    def _render_profile_kaggle_projects(self, record):
        return self.profile_ctrl.render_profile_kaggle_projects(record)

    def _render_profile_detail(self, record):
        return self.profile_ctrl.render_profile_detail(record)

    def on_profile_tree_select(self):
        return self.profile_ctrl.on_profile_tree_select()

    def apply_config_dict(
        self,
        cfg: dict,
        *,
        preserve_missing_env_paths: bool = True,
        preset_id: str = None,
        clear_ephemeral_r2_url: bool = True,
    ):
        """将任务配置字典原子化回填到全部本地/云端控件，并在结束时统一刷新联动面板。"""
        clean_cfg = sanitize_profile_config(cfg)
        target_fam = clean_cfg.get("model_family", DEFAULT_MODEL_FAMILY)
        target_eng = clean_cfg.get("engine", DEFAULT_ENGINE_ID)
        if target_fam != self.active_adapter.model_family or target_eng != self.active_adapter.engine_id:
            self.engine_ctrl.switch_engine(target_fam, target_eng, silent=True, skip_profile_guard=True)
        if preserve_missing_env_paths:
            cur_raw = self._collect_raw_params()
            if not clean_cfg.get("comfy_models_dir") or not os.path.exists(clean_cfg["comfy_models_dir"]):
                if cur_raw.get("comfy_models_dir") and os.path.exists(cur_raw["comfy_models_dir"]):
                    clean_cfg["comfy_models_dir"] = cur_raw["comfy_models_dir"]
            for model_key in ("transformer_path", "text_encoder_path", "vae_path"):
                val = clean_cfg.get(model_key, "")
                if (not val or not Path(val).is_file()) and cur_raw.get(model_key) and Path(cur_raw[model_key]).is_file():
                    clean_cfg[model_key] = cur_raw[model_key]
            if not clean_cfg.get("output_dir"):
                clean_cfg["output_dir"] = cur_raw.get("output_dir") or str((PROJECT_ROOT / "output").resolve())
            for acct_key in ("kaggle_username", "r2_account_id", "r2_bucket", "r2_access_key_id"):
                if not clean_cfg.get(acct_key) and cur_raw.get(acct_key):
                    clean_cfg[acct_key] = cur_raw[acct_key]

        default_dataset_dir = str((PROJECT_ROOT / "dataset").resolve())
        self._suppress_var_traces = True
        try:
            self.var_data_dir.set(clean_cfg.get("data_dir") or default_dataset_dir)
            self.var_multi_subset.set(bool(clean_cfg.get("multi_subset", False)))
            raw_subs = clean_cfg.get("subsets", [])
            if isinstance(raw_subs, list) and len(raw_subs) > 0:
                self.subsets = [dict(x) for x in raw_subs if isinstance(x, dict)]
            else:
                self.subsets = [
                    {
                        "name": "main_dataset",
                        "path": self.var_data_dir.get(),
                        "repeats": int(float(clean_cfg.get("repeats", "6") or 6)),
                        "trigger": clean_cfg.get("trigger_word", ""),
                        "enabled": True,
                    }
                ]

            self.var_comfy_dir.set(clean_cfg.get("comfy_models_dir", ""))
            self.var_output_dir.set(clean_cfg.get("output_dir") or str((PROJECT_ROOT / "output").resolve()))
            self.var_lora_name.set(clean_cfg.get("lora_name", "my_moss_lora"))
            self.var_trigger.set(clean_cfg.get("trigger_word", ""))
            self.var_transformer_path.set(clean_cfg.get("transformer_path", ""))
            self.var_text_encoder_path.set(clean_cfg.get("text_encoder_path", ""))
            self.var_vae_path.set(clean_cfg.get("vae_path", ""))
            self.var_copy_comfy.set(bool(clean_cfg.get("copy_to_comfy_loras", False)))

            self.var_precision.set(clean_cfg.get("precision", "bf16"))
            self.var_base_precision.set(clean_cfg.get("base_precision", "auto"))
            self.var_vram_preset.set(clean_cfg.get("vram_preset", "auto"))
            self.var_resolution.set(str(clean_cfg.get("resolution", "1024")))
            self.var_text_device.set(clean_cfg.get("text_device", "cpu"))
            self.var_vae_device.set(clean_cfg.get("vae_device", "cuda"))
            self.var_algo.set(clean_cfg.get("algo", "lora"))
            self.var_dora.set(bool(clean_cfg.get("dora", False)))
            self.var_target_preset.set(clean_cfg.get("target_preset", "attn-mlp"))
            self.var_loraplus_ratio.set(str(clean_cfg.get("loraplus_ratio", "1.0")))
            self.var_rank.set(str(clean_cfg.get("rank", "32")))
            self.var_alpha.set(str(clean_cfg.get("alpha", "32.0")))
            self.var_lr.set(str(clean_cfg.get("lr", "1e-4")))
            self.var_repeats.set(str(clean_cfg.get("repeats", "6")))
            self.var_epochs.set(str(clean_cfg.get("epochs", "4")))
            self.var_steps.set(str(clean_cfg.get("steps", "600")))
            self.var_save_every.set(str(clean_cfg.get("save_every", "100")))
            self.var_grad_acc.set(str(clean_cfg.get("grad_acc", "1")))
            self.var_timestep_mu.set(str(clean_cfg.get("timestep_mu", "-0.85")))
            self.var_tune.set(clean_cfg.get("tune", "off"))

            self.var_lokr_factor.set(str(clean_cfg.get("lokr_factor", ADVANCED_DEFAULTS["lokr_factor"])))
            self.var_lokr_full_matrix.set(bool(clean_cfg.get("lokr_full_matrix", ADVANCED_DEFAULTS["lokr_full_matrix"])))
            self.var_lokr_decompose_both.set(bool(clean_cfg.get("lokr_decompose_both", ADVANCED_DEFAULTS["lokr_decompose_both"])))
            self.var_train_norms.set(bool(clean_cfg.get("train_norms", ADVANCED_DEFAULTS["train_norms"])))
            self.var_rank_dropout.set(str(clean_cfg.get("rank_dropout", ADVANCED_DEFAULTS["rank_dropout"])))
            self.var_module_dropout.set(str(clean_cfg.get("module_dropout", ADVANCED_DEFAULTS["module_dropout"])))
            self.var_input_dropout.set(str(clean_cfg.get("input_dropout", ADVANCED_DEFAULTS["input_dropout"])))
            self.var_optimizer.set(str(clean_cfg.get("optimizer", ADVANCED_DEFAULTS["optimizer"])))
            self.var_lr_scheduler.set(str(clean_cfg.get("lr_scheduler", ADVANCED_DEFAULTS["lr_scheduler"])))
            self.var_warmup_steps.set(str(clean_cfg.get("warmup_steps", ADVANCED_DEFAULTS["warmup_steps"])))
            self.var_weight_decay.set(str(clean_cfg.get("weight_decay", ADVANCED_DEFAULTS["weight_decay"])))
            self.var_wd_rules.set(str(clean_cfg.get("wd_rules", ADVANCED_DEFAULTS["wd_rules"])))
            self.var_ema.set(str(clean_cfg.get("ema", ADVANCED_DEFAULTS["ema"])))
            self.var_timestep.set(str(clean_cfg.get("timestep", ADVANCED_DEFAULTS["timestep"])))
            if hasattr(self, "var_timestep_mu_end"):
                self.var_timestep_mu_end.set(str(clean_cfg.get("timestep_mu_end", ADVANCED_DEFAULTS["timestep_mu_end"])))
            if hasattr(self, "var_timestep_slide_window"):
                self.var_timestep_slide_window.set(str(clean_cfg.get("timestep_slide_window", ADVANCED_DEFAULTS["timestep_slide_window"])))
            self.var_text_drop.set(str(clean_cfg.get("text_drop", ADVANCED_DEFAULTS["text_drop"])))
            self.var_flip.set(bool(clean_cfg.get("flip", ADVANCED_DEFAULTS["flip"])))
            self.var_seed.set(str(clean_cfg.get("seed", ADVANCED_DEFAULTS["seed"])))
            self.var_save_format.set(str(clean_cfg.get("save_format", ADVANCED_DEFAULTS["save_format"])))
            self.var_caption_template.set(str(clean_cfg.get("caption_template", ADVANCED_DEFAULTS["caption_template"])))
            self.var_caption_p_nl.set(str(clean_cfg.get("caption_p_nl", ADVANCED_DEFAULTS["caption_p_nl"])))
            self.var_caption_variants.set(str(clean_cfg.get("caption_variants", ADVANCED_DEFAULTS["caption_variants"])))
            self.var_int8_compute.set(bool(clean_cfg.get("int8_compute", ADVANCED_DEFAULTS["int8_compute"])))
            self.var_compile_mode.set(str(clean_cfg.get("compile_mode", ADVANCED_DEFAULTS["compile_mode"])))
            self.var_step_release.set(str(clean_cfg.get("step_release", ADVANCED_DEFAULTS["step_release"])))
            self.var_sample_every.set(str(clean_cfg.get("sample_every", ADVANCED_DEFAULTS["sample_every"])))
            self.var_sample_prompt.set(str(clean_cfg.get("sample_prompt", ADVANCED_DEFAULTS["sample_prompt"])))
            self.var_teacher_mode.set(str(clean_cfg.get("teacher_mode", ADVANCED_DEFAULTS["teacher_mode"])))
            self.var_distill_weight.set(str(clean_cfg.get("distill_weight", ADVANCED_DEFAULTS["distill_weight"])))
            if hasattr(self, "var_resample"):
                self.var_resample.set(str(clean_cfg.get("resample", ADVANCED_DEFAULTS["resample"])))
            if hasattr(self, "var_background"):
                self.var_background.set(str(clean_cfg.get("background", ADVANCED_DEFAULTS["background"])))
            if hasattr(self, "var_tlora_min_rank"):
                self.var_tlora_min_rank.set(str(clean_cfg.get("tlora_min_rank", ADVANCED_DEFAULTS["tlora_min_rank"])))
            if hasattr(self, "var_tlora_alpha"):
                self.var_tlora_alpha.set(str(clean_cfg.get("tlora_alpha", ADVANCED_DEFAULTS["tlora_alpha"])))

            self.var_train_mode.set(clean_cfg.get("train_mode", "fresh"))
            self.var_resume_path.set(clean_cfg.get("resume_path", ""))

            self.var_kaggle_username.set(clean_cfg.get("kaggle_username", ""))
            self.var_kaggle_dataset_slug.set(clean_cfg.get("kaggle_dataset_slug", ""))
            self.var_kaggle_kernel_slug.set(clean_cfg.get("kaggle_kernel_slug", ""))
            self.var_kaggle_accelerator.set(clean_cfg.get("kaggle_accelerator", "NvidiaTeslaT4"))
            self.var_kaggle_variant.set(clean_cfg.get("kaggle_variant", "heal"))
            self.var_kaggle_base_quant.set(clean_cfg.get("kaggle_base_quant", "auto"))
            self.var_kaggle_dataset_source.set(clean_cfg.get("kaggle_dataset_source", "local"))
            self.var_external_dataset_url.set(clean_cfg.get("external_dataset_url", ""))
            self.var_hf_dataset_repo.set(clean_cfg.get("hf_dataset_repo", ""))
            self.var_hf_dataset_subdir.set(clean_cfg.get("hf_dataset_subdir", ""))
            self.var_hf_upload_local.set(bool(clean_cfg.get("hf_upload_local", True)))
            self.var_r2_account_id.set(clean_cfg.get("r2_account_id", ""))
            self.var_r2_bucket.set(clean_cfg.get("r2_bucket", ""))
            self.var_r2_prefix.set(clean_cfg.get("r2_prefix", "moss-datasets"))
            self.var_r2_access_key_id.set(clean_cfg.get("r2_access_key_id", ""))
            if clear_ephemeral_r2_url:
                self.var_r2_dataset_url.set("")
            self.var_kaggle_max_run_min.set(clean_cfg.get("kaggle_max_run_min", "540") or "540")
            self.var_kaggle_keep_resume.set(bool(clean_cfg.get("kaggle_keep_resume", False)))
            p_scope = str(clean_cfg.get("kaggle_pull_scope", "comfy") or "comfy").strip().lower()
            self.var_kaggle_pull_scope.set(p_scope if p_scope in ("comfy", "all_exports", "full") else "comfy")
            self.var_target_compute.set(clean_cfg.get("target_compute", "local"))
            self.var_manual_img_count.set(clean_cfg.get("manual_img_count", ""))
        finally:
            self._suppress_var_traces = False

        self._apply_subset_panel_visibility()
        self.refresh_subset_tree()
        self.on_dynamic_controls_changed()
        self.on_cloud_dataset_source_changed()
        self.on_target_compute_changed(silent=True, from_cloud_tab=True)
        self.update_dataset_stats()
        self.update_output_preview()
        self.refresh_resume_status(auto_align_arch=False)
        self.on_dynamic_controls_changed()
        self.recalculate_math()
        self.refresh_cloud_sync_summary()
        self.update_quick_status_summary()
        self.highlight_active_preset(preset_id or None)

    def load_profile_by_id(self, profile_id: str, *, switch_to_tab=None, skip_dirty_check: bool = False) -> bool:
        return self.profile_ctrl.load_profile_by_id(profile_id, switch_to_tab=switch_to_tab, skip_dirty_check=skip_dirty_check)

    def load_selected_profile(self, switch_to_tab=None):
        return self.profile_ctrl.load_selected_profile(switch_to_tab=switch_to_tab)

    def _on_quick_profile_selected(self, _event=None):
        return self.profile_ctrl.on_quick_profile_selected(_event)

    def save_active_profile(self, silent: bool = False) -> bool:
        return self.profile_ctrl.save_active_profile(silent=silent)

    def save_current_to_selected_profile(self):
        return self.profile_ctrl.save_current_to_selected_profile()

    def _collect_support_context(self) -> dict:
        """采集脱敏后的当前运行时上下文用于崩溃/排障导出。"""
        adapter = getattr(self, "active_adapter", None)
        return {
            "model_family": getattr(adapter, "model_family", ""),
            "engine_id": getattr(adapter, "engine_id", ""),
            "train_python": self.var_train_python.get().strip() if hasattr(self, "var_train_python") else "",
            "is_training": bool(getattr(self, "is_training", False)),
            "cloud_busy": bool(getattr(self, "_cloud_busy", False)),
            "active_profile_id": str(getattr(self, "active_profile_id", "") or ""),
        }

    def _export_doctor_report_ui(self, body_text: str, raw_rep: dict, engine_id: str, py_exe: str, parent_dlg=None):
        """打开保存对话框将本次硬件诊断报告导出为 TXT 或 JSON 文件。"""
        import datetime as _dt

        stamp = _dt.datetime.now().strftime("%Y%m%d_%H%M%S")
        out_path = filedialog.asksaveasfilename(
            parent=parent_dlg or self.root,
            title="导出硬件诊断报告",
            initialdir=str(get_logs_dir(PROJECT_ROOT)),
            initialfile=f"lohnaz_doctor_{engine_id}_{stamp}.txt",
            defaultextension=".txt",
            filetypes=[
                ("文本诊断报告 (*.txt)", "*.txt"),
                ("JSON 结构化报告 (*.json)", "*.json"),
            ],
        )
        if not out_path:
            return
        try:
            saved = export_doctor_report(
                body_text,
                raw_rep,
                Path(out_path),
                engine_id=engine_id,
                python_exe=py_exe,
                project_root=PROJECT_ROOT,
            )
            log_app_event("INFO", f"已导出硬件诊断报告: {saved}")
            messagebox.showinfo("导出成功", f"硬件诊断报告已导出至：\n{saved}", parent=parent_dlg or self.root)
        except Exception as err:
            log_app_event("ERROR", f"导出硬件诊断报告失败: {err}", exc_info=True)
            messagebox.showerror("导出失败", str(err), parent=parent_dlg or self.root)

    def _trigger_toolchain_install_ui(self, missing_info: dict, parent_dlg=None):
        """确认后拉起管理员提权窗口一键安装缺失的系统 MSVC / Win11 SDK / CUDA Toolkit。"""
        items = []
        if missing_info.get("needs_msvc"):
            items.append("• Visual Studio 2022 Build Tools (MSVC C++ 桌面工具链)")
        if missing_info.get("needs_win_sdk") or missing_info.get("needs_msvc"):
            items.append("• Windows 11 SDK (独立官方包 Microsoft.WindowsSDK.10.0.22621)")
        if missing_info.get("needs_cuda_toolkit"):
            items.append(f"• NVIDIA CUDA Toolkit ({missing_info.get('torch_cuda') or '最新版'})")
        if not items:
            messagebox.showinfo("已就绪", "未检测到需要补装的系统编译器组件。", parent=parent_dlg or self.root)
            return

        proceed = messagebox.askyesno(
            "一键补装系统编译工具链",
            "检测到系统级 C++/CUDA 编译工具链缺失：\n"
            + "\n".join(items)
            + "\n\n注意：Windows 独立组件由系统管理员权限安装，预计占用约 10~13 GB 磁盘空间。\n"
            "点击「是」将弹出系统 UAC 提权窗口并自动调用 winget 完成安装。\n"
            "安装完成后请重启 Lohnaz Trainer 再执行一次硬件诊断。",
            parent=parent_dlg or self.root,
        )
        if not proceed:
            return

        res = launch_elevated_toolchain_installer(missing_info, project_root=PROJECT_ROOT)
        if res.get("ok"):
            self.monitor.log(f"[系统工具链] 已启动管理员自动安装脚本：{res.get('script_path')}\n")
            messagebox.showinfo(
                "已拉起安装程序",
                "已打开管理员 PowerShell 安装窗口。\n请等待该窗口内安装全部完成并按提示关闭后，重启 Lohnaz Trainer 再复检。",
                parent=parent_dlg or self.root,
            )
        else:
            self.monitor.log(f"❌ [系统工具链] 拉起管理员安装失败：{res.get('error')}\n")
            messagebox.showerror(
                "未能启动提权安装",
                f"{res.get('error')}\n\n脚本已保存至：{res.get('script_path')}\n你也可以右键使用管理员 PowerShell 手动运行该脚本。",
                parent=parent_dlg or self.root,
            )

    def export_diagnostic_bundle_ui(self, *, extra_error_text: str = "", parent_dlg=None):
        """一键导出脱敏排障日志包 (.zip)，包含运行日志、报错日志、崩溃报告、控制台输出与最新诊断结果。"""
        import datetime as _dt

        stamp = _dt.datetime.now().strftime("%Y%m%d_%H%M%S")
        out_zip = filedialog.asksaveasfilename(
            parent=parent_dlg or self.root,
            title="导出脱敏排障日志包 (.zip)",
            initialdir=str(get_logs_dir(PROJECT_ROOT)),
            initialfile=f"lohnaz_support_bundle_{stamp}.zip",
            defaultextension=".zip",
            filetypes=[("ZIP 排障诊断包 (*.zip)", "*.zip")],
        )
        if not out_zip:
            return
        try:
            monitor_txt = self.monitor.get_console_text() if hasattr(self, "monitor") and self.monitor else ""
            last_doc = getattr(self, "_last_doctor_result", None) or {}
            saved = export_diagnostic_bundle(
                Path(out_zip),
                project_root=PROJECT_ROOT,
                app_context=self._collect_support_context(),
                monitor_text=monitor_txt,
                extra_error_text=extra_error_text,
                latest_doctor_text=last_doc.get("text", ""),
                latest_doctor_raw=last_doc.get("raw") or {},
            )
            log_app_event("INFO", f"已导出脱敏排障日志包: {saved}")
            messagebox.showinfo(
                "导出成功",
                f"排障诊断包已生成（已自动脱敏 HF/Kaggle/R2 等全部敏感密钥）：\n{saved}\n\n可直接发送给开发者定位修复问题。",
                parent=parent_dlg or self.root,
            )
        except Exception as err:
            log_app_event("ERROR", f"导出排障包失败: {err}", exc_info=True)
            messagebox.showerror("导出失败", str(err), parent=parent_dlg or self.root)

    def open_runtime_logs_viewer(self):
        """查看最近的运行日志 (logs/app.log) 与错误日志 (logs/errors.log)，支持导出排障包。"""
        logs_dir = get_logs_dir(PROJECT_ROOT)
        sections = []
        for label, fname in (
            ("=== 最近错误与崩溃记录 (errors.log) ===", "errors.log"),
            ("=== 最近运行日志 (app.log 末尾 300 行) ===", "app.log"),
        ):
            fpath = logs_dir / fname
            sections.append(label)
            if fpath.is_file():
                try:
                    raw_lines = sanitize_log_text(fpath.read_text(encoding="utf-8", errors="replace")).splitlines()
                    tail = "\n".join(raw_lines[-300:]) if raw_lines else "（空）"
                    sections.append(tail)
                except Exception as err:
                    sections.append(f"读取失败: {err}")
            else:
                sections.append("（暂无记录）")
            sections.append("")

        crash_dir = logs_dir / "crash_reports"
        if crash_dir.is_dir():
            cfiles = sorted((p for p in crash_dir.glob("crash_*.txt") if p.is_file()), key=lambda p: p.stat().st_mtime, reverse=True)
            sections.append(f"=== 崩溃报告数量: {len(cfiles)} 份 (logs/crash_reports/) ===")
            for cf in cfiles[:5]:
                sections.append(f"  • {cf.name}")

        body = "\n".join(sections).strip()
        show_text_viewer_dialog(
            self.root,
            "Lohnaz Trainer 运行日志与报错记录",
            f"日志目录：{logs_dir}",
            self.accent_blue,
            body,
            size=(860, 600),
            extra_buttons=[
                ("📦 导出排障日志包 (.zip)", self.accent_yellow, lambda d=None: self.export_diagnostic_bundle_ui(parent_dlg=d)),
                ("📂 打开日志目录", self.accent_green, lambda _d=None: open_in_explorer(str(logs_dir))),
            ],
        )

    def _show_uncaught_error_ui(self, summary: str, tb_txt: str, crash_path):
        """在主线程中安全弹出未捕获全局异常/后台线程异常报告窗（忽略测试关闭中窗口）。"""
        if getattr(self, "_closing", False):
            return
        try:
            if not self.root.winfo_exists():
                return
        except Exception:
            return
        try:
            if hasattr(self, "monitor") and self.monitor is not None:
                self.monitor.log(f"❌ [未捕获异常] {summary}\n{tb_txt}\n")
        except Exception:
            pass
        show_error_report_dialog(
            self.root,
            "捕获到未处理异常",
            summary,
            tb_txt,
            crash_path=str(crash_path or ""),
            on_export_bundle=lambda **kw: self.export_diagnostic_bundle_ui(**kw),
        )

    def _handle_tk_callback_exception(self, exc, val, tb):
        """兜底捕获 Tkinter UI 回调中未处理异常，自动记录崩溃报告并弹出可一键导出排障包的报错窗。"""
        if exc is KeyboardInterrupt or (isinstance(exc, type) and issubclass(exc, SystemExit)):
            return
        err_text = sanitize_log_text("".join(traceback.format_exception(exc, val, tb)))
        crash_path = ""
        try:
            crash_path = str(
                record_crash_report(
                    exc,
                    val,
                    tb,
                    context=self._collect_support_context(),
                    source="tk.report_callback_exception",
                    project_root=PROJECT_ROOT,
                )
            )
        except Exception:
            pass
        try:
            if hasattr(self, "monitor") and self.monitor is not None:
                self.monitor.log(f"❌ [界面回调异常]\n{err_text}\n")
        except Exception:
            pass
        try:
            if not getattr(self, "_closing", False) and self.root.winfo_exists():
                show_error_report_dialog(
                    self.root,
                    "界面操作异常",
                    f"执行界面操作时发生异常：{sanitize_log_text(str(val))}",
                    err_text,
                    crash_path=crash_path,
                    on_export_bundle=lambda **kw: self.export_diagnostic_bundle_ui(**kw),
                )
        except Exception:
            pass

    def _create_themed_dialog(self, title: str, geometry: str) -> tk.Toplevel:
        dlg = tk.Toplevel(self.root)
        dlg.title(title)
        dlg.configure(bg=self.card_bg)
        dlg.transient(self.root)
        dlg.grab_set()
        dlg.geometry(geometry)
        icon_path = PROJECT_ROOT / "assets" / "moss_trainer.ico"
        if icon_path.exists():
            try:
                dlg.iconbitmap(str(icon_path))
            except Exception:
                pass
        apply_windows_dark_titlebar(dlg)
        return dlg

    def open_create_profile_dialog(self, default_source: str = "current"):
        return self.profile_ctrl.open_create_profile_dialog(default_source=default_source)

    def open_edit_profile_meta_dialog(self):
        return self.profile_ctrl.open_edit_profile_meta_dialog()

    def duplicate_selected_profile(self):
        return self.profile_ctrl.duplicate_selected_profile()

    def open_continue_profile_dialog(self):
        return self.profile_ctrl.open_continue_profile_dialog()

    def toggle_pin_selected_profile(self):
        return self.profile_ctrl.toggle_pin_selected_profile()

    def show_selected_profile_diff(self):
        return self.profile_ctrl.show_selected_profile_diff()

    def show_selected_profile_json(self):
        return self.profile_ctrl.show_selected_profile_json()

    def delete_selected_profile(self):
        return self.profile_ctrl.delete_selected_profile()

    def import_profile_dialog(self):
        return self.profile_ctrl.import_profile_dialog()

    def export_selected_profile_dialog(self):
        return self.profile_ctrl.export_selected_profile_dialog()

    def open_profiles_folder(self):
        return self.profile_ctrl.open_profiles_folder()

    def _record_active_profile_kaggle_project(
        self,
        *,
        kernel_id: str,
        url: str = "",
        lora_name: str = "",
        mode: str = "batch",
        accelerator: str = "",
        status: str = "PUSHED",
    ):
        return self.profile_ctrl.record_active_profile_kaggle_project(
            kernel_id=kernel_id,
            url=url,
            lora_name=lora_name,
            mode=mode,
            accelerator=accelerator,
            status=status,
        )

    def _remove_active_profile_kaggle_project_if_present(self, kernel_id: str):
        return self.profile_ctrl.remove_active_profile_kaggle_project_if_present(kernel_id)

    def _get_selected_profile_kaggle_project(self):
        return self.profile_ctrl.get_selected_profile_kaggle_project()

    def open_selected_profile_kaggle_project_url(self):
        return self.profile_ctrl.open_selected_profile_kaggle_project_url()

    def copy_selected_profile_kaggle_project_url(self):
        return self.profile_ctrl.copy_selected_profile_kaggle_project_url()

    def sync_selected_profile_kaggle_project_to_cloud(self):
        return self.profile_ctrl.sync_selected_profile_kaggle_project_to_cloud()

    def remove_selected_profile_kaggle_project_local(self):
        return self.profile_ctrl.remove_selected_profile_kaggle_project_local()

    def delete_selected_profile_kaggle_project_remote(self):
        return self.profile_ctrl.delete_selected_profile_kaggle_project_remote()


class _NullStdStream(io.TextIOBase):
    """Fallback text stream when run_gui() is invoked under pythonw.exe without a console."""

    encoding = "utf-8"
    errors = "ignore"

    def writable(self):
        return True

    def readable(self):
        return False

    def isatty(self):
        return False

    def write(self, s):
        return len(str(s)) if s is not None else 0

    def writelines(self, lines):
        return None

    def flush(self):
        return None


def run_gui():
    """启动桌面 GUI 控制台并记录未捕获崩溃日志到 workspace/gui_crash.log。"""
    was_windowless = sys.stdout is None and sys.stderr is None
    if sys.stdout is None:
        sys.stdout = _NullStdStream()
    if sys.stderr is None:
        sys.stderr = _NullStdStream()
    if was_windowless:
        os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    _configure_windows_shell_ui()
    try:
        root = tk.Tk()
        # 隐藏至首次布局与样式计算完毕后再显示，消除冷启动白屏闪烁
        root.withdraw()
        gui = ModernLocalTrainerGUI(root)
        root.update_idletasks()
        root.deiconify()
        apply_windows_titlebar_theme(root, gui.ui_theme)
        root.mainloop()
    except Exception:
        crash_log = PROJECT_ROOT / "workspace" / "gui_crash.log"
        crash_log.parent.mkdir(parents=True, exist_ok=True)
        crash_log.write_text(traceback.format_exc(), encoding="utf-8")
        try:
            messagebox.showerror("启动异常", f"界面初始化异常，崩溃详情已写入：\n{crash_log}\n\n{traceback.format_exc()}")
        except Exception:
            traceback.print_exc(file=sys.stderr)
        raise
