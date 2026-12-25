"""Fizgig engine adapters for Anima (2B) and Krea 2 (12.9B)."""

import re
import sys
from pathlib import Path
from typing import Optional

from ..config_store import PROJECT_ROOT
from ..env_manager import ENGINE_RUNTIME_SPECS
from ..model_downloader import get_model_catalog_for_family
from ..updater import ENGINE_REPOS, is_fizgig_ready
from .base import EngineCapabilities, ModelSlotSpec, TrainingEngineAdapter


class FizgigBaseAdapter(TrainingEngineAdapter):
    """Base adapter encapsulating shared Fizgig engine paths, runtime isolation, and CLI patterns."""

    @property
    def engine_id(self) -> str:
        return "fizgig"

    @property
    def repo_slug(self) -> str:
        return ENGINE_REPOS["fizgig"]

    @property
    def capabilities(self) -> EngineCapabilities:
        return EngineCapabilities(
            supports_token_packing=False,
            supports_jsonl_native=False,
            supports_multi_subset=True,
            supports_ddp=False,
            supports_training_share=True,
            supports_dual_gpu_cache=True,
            supports_slide_timestep=False,
            supports_power_ema=True,
            supports_teacher_distill=False,
            supports_dora=False,
            supports_lokr=True,
            supports_oft=False,
            supports_tlora=False,
            supports_repair_studio=True,
            supports_local_train=True,
            supports_cloud_kaggle=True,
            caption_paradigm="danbooru_tags" if self.model_family == "anima" else "natural_language",
            dataset_config_format="toml",
            supported_compute_targets=("local", "kaggle_t4x1", "kaggle_t4x2"),
        )

    def get_trainer_dir(self, project_root: Path = PROJECT_ROOT) -> Path:
        return Path(project_root) / "Fizgig"

    def is_installed(self, project_root: Path = PROJECT_ROOT) -> bool:
        return is_fizgig_ready(self.get_trainer_dir(project_root))

    def get_runtime_requirements(self) -> dict:
        return dict(ENGINE_RUNTIME_SPECS["fizgig"])

    def get_preset_by_id(self, preset_id: str) -> Optional[dict]:
        for p in self.get_presets():
            if p["id"] == preset_id:
                return p
        return None

    def resolve_preset_for_target(self, preset_id: str, target_compute: str = "local") -> tuple:
        p = self.get_preset_by_id(preset_id)
        if not p:
            raise ValueError(f"未找到预设：{preset_id}")
        vals = dict(p["values"])
        notes = []
        if str(target_compute or "").lower() == "kaggle_t4x2":
            vals["active_gpus"] = 2
            notes.append("已开启双 T4 Training Share 分片并行训练模式")
        return vals, notes

    def estimate_exposure_and_steps(self, **kwargs) -> dict:
        repeats = max(1, int(kwargs.get("repeats", 1) or 1))
        epochs = max(1, int(kwargs.get("epochs", 1) or 1))
        grad_acc = max(1, int(kwargs.get("grad_acc", 1) or 1))
        active_gpus = max(1, int(kwargs.get("active_gpus", 1) or 1))
        img_count = int(kwargs.get("img_count", 0) or 0)
        if img_count <= 0 and kwargs.get("data_dir"):
            ds_p = Path(str(kwargs["data_dir"]))
            if ds_p.is_dir():
                exts = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
                img_count = sum(1 for f in ds_p.rglob("*") if f.is_file() and f.suffix.lower() in exts)
        eff_batch = max(1, grad_acc * active_gpus)
        total_exposures = max(0, img_count) * repeats * epochs
        rec_steps = max(100, (total_exposures + eff_batch - 1) // eff_batch) if total_exposures > 0 else 400
        return {
            "img_count": img_count,
            "total_exposures": total_exposures,
            "eff_batch": eff_batch,
            "recommended_steps": rec_steps,
            "recommended_min_steps": max(100, rec_steps // 2),
        }

    def build_local_command(
        self,
        cleaned: dict,
        mode_code: str,
        subsets_manifest_path=None,
        train_python: str = "",
        gpu_device: str = "",
    ) -> list:
        py = str(train_python or sys.executable)
        script = str((PROJECT_ROOT / "train_fizgig_local.py").resolve())
        cmd = [
            py,
            "-u",
            script,
            "--family",
            self.model_family,
            "--mode",
            str(mode_code or "fresh"),
            "--data_dir",
            str(cleaned.get("data_dir", "")),
            "--output_dir",
            str(cleaned.get("output_dir", "")),
            "--lora_name",
            str(cleaned.get("lora_name", "my_anima_lora")),
            "--trigger_word",
            str(cleaned.get("trigger_word", "")),
            "--repeats",
            str(cleaned.get("repeats", 1)),
            "--epochs",
            str(cleaned.get("epochs", 12)),
            "--steps",
            str(cleaned.get("steps", 0)),
            "--save_every",
            str(cleaned.get("save_every", 2)),
            "--rank",
            str(cleaned.get("rank", 16)),
            "--alpha",
            str(cleaned.get("alpha", 16)),
            "--algo",
            str(cleaned.get("algo", "lora")),
            "--lokr_factor",
            str(cleaned.get("lokr_factor", 8)),
            "--lr",
            str(cleaned.get("lr", "1e-4")),
            "--optimizer",
            str(cleaned.get("optimizer", "adamw")),
            "--lr_scheduler",
            str(cleaned.get("lr_scheduler", "constant")),
            "--warmup_steps",
            str(cleaned.get("warmup_steps", 0)),
            "--grad_acc",
            str(cleaned.get("grad_acc", 1)),
            "--ema",
            str(cleaned.get("ema", "0.98")),
            "--precision",
            str(cleaned.get("precision", "bf16")),
            "--resolution",
            str(cleaned.get("resolution", 1024)),
            "--seed",
            str(cleaned.get("seed", 42)),
            "--compile_mode",
            str(cleaned.get("compile_mode", "auto")),
            "--active_gpus",
            str(cleaned.get("active_gpus", 1)),
            "--sample_every",
            str(cleaned.get("sample_every", 0)),
        ]
        if str(cleaned.get("sample_prompt", "")).strip():
            cmd.extend(["--sample_prompt", str(cleaned["sample_prompt"]).strip()])
        for flag, key in (
            ("--transformer_path", "transformer_path"),
            ("--text_encoder_path", "text_encoder_path"),
            ("--vae_path", "vae_path"),
            ("--speed_lora_path", "speed_lora_path"),
            ("--comfy_models_dir", "comfy_models_dir"),
        ):
            val = str(cleaned.get(key, "") or "").strip()
            if val:
                cmd.extend([flag, val])
        if cleaned.get("copy_to_comfy_loras"):
            cmd.append("--copy_to_comfy_loras")

        resume_p = str(cleaned.get("resume_path", "") or "").strip()
        if mode_code == "resume" and resume_p:
            if Path(resume_p).is_file() and resume_p.lower().endswith(".safetensors"):
                idx = cmd.index("--mode")
                cmd[idx + 1] = "init_from"
                cmd.extend(["--init_from", resume_p])
            else:
                cmd.extend(["--resume_from", resume_p])
        elif mode_code == "init_from" and resume_p:
            cmd.extend(["--init_from", resume_p])

        if subsets_manifest_path:
            cmd.extend(["--subsets_manifest", str(subsets_manifest_path)])
        if gpu_device and str(gpu_device).lower() not in ("auto", "all"):
            cmd.extend(["--gpu_device", str(gpu_device)])
        return cmd

    def build_cloud_payload(self, cfg: dict) -> dict:
        payload = dict(cfg or {})
        payload["engine"] = "fizgig"
        payload["model_family"] = self.model_family
        return payload

    def get_cloud_entrypoint_script(self, project_root: Path = PROJECT_ROOT) -> Path:
        return Path(project_root) / "train_fizgig_cloud.py"

    def parse_log_line(self, line: str) -> Optional[dict]:
        txt = str(line or "")
        m_ep = re.search(
            r"epoch\s+(\d+)/(\d+).*?avr_loss=([0-9]+(?:\.[0-9]+)?).*?step=(\d+)(?:.*?([0-9]+(?:\.[0-9]+)?)s/step)?(?:.*?lr=([0-9]+(?:\.[0-9]+)?(?:[eE][+-]?\d+)?))?",
            txt,
            re.I,
        )
        if m_ep:
            out = {
                "epoch": int(m_ep.group(1)),
                "total_epochs": int(m_ep.group(2)),
                "loss": float(m_ep.group(3)),
                "step": int(m_ep.group(4)),
            }
            if m_ep.group(5):
                out["step_time"] = float(m_ep.group(5))
            if m_ep.group(6):
                out["lr"] = float(m_ep.group(6))
            return out
        m = re.search(r"step\s+(\d+)\s*/\s*(\d+).*?loss[=:\s]+([0-9]+(?:\.[0-9]+)?)", txt, re.I)
        if m:
            return {"step": int(m.group(1)), "total_steps": int(m.group(2)), "loss": float(m.group(3))}
        return None


def _validate_common_fizgig_params(raw: dict, default_precision: str) -> tuple:
    """校验并清洗 Fizgig 共用数值与映射参数，兼容从 Kohaku 切入时的默认值。"""
    try:
        cleaned = dict(raw or {})
        lora_name = str(cleaned.get("lora_name", "") or "").strip() or "my_anima_lora"
        algo = str(cleaned.get("algo", "lora") or "lora").strip().lower()
        rank = max(1, int(float(str(cleaned.get("rank", 16) or 16).strip())))
        alpha = float(str(cleaned.get("alpha", rank) or rank).strip())
        lokr_factor = int(float(str(cleaned.get("lokr_factor", 8) or 8).strip()))
        if lokr_factor < 1:
            lokr_factor = 8
        lr_str = str(cleaned.get("lr", "1e-4") or "1e-4").strip()
        if float(lr_str) <= 0:
            return cleaned, "学习率 LR 必须大于 0。"
        epochs = max(1, int(float(str(cleaned.get("epochs", 12) or 12).strip())))
        repeats = max(1, int(float(str(cleaned.get("repeats", 1) or 1).strip())))
        save_every = max(1, int(float(str(cleaned.get("save_every", 2) or 2).strip())))
        grad_acc = max(1, int(float(str(cleaned.get("grad_acc", 1) or 1).strip())))
        resolution = max(256, int(float(str(cleaned.get("resolution", 1024) or 1024).strip())))
        seed = int(float(str(cleaned.get("seed", 42) or 42).strip()))

        warm_raw = str(cleaned.get("warmup_steps", 0) or 0).strip().lower()
        warmup_steps = 0 if warm_raw == "auto" else max(0, int(float(warm_raw)))

        steps_raw = str(cleaned.get("steps", 0) or 0).strip()
        steps = max(0, int(float(steps_raw or 0)))

        opt_raw = str(cleaned.get("optimizer", "adamw") or "adamw").strip().lower()
        if opt_raw == "adamw8bit_kernel":
            optimizer = "adamw8bit"
        elif opt_raw in ("adamw", "adamw8bit", "automagic3"):
            optimizer = opt_raw
        else:
            optimizer = "adamw"

        ema_raw = str(cleaned.get("ema", "0.98") or "0.98").strip().lower()
        if ema_raw == "power":
            ema = "0.98"
        elif ema_raw in ("0", "0.0", "off", "none", ""):
            ema = "0"
        elif ema_raw.startswith("short"):
            ema = "short"
        else:
            ema_f = float(ema_raw)
            if not (0.0 <= ema_f < 1.0):
                return cleaned, "EMA 衰减率必须在 [0.0, 1.0) 范围内。"
            ema = f"{ema_f:g}"

        sched_raw = str(cleaned.get("lr_scheduler", "constant") or "constant").strip().lower()
        allowed_scheds = ("constant", "constant_with_warmup", "cosine", "cosine_with_restarts", "linear", "polynomial")
        lr_scheduler = sched_raw if sched_raw in allowed_scheds else "constant"

        comp_raw = str(cleaned.get("compile_mode", "auto") or "auto").strip().lower()
        if comp_raw == "block":
            comp_raw = "on"
        compile_mode = comp_raw if comp_raw in ("auto", "on", "off", "outside") else "auto"

        active_gpus = max(1, int(cleaned.get("active_gpus", 1) or 1))
        sample_every = max(0, int(float(str(cleaned.get("sample_every", 0) or 0).strip())))

        cleaned.update({
            "lora_name": lora_name,
            "trigger_word": str(cleaned.get("trigger_word", "") or "").strip(),
            "algo": algo,
            "rank": rank,
            "alpha": alpha,
            "lokr_factor": lokr_factor,
            "lr": lr_str,
            "epochs": epochs,
            "repeats": repeats,
            "save_every": save_every,
            "grad_acc": grad_acc,
            "resolution": resolution,
            "seed": seed,
            "warmup_steps": warmup_steps,
            "steps": steps,
            "optimizer": optimizer,
            "ema": ema,
            "lr_scheduler": lr_scheduler,
            "compile_mode": compile_mode,
            "active_gpus": active_gpus,
            "sample_every": sample_every,
            "precision": str(cleaned.get("precision") or default_precision).strip().lower(),
        })
        return cleaned, None
    except Exception as err:
        return dict(raw or {}), f"Fizgig 参数格式错误：{err}"


class FizgigAnimaAdapter(FizgigBaseAdapter):
    """Fizgig adapter for CircleStone Labs Anima (2B)."""

    @property
    def model_family(self) -> str:
        return "anima"

    @property
    def display_name(self) -> str:
        return "Anima (Fizgig)"

    def get_model_slots(self) -> list:
        return [
            ModelSlotSpec(
                slot_key="transformer",
                config_key="transformer_path",
                category="diffusion_models",
                label="Anima Base v1.0 DiT (~4.18 GB)",
                required=True,
                shared_asset_id="anima_base_v1",
                catalog_keys=("anima_base_bf16",),
            ),
            ModelSlotSpec(
                slot_key="text_encoder",
                config_key="text_encoder_path",
                category="text_encoders",
                label="Qwen3-0.6B Base 文本编码器 (~1.19 GB)",
                required=True,
                shared_asset_id="qwen_3_06b_base",
                catalog_keys=("anima_te_qwen3_06b",),
            ),
            ModelSlotSpec(
                slot_key="vae",
                config_key="vae_path",
                category="vae",
                label="Qwen Image VAE (~254 MB)",
                required=True,
                shared_asset_id="qwen_image_vae",
                catalog_keys=("qwen_image_vae",),
            ),
            ModelSlotSpec(
                slot_key="speed_lora",
                config_key="speed_lora_path",
                category="loras",
                label="Anima Turbo 预览加速 LoRA",
                required=False,
                shared_asset_id="anima_turbo_lora",
                catalog_keys=("anima_turbo_lora",),
            ),
        ]

    def get_model_catalog(self) -> dict:
        return get_model_catalog_for_family("anima")

    def get_presets(self) -> list:
        return [
            {
                "id": "anima_char_16g",
                "label": "👤 Anima 角色 LoRA (推荐)",
                "row": 1,
                "bg": "#45475a",
                "fg_key": "text_main",
                "active_bg_key": "accent_blue",
                "values": {
                    "algo": "lora",
                    "rank": "16",
                    "alpha": "16",
                    "lr": "1e-4",
                    "precision": "bf16",
                    "resolution": "1024",
                    "epochs": "12",
                    "save_every": "2",
                },
                "dialog_title": "Anima 角色预设已应用",
                "dialog_message": "已切换为 Anima (2B) 角色 LoRA 标准配置：BF16 + Rank 16 + LR 1e-4 + 1024px。",
            },
            {
                "id": "anima_style_lokr",
                "label": "🎨 Anima 画风 LoKr (高保真)",
                "row": 1,
                "bg": "#45475a",
                "fg_key": "text_main",
                "active_bg_key": "accent_green",
                "values": {
                    "algo": "lokr",
                    "lokr_factor": "16",
                    "lr": "6e-5",
                    "precision": "bf16",
                    "resolution": "1024",
                    "epochs": "16",
                    "save_every": "2",
                },
                "dialog_title": "Anima 画风 LoKr 预设已应用",
                "dialog_message": "已切换为 Anima 画风 LoKr 配置（建议启用 Power EMA 0.98 抑制画风震荡）。",
            },
            {
                "id": "anima_dual_share",
                "label": "⚡ 双卡并行 Training Share",
                "row": 1,
                "bg": "#45475a",
                "fg_key": "text_main",
                "active_bg_key": "accent_purple",
                "values": {
                    "algo": "lora",
                    "rank": "24",
                    "alpha": "24",
                    "lr": "1e-4",
                    "precision": "bf16",
                    "resolution": "1024",
                    "epochs": "12",
                    "active_gpus": 2,
                },
                "dialog_title": "Anima 双卡协同预设已应用",
                "dialog_message": "已切换为双卡 Training Share 预设（支持本地双卡 / Kaggle Dual-T4 每 Epoch 合并）。",
            },
        ]

    def validate_params(self, raw: dict) -> tuple:
        cleaned, err = _validate_common_fizgig_params(raw, "bf16")
        if err:
            return cleaned, err
        cleaned["model_family"] = "anima"
        cleaned["engine"] = "fizgig"
        prec = cleaned["precision"]
        if prec == "fp8":
            return cleaned, "Anima (2B) 严禁使用 FP8 底模训练（官方实测收敛崩坏），请改为 bf16 / int8 / nf4。"
        if prec not in ("bf16", "int8", "nf4", "auto"):
            return cleaned, f"Anima 不支持精度模式 '{prec}'（可选：bf16 / int8 / nf4）。"
        algo = cleaned["algo"]
        if algo not in ("lora", "lokr"):
            return cleaned, f"Anima 当前仅支持 lora 或 lokr 算法，不支持 '{algo}'。"
        return cleaned, None


class FizgigKrea2Adapter(FizgigBaseAdapter):
    """Fizgig adapter for Krea 2 (12.9B MMDiT)."""

    @property
    def model_family(self) -> str:
        return "krea2"

    @property
    def display_name(self) -> str:
        return "Krea 2 (Fizgig)"

    def get_model_slots(self) -> list:
        return [
            ModelSlotSpec(
                slot_key="transformer",
                config_key="transformer_path",
                category="diffusion_models",
                label="Krea 2 RAW BF16 DiT (~25.9 GB)",
                required=True,
                shared_asset_id="krea2_raw_bf16",
                catalog_keys=("krea2_raw_bf16",),
            ),
            ModelSlotSpec(
                slot_key="text_encoder",
                config_key="text_encoder_path",
                category="text_encoders",
                label="Qwen3-VL-4B 文本编码器 (禁 int8_convrot)",
                required=True,
                shared_asset_id="qwen3vl_4b_fp8",
                catalog_keys=("krea2_te_fp8", "krea2_te_bf16"),
            ),
            ModelSlotSpec(
                slot_key="vae",
                config_key="vae_path",
                category="vae",
                label="Qwen Image VAE (~254 MB)",
                required=True,
                shared_asset_id="qwen_image_vae",
                catalog_keys=("qwen_image_vae",),
            ),
            ModelSlotSpec(
                slot_key="speed_lora",
                config_key="speed_lora_path",
                category="loras",
                label="Krea 2 Turbo 8步预览 LoRA",
                required=False,
                shared_asset_id="krea2_turbo_lora",
                catalog_keys=("krea2_turbo_lora",),
            ),
        ]

    def get_model_catalog(self) -> dict:
        return get_model_catalog_for_family("krea2")

    def get_presets(self) -> list:
        return [
            {
                "id": "krea2_char_int8",
                "label": "👤 Krea 2 角色 INT8 (16G~24G)",
                "row": 1,
                "bg": "#45475a",
                "fg_key": "text_main",
                "active_bg_key": "accent_blue",
                "values": {
                    "algo": "lora",
                    "rank": "16",
                    "alpha": "16",
                    "lr": "8e-5",
                    "precision": "int8",
                    "resolution": "1024",
                    "epochs": "12",
                    "save_every": "2",
                },
                "dialog_title": "Krea 2 角色 INT8 预设已应用",
                "dialog_message": "已应用 Krea 2 (12.9B) INT8 量化训练预设（加载 RAW BF16 自动实时量化）。",
            },
            {
                "id": "krea2_nf4_lowvram",
                "label": "💾 Krea 2 NF4 低显存档 (12G/T4)",
                "row": 1,
                "bg": "#45475a",
                "fg_key": "text_main",
                "active_bg_key": "accent_peach",
                "values": {
                    "algo": "lora",
                    "rank": "16",
                    "alpha": "16",
                    "lr": "8e-5",
                    "precision": "nf4",
                    "resolution": "896",
                    "epochs": "12",
                    "save_every": "3",
                },
                "dialog_title": "Krea 2 NF4 低显存预设已应用",
                "dialog_message": "已应用 Krea 2 NF4 4-bit 量化预设，适配 12GB 显卡及 Kaggle T4。",
            },
            {
                "id": "krea2_dual_share",
                "label": "⚡ 双卡并行 Training Share",
                "row": 1,
                "bg": "#45475a",
                "fg_key": "text_main",
                "active_bg_key": "accent_purple",
                "values": {
                    "algo": "lora",
                    "rank": "16",
                    "alpha": "16",
                    "lr": "8e-5",
                    "precision": "nf4",
                    "resolution": "1024",
                    "epochs": "12",
                    "active_gpus": 2,
                },
                "dialog_title": "Krea 2 双卡并行预设已应用",
                "dialog_message": "已切换为 Krea 2 双卡协同训练预设。",
            },
            {
                "id": "krea2_8g_swapped",
                "label": "🛡️ Krea 2 8G 极限换出 (INT8+Swap)",
                "row": 2,
                "bg": "#45475a",
                "fg_key": "text_main",
                "active_bg_key": "accent_red",
                "values": {
                    "algo": "lora",
                    "rank": "16",
                    "alpha": "16",
                    "lr": "8e-5",
                    "precision": "int8",
                    "resolution": "768",
                    "epochs": "12",
                    "save_every": "2",
                    "optimizer": "adamw8bit",
                    "compile_mode": "off",
                    "sample_every": 0,
                },
                "dialog_title": "Krea 2 8G 极限换出预设已应用",
                "dialog_message": "已切换为 8GB 显卡专用 Krea 2 配置（INT8 + 全块自动换出 + 关闭采样预览 + 8-bit AdamW，避免 NF4 无法 block-swap 导致的 OOM）。",
            },
            {
                "id": "krea2_style_lokr",
                "label": "🎨 Krea 2 画风 LoKr (高保真)",
                "row": 2,
                "bg": "#45475a",
                "fg_key": "text_main",
                "active_bg_key": "accent_green",
                "values": {
                    "algo": "lokr",
                    "lokr_factor": "16",
                    "lr": "5e-5",
                    "precision": "int8",
                    "resolution": "1024",
                    "epochs": "14",
                    "save_every": "2",
                    "ema": "0.98",
                },
                "dialog_title": "Krea 2 画风 LoKr 预设已应用",
                "dialog_message": "已切换为 Krea 2 画风 LoKr 配置（INT8 + Factor 16 + EMA 0.98）。",
            },
        ]

    def validate_params(self, raw: dict) -> tuple:
        cleaned, err = _validate_common_fizgig_params(raw, "int8")
        if err:
            return cleaned, err
        cleaned["model_family"] = "krea2"
        cleaned["engine"] = "fizgig"
        te_path = str(cleaned.get("text_encoder_path") or "").strip()
        if "int8_convrot" in Path(te_path).name.lower():
            return cleaned, (
                "Krea 2 文本编码器loader 不兼容 int8_convrot 格式的 Qwen3-VL-4B！"
                "请换用 qwen3vl_4b_fp8_scaled.safetensors 或 qwen3vl_4b_bf16.safetensors。"
            )
        prec = cleaned["precision"]
        if prec == "fp8":
            return cleaned, "Krea 2 已弃用 fp8 训练模式，请使用 int8、nf4 或 bf16。"
        if prec not in ("int8", "nf4", "bf16", "auto"):
            return cleaned, f"Krea 2 不支持精度模式 '{prec}'（可选：int8 / nf4 / bf16）。"
        algo = cleaned["algo"]
        if algo not in ("lora", "lokr"):
            return cleaned, f"Krea 2 当前仅支持 lora 或 lokr 算法，不支持 '{algo}'。"
        return cleaned, None
