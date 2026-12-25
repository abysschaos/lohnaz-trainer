#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
第二代多引擎后端骨架测试：
- 二维 (model_family, engine_id) 引擎注册表与插件生命周期
- KohakuMossAdapter 契约与 trainer_runner 路由一致性
- 多槽位运行时物理隔离与旧版 local_config 无损迁移
- 任务档案 schema_version=2 自动升级与嵌套字典隐私审计
- Lohnaz Trainer 品牌常量与热更新可执行文件过渡兼容
"""

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core import (
    ADVANCED_DEFAULTS,
    APP_EXE_NAME,
    APP_NAME,
    APP_SLUG,
    APP_TARGET_REPO,
    ENGINE_REPOS,
    ENGINE_RUNTIME_SPECS,
    LEGACY_APP_EXE_NAME,
    PROFILE_SCHEMA_VERSION,
    PROTECTED_USER_PATHS,
    EngineCapabilities,
    KohakuMossAdapter,
    ModelSlotSpec,
    TrainingEngineAdapter,
    audit_profile_privacy,
    build_config_from_preset,
    build_engine_train_command,
    build_runtime_pythonpath,
    build_train_command,
    compute_exposure_summary,
    export_task_profile_to_file,
    format_profile_summary,
    generate_apply_update_script,
    get_adapter,
    get_engine_runtime_root,
    get_engine_venv_dir,
    get_model_catalog_for_family,
    get_overlay_site_dir,
    list_adapters,
    list_engines_for_family,
    list_model_families,
    list_task_profiles,
    load_task_profile,
    normalize_engine_id,
    normalize_local_config,
    normalize_profile_record,
    register_adapter,
    resolve_engine_key,
    resolve_train_python,
    sanitize_profile_config,
    save_task_profile,
    unregister_adapter,
    validate_engine_params,
    validate_training_params,
)


class _DummyFizgigQwen21Adapter(TrainingEngineAdapter):
    """用于验证二维插件注册与路由可扩展性的测试用适配器。"""

    @property
    def engine_id(self) -> str:
        return "fizgig"

    @property
    def model_family(self) -> str:
        return "qwen21"

    @property
    def display_name(self) -> str:
        return "Qwen-Image 2.1 (Fizgig Test)"

    @property
    def repo_slug(self) -> str:
        return "shootthesound/Fizgig"

    @property
    def capabilities(self) -> EngineCapabilities:
        return EngineCapabilities(
            supports_token_packing=False,
            supports_jsonl_native=False,
            supports_training_share=True,
            supports_dual_gpu_cache=True,
            supports_repair_studio=True,
            caption_paradigm="natural_language",
            dataset_config_format="toml",
            supported_compute_targets=("local", "kaggle_t4x1", "kaggle_t4x2"),
        )

    def get_trainer_dir(self, project_root: Path = PROJECT_ROOT) -> Path:
        return Path(project_root) / "Fizgig"

    def is_installed(self, project_root: Path = PROJECT_ROOT) -> bool:
        return (self.get_trainer_dir(project_root) / "src" / "fizgig").is_dir()

    def get_model_slots(self) -> list:
        return [
            ModelSlotSpec("transformer", "transformer_path", "diffusion_models", "Qwen 2.1 DiT"),
            ModelSlotSpec("vae", "vae_path", "vae", "Qwen Image VAE", shared_asset_id="qwen_image_vae"),
        ]

    def get_model_catalog(self) -> dict:
        return get_model_catalog_for_family("qwen21")

    def get_presets(self) -> list:
        return [{"id": "qwen21_char", "name": "Qwen21 Character"}]

    def get_preset_by_id(self, preset_id: str):
        return {"id": "qwen21_char", "name": "Qwen21 Character"} if preset_id == "qwen21_char" else None

    def resolve_preset_for_target(self, preset_id: str, target_compute: str = "local") -> tuple:
        return {"rank": "16", "lr": "1e-4"}, "dummy"

    def validate_params(self, raw: dict) -> tuple:
        return dict(raw), None

    def estimate_exposure_and_steps(self, **kwargs) -> dict:
        return {"recommended_steps": 500}

    def build_local_command(self, cleaned: dict, mode_code: str, subsets_manifest_path=None, train_python: str = "", gpu_device: str = "") -> list:
        return ["python", "train_fizgig_local.py", "--family", "qwen21"]

    def build_cloud_payload(self, cfg: dict) -> dict:
        return {"engine": "fizgig", "model_family": "anima"}

    def get_cloud_entrypoint_script(self, project_root: Path = PROJECT_ROOT) -> Path:
        return Path(project_root) / "train_fizgig_cloud.py"

    def parse_log_line(self, line: str):
        return None

    def get_runtime_requirements(self) -> dict:
        return dict(ENGINE_RUNTIME_SPECS["fizgig"])


class EnginesAndV2BackendTests(unittest.TestCase):
    def test_2d_engine_registry_and_plugin_lifecycle(self):
        self.assertEqual(resolve_engine_key("moss"), ("moss", "kohaku"))
        self.assertEqual(resolve_engine_key("anima"), ("anima", "fizgig"))
        self.assertEqual(resolve_engine_key("krea2"), ("krea2", "fizgig"))
        self.assertEqual(resolve_engine_key("qwen21"), ("qwen21", "fizgig"))
        with self.assertRaises(ValueError):
            resolve_engine_key("unknown_family")

        default_adapter = get_adapter("moss")
        self.assertIsInstance(default_adapter, KohakuMossAdapter)
        self.assertIs(get_adapter("moss", "kohaku"), default_adapter)

        all_families = {f.family_id for f in list_model_families(active_only=False)}
        self.assertEqual(all_families, {"moss", "anima", "krea2", "qwen21"})
        active_families = {f.family_id for f in list_model_families(active_only=True)}
        self.assertEqual(active_families, {"moss", "anima", "krea2"})

        self.assertEqual(list_engines_for_family("moss", active_only=False), ["kohaku", "fizgig"])
        self.assertEqual(list_engines_for_family("moss", active_only=True), ["kohaku"])

        with self.assertRaises(KeyError):
            get_adapter("qwen21", "fizgig")
        with self.assertRaises(ValueError):
            get_adapter("anima", "kohaku")

        dummy = _DummyFizgigQwen21Adapter()
        register_adapter(dummy)
        try:
            self.assertIs(get_adapter("qwen21"), dummy)
            self.assertIn(dummy, list_adapters())
            self.assertEqual({f.family_id for f in list_model_families(active_only=True)}, {"moss", "anima", "krea2", "qwen21"})
            cmd = build_engine_train_command({}, "fresh", model_family="qwen21")
            self.assertEqual(cmd, ["python", "train_fizgig_local.py", "--family", "qwen21"])
        finally:
            self.assertTrue(unregister_adapter("qwen21", "fizgig"))

        with self.assertRaises(KeyError):
            get_adapter("qwen21", "fizgig")

    def test_kohaku_adapter_contract_and_routing_consistency(self):
        adapter = get_adapter("moss", "kohaku")
        caps = adapter.capabilities
        self.assertTrue(caps.supports_token_packing)
        self.assertTrue(caps.supports_jsonl_native)
        self.assertTrue(caps.supports_ddp)
        self.assertTrue(caps.supports_slide_timestep)
        self.assertEqual(caps.caption_paradigm, "natural_language")
        self.assertEqual(caps.dataset_config_format, "python_data_py")

        slots = adapter.get_model_slots()
        self.assertEqual([s.config_key for s in slots], ["transformer_path", "text_encoder_path", "vae_path"])
        self.assertEqual(slots[2].shared_asset_id, "flux2_vae_small")
        self.assertIn("heal_int8", adapter.get_model_catalog())
        self.assertGreaterEqual(len(adapter.get_presets()), 9)

        raw = {
            "data_dir": "D:/ds/char",
            "comfy_models_dir": "D:/ComfyUI/models",
            "output_dir": "D:/out",
            "lora_name": "char_test",
            "trigger_word": "char_trig",
            "repeats": "7",
            "epochs": "4",
            "steps": "360",
            "rank": "24",
            "alpha": "24.0",
            "algo": "lora",
            "dora": True,
            "target_preset": "attn-mlp",
            "loraplus_ratio": "4.0",
            "lr": "8e-5",
            "save_every": "100",
            "grad_acc": "2",
            "timestep_mu": "0.35",
            "precision": "bf16",
            "base_precision": "auto",
            "vram_preset": "auto",
            "resolution": "896",
            "text_device": "cpu",
            "vae_device": "cuda",
            "tune": "off",
            **ADVANCED_DEFAULTS,
        }
        cleaned_direct, err_direct = validate_training_params(raw)
        cleaned_routed, err_routed = validate_engine_params(raw, model_family="moss", engine_id="kohaku")
        self.assertIsNone(err_direct)
        self.assertIsNone(err_routed)
        self.assertEqual(cleaned_direct, cleaned_routed)

        cmd_direct = build_train_command(cleaned_direct, "fresh")
        cmd_routed = build_engine_train_command(cleaned_routed, "fresh", model_family="moss", engine_id="kohaku")
        self.assertEqual(cmd_direct, cmd_routed)

        with tempfile.TemporaryDirectory() as tmp:
            ds_dir = Path(tmp) / "ds"
            ds_dir.mkdir()
            for idx in range(12):
                (ds_dir / f"{idx:02d}.png").write_bytes(b"img")

            tup = compute_exposure_summary(
                multi_subset=False,
                subsets=[],
                data_dir=str(ds_dir),
                repeats=4,
                epochs=4,
                vram_preset="16g",
                detected_vram_gb=16.0,
                resolution=1024,
                grad_acc=1,
                timestep_mu=0.0,
                active_gpus=2,
                max_tokens_override=9216,
            )
            est = adapter.estimate_exposure_and_steps(
                multi_subset=False,
                subsets=[],
                data_dir=str(ds_dir),
                repeats=4,
                epochs=4,
                vram_preset="16g",
                detected_vram_gb=16.0,
                resolution=1024,
                grad_acc=1,
                timestep_mu=0.0,
                active_gpus=2,
                max_tokens_override=9216,
            )
            self.assertEqual(est["img_count"], 12)
            self.assertEqual(est["recommended_steps"], tup[5])
            self.assertGreaterEqual(est["recommended_steps"], 180)

        self.assertEqual(
            adapter.parse_log_line('{"step": 120, "total_steps": 600, "loss": 0.1425, "lr": 1e-4}'),
            {"step": 120, "total_steps": 600, "loss": 0.1425, "lr": 1e-4},
        )
        self.assertEqual(
            adapter.parse_log_line("[train] step 45/300 | loss=0.2150 | lr=8.0e-05"),
            {"step": 45, "total_steps": 300, "loss": 0.215, "lr": 8e-5},
        )
        self.assertIsNone(adapter.parse_log_line("Loading checkpoint shards..."))

        payload = adapter.build_cloud_payload({**cleaned_routed, "target_compute": "kaggle_t4x2"})
        self.assertEqual(payload["parallel"], "ddp")
        self.assertEqual(adapter.get_cloud_entrypoint_script(PROJECT_ROOT).name, "train_moss.py")
        req = adapter.get_runtime_requirements()
        self.assertEqual(req["engine_id"], "kohaku")
        self.assertFalse(req["overlay_supported"])

    def test_multi_slot_runtime_isolation_and_local_config_migration(self):
        with tempfile.TemporaryDirectory() as tmp:
            fake_root = Path(tmp)
            self.assertEqual(normalize_engine_id("fizgig"), "fizgig")
            self.assertEqual(normalize_engine_id("invalid_engine"), "kohaku")

            self.assertEqual(get_overlay_site_dir(fake_root, engine_id="kohaku"), fake_root / "runtime" / "overlay_site")
            self.assertEqual(
                get_overlay_site_dir(fake_root, engine_id="fizgig"),
                fake_root / "runtime" / "engines" / "fizgig" / "overlay_site",
            )
            self.assertEqual(
                get_engine_runtime_root("fizgig", fake_root),
                fake_root / "runtime" / "engines" / "fizgig",
            )
            self.assertEqual(
                get_engine_venv_dir("fizgig", fake_root),
                fake_root / "runtime" / "engines" / "fizgig" / "venv",
            )
            self.assertEqual(
                get_engine_venv_dir("kohaku", fake_root),
                fake_root / "runtime" / "engines" / "kohaku" / "venv",
            )
            (fake_root / "venv").mkdir()
            self.assertEqual(get_engine_venv_dir("kohaku", fake_root), fake_root / "venv")

            kohaku_ov = get_overlay_site_dir(fake_root, engine_id="kohaku")
            fizgig_ov = get_overlay_site_dir(fake_root, engine_id="fizgig")
            kohaku_ov.mkdir(parents=True)
            fizgig_ov.mkdir(parents=True)
            pp_kohaku = build_runtime_pythonpath(None, fake_root, engine_id="kohaku")
            pp_fizgig = build_runtime_pythonpath(None, fake_root, engine_id="fizgig")
            self.assertIn(str(kohaku_ov.resolve()), pp_kohaku)
            self.assertNotIn(str(fizgig_ov.resolve()), pp_kohaku)
            self.assertIn(str(fizgig_ov.resolve()), pp_fizgig)
            self.assertNotIn(str(kohaku_ov.resolve()), pp_fizgig)

            kohaku_py = fake_root / "runtime" / "engines" / "kohaku" / "venv" / "Scripts" / "python.exe"
            kohaku_py.parent.mkdir(parents=True)
            kohaku_py.write_text("stub", encoding="utf-8")

            fizgig_py = fake_root / "runtime" / "engines" / "fizgig" / "venv" / "Scripts" / "python.exe"
            fizgig_py.parent.mkdir(parents=True)
            fizgig_py.write_text("stub", encoding="utf-8")

            legacy_cfg = {
                "train_python": str(kohaku_py),
                "transformer_path": "D:/models/moss.safetensors",
                "text_encoder_path": "D:/models/qwen.safetensors",
                "vae_path": "D:/models/vae.safetensors",
            }
            norm_cfg = normalize_local_config(legacy_cfg, project_root=fake_root)
            self.assertEqual(norm_cfg["active_model_family"], "moss")
            self.assertEqual(norm_cfg["active_engine"], "kohaku")
            self.assertEqual(norm_cfg["engine_runtimes"]["kohaku"]["train_python"], str(kohaku_py))
            self.assertEqual(norm_cfg["engine_models"]["moss"]["transformer_path"], "D:/models/moss.safetensors")
            self.assertEqual(norm_cfg["transformer_path"], "D:/models/moss.safetensors")

            norm_cfg["engine_runtimes"]["fizgig"]["train_python"] = str(fizgig_py)
            resolved_fizgig = resolve_train_python(
                "",
                "",
                engine_id="fizgig",
                engine_runtimes=norm_cfg["engine_runtimes"],
                project_root=fake_root,
            )
            self.assertEqual(resolved_fizgig, str(fizgig_py.resolve()))

            # 反向隔离校验：模拟历史残留的外部 ComfyUI 整合包 Python 路径必须被自动清理与拒收
            with tempfile.TemporaryDirectory() as ext_tmp:
                ext_py = Path(ext_tmp) / "ComfyUI-aki-v3.2" / "python" / "python.exe"
                ext_py.parent.mkdir(parents=True)
                ext_py.write_text("external", encoding="utf-8")

                dirty_cfg = {
                    "train_python": str(ext_py),
                    "engine_runtimes": {
                        "kohaku": {"train_python": str(ext_py), "bootstrap_mode": ""},
                        "fizgig": {"train_python": str(ext_py), "bootstrap_mode": ""},
                    },
                }
                cleaned_cfg = normalize_local_config(dirty_cfg, project_root=fake_root)
                self.assertEqual(cleaned_cfg["train_python"], "")
                self.assertEqual(cleaned_cfg["engine_runtimes"]["kohaku"]["train_python"], "")
                self.assertEqual(cleaned_cfg["engine_runtimes"]["fizgig"]["train_python"], "")
                self.assertEqual(
                    resolve_train_python(
                        str(ext_py),
                        "",
                        engine_id="kohaku",
                        engine_runtimes=dirty_cfg["engine_runtimes"],
                        project_root=fake_root,
                    ),
                    str(kohaku_py.resolve()),
                )

                # 在未安装 venv 的空项目中传入外部 saved_train_py 必须返回空串
                empty_proj = Path(ext_tmp) / "empty_proj"
                empty_proj.mkdir()
                self.assertEqual(
                    resolve_train_python(
                        str(ext_py),
                        "",
                        engine_id="kohaku",
                        engine_runtimes={"kohaku": {"train_python": str(ext_py)}},
                        project_root=empty_proj,
                    ),
                    "",
                )

        shared_anima = get_model_catalog_for_family("anima")
        shared_krea = get_model_catalog_for_family("krea2")
        self.assertEqual(shared_anima["qwen_image_vae"]["filename"], "qwen_image_vae.safetensors")
        self.assertEqual(shared_krea["qwen_image_vae"]["filename"], "qwen_image_vae.safetensors")

    def test_profile_schema_v2_migration_filter_and_nested_privacy_audit(self):
        self.assertEqual(PROFILE_SCHEMA_VERSION, 2)

        with tempfile.TemporaryDirectory() as tmp:
            pdir = Path(tmp) / "task_profiles"
            pdir.mkdir(parents=True)

            legacy_v1_record = {
                "schema_version": 1,
                "id": "legacy_moss_task",
                "name": "老版本档案",
                "category": "style",
                "tags": ["旧档案"],
                "notes": "legacy test",
                "config": {
                    "lora_name": "old_style",
                    "target_compute": "local",
                    "algo": "lora",
                },
            }
            (pdir / "legacy_moss_task.json").write_text(json.dumps(legacy_v1_record), encoding="utf-8")

            loaded = load_task_profile("legacy_moss_task", pdir)
            self.assertEqual(loaded["schema_version"], 2)
            self.assertEqual(loaded["model_family"], "moss")
            self.assertEqual(loaded["engine"], "kohaku")
            self.assertEqual(loaded["config"]["model_family"], "moss")
            self.assertEqual(loaded["config"]["engine"], "kohaku")

            # 创建另一个家族与引擎的任务档案，测试二维过滤
            save_task_profile(
                name="anima_demo",
                config={
                    "model_family": "anima",
                    "engine": "fizgig",
                    "lora_name": "anima_char",
                    "engine_options": {
                        "nested_secret_api_key": "SHOULD_STRIP",
                        "cache_dir": "C:\\Users\\Alice\\cache",
                        "signed": "https://r2.example.com/a.zip?X-Amz-Signature=deadbeef",
                    },
                },
                profiles_dir=pdir,
                category="character",
            )

            self.assertEqual(len(list_task_profiles(pdir, model_family_filter="moss")), 1)
            self.assertEqual(len(list_task_profiles(pdir, model_family_filter="anima", engine_filter="fizgig")), 1)
            self.assertEqual(len(list_task_profiles(pdir, engine_filter="kohaku")), 1)

            anima_rec = load_task_profile("anima_demo", pdir)
            # 敏感键应在 save 时剥离；嵌套路径与签名仍会在便携导出前触发审计
            self.assertNotIn("nested_secret_api_key", anima_rec["config"]["engine_options"])
            findings = audit_profile_privacy(anima_rec)
            self.assertTrue(any("engine_options.cache_dir" in msg for msg in findings), findings)

            # sanitize_profile_config 对直接构造的未清洗嵌套对象也必须触发检测与便携剥离
            dirty_unclean = normalize_profile_record(
                {
                    "name": "nested_dirty",
                    "config": {
                        "model_family": "krea2",
                        "engine": "fizgig",
                        "engine_options": {
                            "hf_dataset_repo": "alice/private-ds",
                            "local_note": "C:\\Users\\Alice\\Desktop\\ds",
                        },
                    },
                }
            )
            dirty_findings = audit_profile_privacy(dirty_unclean)
            self.assertTrue(any("hf_dataset_repo" in f for f in dirty_findings), dirty_findings)
            self.assertTrue(any("local_note" in f for f in dirty_findings), dirty_findings)

            out_portable = Path(tmp) / "portable.json"
            export_task_profile_to_file(dirty_unclean, out_portable, portable=True)
            exported = json.loads(out_portable.read_text(encoding="utf-8"))
            self.assertEqual(audit_profile_privacy(exported), [])
            self.assertEqual(exported["config"]["engine_options"]["hf_dataset_repo"], "")
            self.assertNotIn("Alice", exported["config"]["engine_options"]["local_note"])

            preset_cfg = build_config_from_preset("style", "local", model_family="anima", engine="fizgig")
            self.assertEqual(preset_cfg["model_family"], "anima")
            self.assertEqual(preset_cfg["engine"], "fizgig")
            summary = format_profile_summary(anima_rec)
            self.assertEqual(summary["model_family"], "anima")
            self.assertEqual(summary["engine"], "fizgig")
            self.assertIn("anima / fizgig", summary["detail_text"])

    def test_lohnaz_branding_constants_and_updater_relaunch_transition(self):
        self.assertEqual(APP_NAME, "Lohnaz Trainer")
        self.assertEqual(APP_SLUG, "lohnaz-trainer")
        self.assertEqual(APP_EXE_NAME, "Lohnaz_Trainer.exe")
        self.assertEqual(LEGACY_APP_EXE_NAME, "MOSS_LoRA_Trainer.exe")
        self.assertEqual(APP_TARGET_REPO, "abysschaos/lohnaz-trainer")
        self.assertEqual(ENGINE_REPOS["fizgig"], "shootthesound/Fizgig")
        self.assertIn("Fizgig", PROTECTED_USER_PATHS)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "unpacked"
            src.mkdir()
            (root / LEGACY_APP_EXE_NAME).write_bytes(b"legacy")

            # 1. 解压包尚未带 Lohnaz_Trainer.exe 时，兼容回退旧可执行文件
            ps_legacy = generate_apply_update_script(src, root, "1.10.7", "2.0.0", os.getpid())
            self.assertIn(LEGACY_APP_EXE_NAME, ps_legacy.read_text(encoding="utf-8-sig"))

            # 2. 解压包携带 Lohnaz_Trainer.exe 时，优先拉起新版主程序
            (src / APP_EXE_NAME).write_bytes(b"new_exe")
            ps_new = generate_apply_update_script(src, root, "1.10.7", "2.0.0", os.getpid())
            ps_new_txt = ps_new.read_text(encoding="utf-8-sig")
            self.assertIn(APP_EXE_NAME, ps_new_txt)
            self.assertIn('"Fizgig"', ps_new_txt)


if __name__ == "__main__":
    unittest.main()
