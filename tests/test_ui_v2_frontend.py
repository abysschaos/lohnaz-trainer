#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
第二代多引擎前端架构专项测试：
- Lohnaz Trainer 品牌标题、控制器初始化与数据驱动预设/底模槽位渲染
- 动态插件引擎 (model_family, engine_id) 切换端到端重绘、槽位隔离恢复与能力门控
- 未接入组合回弹保护与训练中切引擎拦截
- Tab 5 模型家族过滤与复位
"""

import os
import sys
import tempfile
import tkinter as tk
import unittest
from pathlib import Path
from unittest import mock

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core import (
    APP_NAME,
    ENGINE_RUNTIME_SPECS,
    EngineCapabilities,
    KohakuMossAdapter,
    ModelSlotSpec,
    TrainingEngineAdapter,
    get_adapter,
    get_model_catalog_for_family,
    register_adapter,
    save_task_profile,
    unregister_adapter,
)
from ui.app import ModernLocalTrainerGUI
from ui.controllers import EngineController, ProfileController, UpdateController
from ui.widgets import create_busy_progress_dialog, create_download_progress_dialog


class _MockFizgigAnimaUIAdapter(TrainingEngineAdapter):
    """用于前端端到端测试的轻量 Anima/Fizgig 插件适配器。"""

    @property
    def engine_id(self) -> str:
        return "fizgig"

    @property
    def model_family(self) -> str:
        return "anima"

    @property
    def display_name(self) -> str:
        return "Anima (Fizgig)"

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
            supports_slide_timestep=False,
            supports_power_ema=False,
            supports_teacher_distill=False,
            supports_dora=False,
            supports_lokr=True,
            supports_repair_studio=True,
            caption_paradigm="danbooru_tags",
            dataset_config_format="toml",
            supported_compute_targets=("local", "kaggle_t4x1", "kaggle_t4x2"),
        )

    def get_trainer_dir(self, project_root: Path = PROJECT_ROOT) -> Path:
        return Path(project_root) / "Fizgig"

    def is_installed(self, project_root: Path = PROJECT_ROOT) -> bool:
        return False

    def get_model_slots(self) -> list:
        return [
            ModelSlotSpec("transformer", "transformer_path", "diffusion_models", "Anima DiT 底座"),
            ModelSlotSpec("vae", "vae_path", "vae", "Qwen Image VAE", shared_asset_id="qwen_image_vae"),
        ]

    def get_model_catalog(self) -> dict:
        return get_model_catalog_for_family("anima")

    def get_presets(self) -> list:
        return [
            {
                "id": "anima_char",
                "label": "👤 Anima 角色",
                "row": 1,
                "bg": "#45475a",
                "fg_key": "text_main",
                "active_bg_key": "accent_blue",
                "values": {"rank": "16", "lr": "1e-4"},
                "dialog_title": "Anima 角色预设",
                "dialog_message": "已载入 Anima 角色预设",
            },
            {
                "id": "anima_style",
                "label": "🎨 Anima 画风",
                "row": 1,
                "bg": "#45475a",
                "fg_key": "text_main",
                "active_bg_key": "accent_green",
                "values": {"rank": "16", "lr": "5e-5"},
                "dialog_title": "Anima 画风预设",
                "dialog_message": "已载入 Anima 画风预设",
            },
        ]

    def get_preset_by_id(self, preset_id: str):
        return next((p for p in self.get_presets() if p["id"] == preset_id), None)

    def resolve_preset_for_target(self, preset_id: str, target_compute: str = "local") -> tuple:
        p = self.get_preset_by_id(preset_id)
        return (dict(p["values"]), []) if p else ({}, [])

    def validate_params(self, raw: dict) -> tuple:
        return dict(raw), None

    def estimate_exposure_and_steps(self, **kwargs) -> dict:
        return {"recommended_steps": 400, "img_count": 0, "total_exposures": 0, "eff_batch": 1}

    def build_local_command(self, cleaned: dict, mode_code: str, subsets_manifest_path=None, train_python: str = "", gpu_device: str = "") -> list:
        return ["python", "train_fizgig_local.py", "--family", "anima"]

    def build_cloud_payload(self, cfg: dict) -> dict:
        return {"engine": "fizgig", "model_family": "anima"}

    def get_cloud_entrypoint_script(self, project_root: Path = PROJECT_ROOT) -> Path:
        return Path(project_root) / "train_fizgig_cloud.py"

    def parse_log_line(self, line: str):
        return None

    def get_runtime_requirements(self) -> dict:
        return dict(ENGINE_RUNTIME_SPECS["fizgig"])


def _cleanup_gui(root, app):
    if app is not None:
        app._closing = True
        for job_attr in ("_ui_queue_job", "_dirty_check_job", "_cloud_poll_job", "_cloud_cancel_watchdog"):
            job = getattr(app, job_attr, None)
            if job is not None:
                try:
                    root.after_cancel(job)
                except Exception:
                    pass
        try:
            app.monitor.stop_metrics_polling()
        except Exception:
            pass
    try:
        root.destroy()
    except Exception:
        pass


class UIV2FrontendTests(unittest.TestCase):
    def test_lohnaz_branding_controllers_and_dynamic_engine_switching(self):
        try:
            root = tk.Tk()
        except tk.TclError as err:
            self.skipTest(f"当前无图形显示环境：{err}")
        root.withdraw()
        app = None

        prev_anima_adapter = get_adapter("anima", "fizgig")
        register_adapter(_MockFizgigAnimaUIAdapter())
        try:
            with (
                mock.patch.object(ModernLocalTrainerGUI, "_start_background_probes", lambda self: None),
                mock.patch("ui.app.load_local_config", return_value={}),
                mock.patch("ui.app.save_local_config"),
            ):
                app = ModernLocalTrainerGUI(root)

                # 1. 品牌标题、控制器与初始数据驱动渲染校验
                self.assertIn(APP_NAME, root.title())
                self.assertIsInstance(app.engine_ctrl, EngineController)
                self.assertIsInstance(app.update_ctrl, UpdateController)
                self.assertIsInstance(app.profile_ctrl, ProfileController)
                self.assertIsInstance(app.active_adapter, KohakuMossAdapter)
                self.assertEqual(
                    set(app.preset_buttons.keys()),
                    {p["id"] for p in app.active_adapter.get_presets()},
                )
                self.assertEqual(
                    list(app.model_slot_widgets.keys()),
                    [s.slot_key for s in app.active_adapter.get_model_slots()],
                )
                self.assertEqual(app.btn_open_native_workbench.winfo_manager(), "")

                # 设置 MOSS 专属路径以检验切换来回无损恢复
                app.var_transformer_path.set("D:/models/moss_heal.safetensors")
                app.var_train_python.set("D:/env/kohaku/python.exe")
                app.var_dora.set(True)

                # 2. 切换至新插件引擎 (anima, fizgig)
                ok = app.engine_ctrl.switch_engine("anima", "fizgig", silent=True)
                self.assertTrue(ok)
                self.assertEqual(app.active_adapter.model_family, "anima")
                self.assertEqual(app.active_adapter.engine_id, "fizgig")
                self.assertEqual(set(app.preset_buttons.keys()), {"anima_char", "anima_style"})
                self.assertIn("2 套预设", app.var_preset_section_title.get())
                self.assertEqual(list(app.model_slot_widgets.keys()), ["transformer", "vae"])
                self.assertIn("Anima (Fizgig)", app.var_engine_card_title.get())
                self.assertEqual(app.btn_open_native_workbench.winfo_manager(), "pack")
                self.assertFalse(app.var_dora.get())
                self.assertEqual(str(app.cb_teacher_mode.cget("state")), "disabled")

                # 3. 尝试切换未接入组合 qwen21 / fizgig 应弹窗提醒并保留当前适配器
                with mock.patch("ui.app.messagebox.showinfo") as m_info:
                    ok_planned = app.engine_ctrl.switch_engine("qwen21", "fizgig", silent=False)
                self.assertFalse(ok_planned)
                self.assertEqual(m_info.call_count, 1)
                self.assertEqual(app.active_adapter.model_family, "anima")

                # 4. 训练中拦截切换
                app.is_training = True
                with mock.patch("ui.app.messagebox.showwarning") as m_warn:
                    ok_busy = app.engine_ctrl.switch_engine("moss", "kohaku", silent=False)
                self.assertFalse(ok_busy)
                self.assertEqual(m_warn.call_count, 1)
                app.is_training = False

                # 5. 切回 (moss, kohaku)，验证旧预设与路径槽位恢复
                self.assertTrue(app.engine_ctrl.switch_engine("moss", "kohaku", silent=True))
                self.assertEqual(len(app.preset_buttons), 9)
                self.assertEqual(list(app.model_slot_widgets.keys()), ["transformer", "text_encoder", "vae"])
                self.assertEqual(app.var_transformer_path.get(), "D:/models/moss_heal.safetensors")
                self.assertEqual(app.var_train_python.get(), "D:/env/kohaku/python.exe")
                self.assertEqual(app.btn_open_native_workbench.winfo_manager(), "")
        finally:
            register_adapter(prev_anima_adapter)
            _cleanup_gui(root, app)

    def test_profile_tab_model_family_filter_and_reset(self):
        try:
            root = tk.Tk()
        except tk.TclError as err:
            self.skipTest(f"当前无图形显示环境：{err}")
        root.withdraw()
        app = None

        with tempfile.TemporaryDirectory() as tmp:
            pdir = Path(tmp) / "task_profiles"
            save_task_profile(
                name="moss_task",
                config={"model_family": "moss", "engine": "kohaku", "lora_name": "moss_one"},
                profiles_dir=pdir,
            )
            save_task_profile(
                name="anima_task",
                config={"model_family": "anima", "engine": "fizgig", "lora_name": "anima_one"},
                profiles_dir=pdir,
            )
            try:
                with (
                    mock.patch.object(ModernLocalTrainerGUI, "_start_background_probes", lambda self: None),
                    mock.patch("ui.app.load_local_config", return_value={}),
                    mock.patch("ui.app.save_local_config"),
                ):
                    app = ModernLocalTrainerGUI(root)
                    app.profiles_dir = pdir
                    app.refresh_profile_list()
                    self.assertEqual(len(app.profile_tree.get_children()), 2)

                    app.var_profile_family_filter.set("anima")
                    app.refresh_profile_list()
                    children = list(app.profile_tree.get_children())
                    self.assertEqual(children, ["anima_task"])

                    app.reset_profile_filters()
                    self.assertEqual(app.var_profile_family_filter.get(), "全部模型")
                    self.assertEqual(len(app.profile_tree.get_children()), 2)
            finally:
                _cleanup_gui(root, app)

    def test_tri_binding_guards_between_engine_family_and_profiles(self):
        try:
            root = tk.Tk()
        except tk.TclError as err:
            self.skipTest(f"当前无图形显示环境：{err}")
        root.withdraw()
        app = None

        with tempfile.TemporaryDirectory() as tmp:
            pdir = Path(tmp) / "task_profiles"
            save_task_profile(
                name="moss_job",
                config={
                    "model_family": "moss",
                    "engine": "kohaku",
                    "lora_name": "moss_one",
                    "transformer_path": "D:/models/moss_heal.safetensors",
                },
                profiles_dir=pdir,
            )
            save_task_profile(
                name="anima_job",
                config={
                    "model_family": "anima",
                    "engine": "fizgig",
                    "lora_name": "anima_one",
                    "transformer_path": "D:/models/anima_base.safetensors",
                },
                profiles_dir=pdir,
            )
            save_task_profile(
                name="qwen21_planned_job",
                config={"model_family": "qwen21", "engine": "fizgig", "lora_name": "qwen21_one"},
                profiles_dir=pdir,
            )
            try:
                with (
                    mock.patch.object(ModernLocalTrainerGUI, "_start_background_probes", lambda self: None),
                    mock.patch("ui.app.load_local_config", return_value={}),
                    mock.patch("ui.app.save_local_config"),
                ):
                    app = ModernLocalTrainerGUI(root)
                    app.profiles_dir = pdir
                    app.refresh_profile_list()

                    # 1. 载入 MOSS 任务档案 -> 徽章带 [MOSS/kohaku]
                    self.assertTrue(app.profile_ctrl.load_profile_by_id("moss_job", skip_dirty_check=True))
                    self.assertIn("[MOSS/kohaku]", app.var_active_profile_badge.get())

                    # 2. 有未保存修改时切引擎且用户取消 -> 阻止切换且保持 MOSS 绑定
                    app.var_lora_name.set("moss_modified_unsaved")
                    with mock.patch("ui.app.messagebox.askyesnocancel", return_value=None):
                        ok_cancel = app.engine_ctrl.switch_engine("anima", "fizgig", silent=False)
                    self.assertFalse(ok_cancel)
                    self.assertEqual(app.active_adapter.model_family, "moss")
                    self.assertEqual(app.active_profile_id, "moss_job")

                    # 3. 在 MOSS 下直接切引擎为 fizgig（changed_by="engine"）且放弃修改 -> 自动联动至 Anima 并解绑旧档案
                    with mock.patch("ui.app.messagebox.askyesnocancel", return_value=False):
                        ok_sw = app.engine_ctrl.switch_engine("moss", "fizgig", silent=False, changed_by="engine")
                    self.assertTrue(ok_sw)
                    self.assertEqual((app.active_adapter.model_family, app.active_adapter.engine_id), ("anima", "fizgig"))
                    self.assertEqual(app.active_profile_id, "")
                    self.assertIn("[Anima/fizgig]", app.var_active_profile_badge.get())
                    self.assertIn("未绑定", app.var_active_profile_badge.get())

                    # 4. 跨引擎覆盖保存拦截：在 [Anima/fizgig] 下试图保存选中状态的 moss_job 应被硬锁拒绝
                    app.profile_tree.selection_set("moss_job")
                    with mock.patch("ui.app.messagebox.showwarning") as m_warn:
                        app.profile_ctrl.save_current_to_selected_profile()
                    self.assertEqual(m_warn.call_count, 1)
                    moss_rec_after = [p for p in app._profile_records_cache if p["id"] == "moss_job"][0]
                    self.assertEqual(moss_rec_after["config"]["lora_name"], "moss_one")

                    # 5. 切载 Anima 档案 -> 自动保持/联动并绑定，且未继承 MOSS 底模路径（防串模）
                    self.assertTrue(app.profile_ctrl.load_profile_by_id("anima_job", skip_dirty_check=True))
                    self.assertEqual(app.active_profile_id, "anima_job")
                    self.assertIn("[Anima/fizgig]", app.var_active_profile_badge.get())

                    # 6. 从 Anima 切选 kohaku（changed_by="engine"）-> 自动联动回 MOSS/kohaku 并解绑 anima_job
                    self.assertTrue(app.engine_ctrl.switch_engine("anima", "kohaku", silent=False, changed_by="engine"))
                    self.assertEqual((app.active_adapter.model_family, app.active_adapter.engine_id), ("moss", "kohaku"))
                    self.assertEqual(app.active_profile_id, "")

                    # 7. 试图载入尚未接入引擎的 qwen21_planned_job -> 安全弹窗拦截，控制台维持 MOSS/kohaku 不被破坏
                    with mock.patch("ui.app.messagebox.showwarning") as m_plan_warn:
                        ok_plan = app.profile_ctrl.load_profile_by_id("qwen21_planned_job", skip_dirty_check=True)
                    self.assertFalse(ok_plan)
                    self.assertEqual(m_plan_warn.call_count, 1)
                    self.assertEqual((app.active_adapter.model_family, app.active_adapter.engine_id), ("moss", "kohaku"))
            finally:
                _cleanup_gui(root, app)

    def test_tab1_master_workbench_and_per_engine_diagnostics(self):
        try:
            root = tk.Tk()
        except tk.TclError as err:
            self.skipTest(f"当前无图形显示环境：{err}")
        root.withdraw()
        app = None

        try:
            with (
                mock.patch.object(ModernLocalTrainerGUI, "_start_background_probes", lambda self: None),
                mock.patch("ui.app.load_local_config", return_value={}),
                mock.patch("ui.app.save_local_config"),
            ):
                app = ModernLocalTrainerGUI(root)

                # 1. 首屏默认即为 Tab 1（help：总工作台），核心控件均已挂载在 Tab 1 + 顶栏生态胶囊就位
                self.assertEqual(app.tab_index_map["help"], 0)
                self.assertEqual(app.notebook.index(app.notebook.select()), 0)
                self.assertTrue(hasattr(app, "btn_header_route_badge"))
                self.assertTrue(hasattr(app, "cb_model_family"))
                self.assertTrue(hasattr(app, "cb_engine_id"))
                self.assertEqual(
                    set(app.guide_ecosystem_buttons.keys()),
                    {("moss", "kohaku"), ("anima", "fizgig"), ("krea2", "fizgig")},
                )
                self.assertIn("MOSS-Image", app.var_header_active_route.get())

                # 2. 在 Tab 1 切换至 Anima / Fizgig -> 胶囊、状态灯、快速预设列表同步刷新，且可直接套用预设
                self.assertTrue(app.engine_ctrl.switch_engine("anima", "fizgig", silent=True))
                self.assertIn("Anima", app.var_header_active_route.get())
                self.assertIn("Fizgig", app.var_guide_route_summary.get())
                preset_vals = list(app.cb_guide_quick_preset.cget("values"))
                self.assertTrue(any("anima_style_lokr" in x for x in preset_vals))
                target_lbl = next(x for x in preset_vals if "anima_style_lokr" in x)
                app.var_guide_quick_preset.set(target_lbl)
                with mock.patch("ui.app.messagebox.showinfo"):
                    app.apply_guide_quick_preset()
                self.assertEqual(app.var_algo.get(), "lokr")
                self.assertEqual(app.var_precision.get(), "bf16")

                # 3. 切到 Krea 2 / Fizgig 校验状态灯实时变化
                self.assertTrue(app.engine_ctrl.switch_engine("krea2", "fizgig", silent=True))
                self.assertIn("Krea 2", app.var_header_active_route.get())
                self.assertIn("Krea 2", app.var_guide_route_summary.get())

                # 4. 验证分引擎独立自检（kohaku / fizgig / all）
                with tempfile.TemporaryDirectory() as tmp_diag:
                    fake_py = Path(tmp_diag) / "python.exe"
                    fake_py.write_bytes(b"py")
                    with (
                        mock.patch("ui.app.resolve_train_python", return_value=str(fake_py)),
                        mock.patch("ui.app.probe_python_runtime", return_value={
                            "label": "✅ fake env",
                            "torch_version": "2.10.0+cu128",
                            "torch_cuda": "12.8",
                            "transformers_version": "4.57.6",
                            "triton_version": "3.6.0",
                            "missing_deps": [],
                            "engine_compat_notes": [],
                        }),
                        mock.patch("ui.app.probe_models_for_family", return_value={"warnings": []}),
                        mock.patch("ui.app.probe_gpu_quick", return_value=("RTX 4070", 8.0)),
                    ):
                        rep_k = app.run_quick_env_diagnostics("kohaku", sync_for_test=True)
                        self.assertIn("KohakuMossTrainer", rep_k)
                        self.assertIn("2.10.0+cu128", rep_k)
                        self.assertNotIn("Fizgig (Anima", rep_k)

                        rep_f = app.run_quick_env_diagnostics("fizgig", sync_for_test=True)
                        self.assertIn("Fizgig (Anima 2B / Krea 2 12.9B", rep_f)
                        self.assertNotIn("KohakuMossTrainer", rep_f)

                        rep_all = app.run_quick_env_diagnostics("all", sync_for_test=True)
                        self.assertIn("KohakuMossTrainer", rep_all)
                        self.assertIn("Fizgig (Anima 2B / Krea 2 12.9B", rep_all)

                    # 5. 验证流动进度等待窗创建与幂等关闭，以及 Doctor 实战影响中文解读
                    busy_dlg, close_busy = create_busy_progress_dialog(root, "测试进度", "请稍候...", "详情")
                    self.assertTrue(busy_dlg.winfo_exists())
                    busy_dlg.update_idletasks()
                    self.assertGreaterEqual(busy_dlg.winfo_height(), busy_dlg.winfo_reqheight())
                    close_busy()
                    close_busy()
                    self.assertFalse(busy_dlg.winfo_exists())

                    app.engine_ctrl.switch_engine("moss", "kohaku", silent=True)
                    with mock.patch("ui.app.run_engine_doctor", return_value={
                        "ok": True,
                        "report": {
                            "os": "Windows",
                            "os_release": "11",
                            "python": "3.13.11",
                            "torch_cuda": "13.0",
                            "devices": [{"index": 0, "name": "RTX 4070", "arch": "sm89", "memory_gib": 8.0, "bf16": True, "fp8": True}],
                            "msvc": {"needed": True, "cl_on_path": False},
                            "compilers": {"tilelang": "tilelang not installed"},
                            "missing": [
                                {"what": "tilelang is not installed", "fix": "pip install tilelang"},
                                {"what": "triton-windows 3.5.1.post24 does not satisfy <3.9,>=3.7", "fix": "upgrade"},
                                {"what": "no MSVC C++ build tools", "fix": "winget install"},
                            ],
                        },
                    }):
                        ok_doc, body_doc = app.run_hardware_doctor_dialog(sync_for_test=True)
                    self.assertTrue(ok_doc)
                    self.assertIn("实战影响与建议结论", body_doc)
                    self.assertIn("Kaggle 云端双卡 T4", body_doc)
                    self.assertIn("triton-windows", body_doc)
                    self.assertFalse(hasattr(app, "open_env_selector_dialog"))
                    self.assertFalse(hasattr(ModernLocalTrainerGUI, "open_env_selector_dialog"))
        finally:
            _cleanup_gui(root, app)

    def test_external_download_progress_dialog_determinate_indeterminate_cancel_and_headless(self):
        import threading

        # 1. 无头模式（parent=None）所有方法均安全可调用
        headless_evt = threading.Event()
        headless_prog = create_download_progress_dialog(
            None,
            title="无头下载",
            stage="初始化",
            cancel_event=headless_evt,
        )
        self.assertIsNone(headless_prog.dlg)
        headless_prog.set_stage("步骤1")
        headless_prog.set_detail("细节")
        headless_prog.set_progress(1024, 2048)
        headless_prog.trigger_cancel()
        self.assertTrue(headless_evt.is_set())
        headless_prog.close()
        headless_prog.close()

        # 2. 真实 Tk 窗口模式验证确定/流动进度切换、取消触发与幂等关闭
        try:
            root = tk.Tk()
        except tk.TclError as err:
            self.skipTest(f"当前无图形显示环境：{err}")
        root.withdraw()
        try:
            cancel_evt = threading.Event()
            prog = create_download_progress_dialog(
                root,
                title="测试下载进度",
                stage="准备下载",
                detail="等待开始",
                cancel_event=cancel_evt,
            )
            self.assertIsNotNone(prog.dlg)
            self.assertTrue(prog.dlg.winfo_exists())
            prog.dlg.update_idletasks()
            self.assertGreaterEqual(prog.dlg.winfo_height(), prog.dlg.winfo_reqheight())
            self.assertEqual(str(prog.pb.cget("mode")), "indeterminate")

            # 切换至已知总大小的确定百分比模式
            prog.set_progress(512 * 1024, 1024 * 1024, stage="下载中", detail="model.safetensors", byte_label="已下载")
            self.assertEqual(str(prog.pb.cget("mode")), "determinate")
            self.assertAlmostEqual(float(prog.pb.cget("value")), 50.0, places=1)
            self.assertIn("50.0%", prog.var_metrics.get())

            # 切回未知总大小流动模式
            prog.set_progress(256 * 1024, 0, stage="Git 同步", detail="cloning...")
            self.assertEqual(str(prog.pb.cget("mode")), "indeterminate")

            # 触发取消会置位事件并禁用取消按钮
            prog.trigger_cancel()
            self.assertTrue(cancel_evt.is_set())
            self.assertEqual(str(prog.btn_cancel.cget("state")), "disabled")

            prog.close()
            prog.close()
            self.assertIsNone(prog.dlg)
        finally:
            try:
                root.destroy()
            except Exception:
                pass


if __name__ == "__main__":
    unittest.main()
