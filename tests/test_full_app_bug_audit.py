"""Regression tests covering Fizgig dependency parity, Doctor 1-click runtime install, engine update routing, and UI/High-DPI audits."""

import inspect
import json
import sys
import tempfile
import tkinter as tk
import unittest
from pathlib import Path
from unittest import mock

import core.env_manager as env_mgr
from core.config_store import PROJECT_ROOT
import ui.app as ui_app
from ui.controllers.update_controller import UpdateController


def _make_isolated_gui(tmp_dir: Path):
    cfg_path = tmp_dir / "local_config.json"
    cfg_path.write_text("{}", encoding="utf-8")
    pdir = tmp_dir / "task_profiles"
    pdir.mkdir(parents=True, exist_ok=True)
    root = tk.Tk()
    root.withdraw()
    try:
        with (
            mock.patch.object(ui_app.ModernLocalTrainerGUI, "_start_background_probes", lambda self: None),
            mock.patch.object(ui_app, "resolve_train_python", return_value=""),
            mock.patch.object(ui_app, "load_local_config", return_value={}),
            mock.patch.object(ui_app, "save_local_config"),
        ):
            app = ui_app.ModernLocalTrainerGUI(root)
        app.config_file = cfg_path
        app.profiles_dir = pdir
        return root, app
    except Exception:
        try:
            root.destroy()
        except Exception:
            pass
        raise


def _cleanup_gui(root, app):
    app._closing = True
    if hasattr(app, "_cancel_managed_after_jobs"):
        try:
            app._cancel_managed_after_jobs()
        except Exception:
            pass
    try:
        root.destroy()
    except Exception:
        pass


class TestFullAppBugAudit(unittest.TestCase):
    def test_fizgig_required_packages_and_bootstrap_matrix_include_critical_deps(self):
        for pkg in ("voluptuous", "sentencepiece", "opencv-python", "einops", "numpy", "toml", "huggingface-hub"):
            self.assertIn(pkg, env_mgr.FIZGIG_REQUIRED_PACKAGES)
        src = inspect.getsource(env_mgr._bootstrap_fizgig_isolated_runtime)
        for dep in ("voluptuous==", "sentencepiece==", "opencv-python==", "fastapi", "uvicorn", "DISABLE_CUDA"):
            self.assertIn(dep, src)
        self.assertIn("voluptuous", env_mgr._FIZGIG_DOCTOR_SNIPPET)
        self.assertIn("sentencepiece", env_mgr._FIZGIG_DOCTOR_SNIPPET)
        self.assertIn("opencv-python", env_mgr._FIZGIG_DOCTOR_SNIPPET)

    def test_detect_missing_engine_runtime_distinguishes_python_vs_system_toolchains(self):
        # 1) 未安装隔离 venv + 缺少 Python 依赖包 -> 必须触发一键安装独立环境
        rep_missing = {
            "engine": "fizgig",
            "venv_missing": True,
            "missing": [{"what": "缺少依赖包: voluptuous", "fix": "pip install voluptuous"}],
        }
        res_m = env_mgr.detect_missing_engine_runtime(rep_missing, "", "fizgig", PROJECT_ROOT)
        self.assertTrue(res_m["needs_runtime_install"])
        self.assertTrue(res_m["venv_missing"])
        self.assertIn("缺少依赖包: voluptuous", res_m["missing_py_deps"])

        # 2) 已在项目内隔离 venv 且仅缺失系统 MSVC/CUDA 工具链 -> 不应误报缺 Python 运行时
        with tempfile.TemporaryDirectory() as tmp:
            proj = Path(tmp)
            fake_py = proj / "runtime" / "engines" / "kohaku" / "venv" / "Scripts" / "python.exe"
            fake_py.parent.mkdir(parents=True, exist_ok=True)
            fake_py.write_text("exe", encoding="utf-8")

            rep_sys_only = {
                "engine": "kohaku",
                "venv_missing": False,
                "missing": [
                    {"what": "no MSVC C++ build tools", "fix": "winget install ..."},
                    {"what": "no Windows SDK", "fix": "winget install ..."},
                ],
            }
            res_ok = env_mgr.detect_missing_engine_runtime(rep_sys_only, str(fake_py), "kohaku", proj)
            self.assertFalse(res_ok["needs_runtime_install"])
            self.assertFalse(res_ok["venv_missing"])

    def test_run_fizgig_doctor_reports_venv_missing_and_effective_python(self):
        with tempfile.TemporaryDirectory() as tmp:
            fake_fizgig = Path(tmp) / "Fizgig"
            train_py = fake_fizgig / "src" / "fizgig" / "families" / "train.py"
            train_py.parent.mkdir(parents=True, exist_ok=True)
            train_py.write_text("# stub\n", encoding="utf-8")

            res = env_mgr.run_fizgig_doctor("", fake_fizgig, timeout=15)
            self.assertTrue(res.get("ok"), res)
            rep = res["report"]
            self.assertTrue(rep.get("venv_missing"))
            self.assertTrue(bool(rep.get("effective_python")))
            self.assertIn("voluptuous", rep.get("packages", {}))

    def test_gui_engine_switching_gpu_extraction_and_output_preview(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, app = _make_isolated_gui(Path(tmp))
            try:
                self.assertEqual(app._extract_gpu_device_id("auto"), "auto")
                self.assertEqual(app._extract_gpu_device_id("0: NVIDIA RTX 4070 (8.0GB)"), "0")
                self.assertEqual(app._extract_gpu_device_id("0,1: 双卡并行 (GPU 0+1)"), "0,1")

                self.assertTrue(app.engine_ctrl.switch_engine("anima", "fizgig", silent=True))
                app.var_lora_name.set("my_anima_girl")
                app.update_output_preview()

                self.assertEqual(tuple(app.cb_precision.cget("values")), ("bf16", "int8", "nf4", "auto"))
                self.assertEqual(tuple(app.cb_algo.cget("values")), ("lora", "lokr"))
                self.assertEqual(tuple(app.cb_optimizer.cget("values")), ("adamw", "adamw8bit", "automagic3"))
                self.assertIn("Epoch", str(app.lbl_save_every.cget("text")))
                self.assertTrue(app.var_output_preview.get().endswith("my_anima_girl.safetensors"))
                self.assertNotIn("-comfy.safetensors", app.var_output_preview.get())

                # 切回 Kohaku 必须完整恢复 Kohaku 控件枚举
                self.assertTrue(app.engine_ctrl.switch_engine("moss", "kohaku", silent=True))
                app.update_output_preview()
                self.assertEqual(tuple(app.cb_precision.cget("values")), ("bf16", "fp16"))
                self.assertIn("loha", tuple(app.cb_algo.cget("values")))
                self.assertIn("muon", tuple(app.cb_optimizer.cget("values")))
                self.assertIn("-comfy.safetensors", app.var_output_preview.get())
            finally:
                _cleanup_gui(root, app)

    def test_doctor_dialog_exposes_one_click_runtime_install_and_doc_viewer_clean_markdown(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, app = _make_isolated_gui(Path(tmp))
            try:
                app.engine_ctrl.switch_engine("anima", "fizgig", silent=True)
                captured_calls = []
                real_show = ui_app.show_text_viewer_dialog

                def _spy_viewer(parent, title, header_text, header_color, body_text, **kwargs):
                    dlg = real_show(parent, title, header_text, header_color, body_text, **kwargs)
                    captured_calls.append((dlg, title, header_text, kwargs.get("extra_buttons") or ()))
                    return dlg

                rep = {
                    "engine": "fizgig",
                    "os": "Windows",
                    "os_release": "11",
                    "python": "3.12.12",
                    "torch_cuda": "",
                    "devices": [],
                    "host_gpus": [{"index": 0, "name": "RTX 4070", "arch": "sm89", "total_gb": 8.0}],
                    "venv_missing": True,
                    "effective_python": sys.executable,
                    "packages": {"voluptuous": ""},
                    "families": {"fizgig.families.anima": "ok"},
                    "missing": [{"what": "缺少依赖包: voluptuous", "fix": "pip install voluptuous"}],
                    "warnings": [],
                }
                body = app._format_hardware_doctor_report(app.active_adapter, "", rep)
                self.assertIn("尚未安装项目隔离 venv", body)
                self.assertIn("RTX 4070", body)

                rt_miss = env_mgr.detect_missing_engine_runtime(rep, "", "fizgig", PROJECT_ROOT)
                self.assertTrue(rt_miss["needs_runtime_install"])

                with mock.patch.object(ui_app, "show_text_viewer_dialog", side_effect=_spy_viewer):
                    extra_btns = [
                        (
                            "⚡ 一键安装/修复独立环境",
                            app.accent_green,
                            "#11111b",
                            lambda d=None, eid="fizgig": app._trigger_runtime_bootstrap_from_dialog(d, engine_id=eid),
                        )
                    ]
                    dlg = ui_app.show_text_viewer_dialog(
                        root,
                        "Anima (Fizgig) 硬件与工具链体检报告 (Doctor)",
                        f"解释器：尚未安装项目隔离 venv（回退: {sys.executable}） | 耗时 0.2s",
                        app.accent_blue,
                        body,
                        size=(840, 600),
                        extra_buttons=extra_btns,
                        render_markdown=True,
                    )
                    root.update()
                    try:
                        rendered = dlg._text_widget.get("1.0", tk.END)
                        self.assertNotIn("## ", rendered)
                        self.assertNotIn("**", rendered)
                        btn_texts = [w.cget("text") for w in dlg._btn_bar.winfo_children() if hasattr(w, "cget")]
                        self.assertIn("⚡ 一键安装/修复独立环境", btn_texts)
                        self.assertLessEqual(
                            dlg._btn_bar.winfo_y() + dlg._btn_bar.winfo_height(),
                            dlg.winfo_height() + 2,
                        )
                    finally:
                        dlg.destroy()

                    # 验证离线指南弹窗同样开启 render_markdown=True，无原始符号泄露
                    app.open_doc_viewer("新手入门指南", "docs/beginner_guide.md")
                    root.update()
                    doc_dlg = captured_calls[-1][0]
                    try:
                        doc_txt = doc_dlg._text_widget.get("1.0", tk.END)
                        self.assertNotIn("# ", doc_txt)
                        self.assertNotIn("**", doc_txt)
                    finally:
                        doc_dlg.destroy()
            finally:
                _cleanup_gui(root, app)

    def test_update_controller_routes_fizgig_and_renders_clean_dialog(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, app = _make_isolated_gui(Path(tmp))
            try:
                app.engine_ctrl.switch_engine("anima", "fizgig", silent=True)
                ctrl = UpdateController(app)

                with (
                    mock.patch("ui.controllers.update_controller.check_app_update", return_value={"ok": True, "has_update": False}),
                    mock.patch(
                        "ui.controllers.update_controller.check_fizgig_update",
                        return_value={
                            "ok": True,
                            "has_update": True,
                            "local_version": "8.9.5",
                            "remote_version": "8.9.6",
                            "tag": "8.9.6",
                            "title": "Fizgig Update",
                            "html_url": "https://example.com",
                        },
                    ) as m_chk_fiz,
                    mock.patch("ui.controllers.update_controller.check_trainer_update") as m_chk_koh,
                    mock.patch.object(ctrl, "open_update_confirm_dialog") as m_open,
                ):
                    ctrl.check_for_updates(silent=False)
                    # Drain background thread queue
                    for _ in range(30):
                        root.update()
                        app._drain_ui_queue()
                        if m_open.called:
                            break
                    self.assertTrue(m_chk_fiz.called)
                    self.assertFalse(m_chk_koh.called)

                # Verify confirm dialog renders markdown cleanly & anchors buttons
                dlg_before = set(root.winfo_children())
                ctrl.open_update_confirm_dialog(
                    {"ok": True, "has_update": False},
                    {
                        "ok": True,
                        "has_update": True,
                        "engine_id": "fizgig",
                        "local_version": "8.9.5",
                        "remote_version": "8.9.6",
                        "tag": "8.9.6",
                        "commit_message": "### Highlights\n- **Anima** fix",
                        "html_url": "https://example.com",
                    },
                )
                root.update()
                new_wins = [w for w in root.winfo_children() if w not in dlg_before and isinstance(w, tk.Toplevel)]
                self.assertEqual(len(new_wins), 1)
                upd_dlg = new_wins[0]
                try:
                    self.assertLessEqual(
                        upd_dlg._btn_bar.winfo_y() + upd_dlg._btn_bar.winfo_height(),
                        upd_dlg.winfo_height() + 2,
                    )
                finally:
                    upd_dlg.destroy()
            finally:
                _cleanup_gui(root, app)


if __name__ == "__main__":
    unittest.main()
