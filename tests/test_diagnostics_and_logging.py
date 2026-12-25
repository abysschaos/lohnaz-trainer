#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
运行日志轮转、敏感信息脱敏、崩溃报告、硬件诊断导出、排障日志包与系统编译工具链补装专项测试。
"""

import json
import sys
import tempfile
import tkinter as tk
import unittest
import zipfile
from pathlib import Path
from unittest import mock

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core import (
    detect_missing_system_toolchains,
    export_diagnostic_bundle,
    export_doctor_report,
    generate_toolchain_install_script,
    init_app_logging,
    log_app_event,
    record_crash_report,
    sanitize_config_for_support,
    sanitize_log_text,
    shutdown_app_logging,
)
from ui.widgets import show_error_report_dialog, show_text_viewer_dialog


class DiagnosticsAndLoggingTests(unittest.TestCase):
    def tearDown(self):
        shutdown_app_logging()

    def test_sanitize_log_text_and_config_redacts_secrets(self):
        raw = (
            "Uploading with token hf_abcdefghij1234567890 and Bearer mysecretbearer9999 "
            "url=https://r2.example.com/ds.zip?X-Amz-Credential=AKIA123456&X-Amz-Signature=deadbeef1234 "
            '{"kaggle_key": "kag_super_secret_12345", "r2_secret_access_key": "r2_sec_998877"}'
        )
        cleaned = sanitize_log_text(raw)
        self.assertNotIn("hf_abcdefghij1234567890", cleaned)
        self.assertNotIn("mysecretbearer9999", cleaned)
        self.assertNotIn("deadbeef1234", cleaned)
        self.assertNotIn("AKIA123456", cleaned)
        self.assertNotIn("kag_super_secret_12345", cleaned)
        self.assertNotIn("r2_sec_998877", cleaned)
        self.assertIn("***REDACTED***", cleaned)

        cfg = {
            "lora_name": "safe_name",
            "hf_token": "hf_secret_abc1234567",
            "r2_secret_access_key": "very_secret_r2_val",
            "r2_dataset_url": "https://cdn.example.com/a.zip?X-Amz-Signature=sig123456",
        }
        scfg = sanitize_config_for_support(cfg)
        self.assertEqual(scfg["lora_name"], "safe_name")
        self.assertEqual(scfg["hf_token"], "***REDACTED***")
        self.assertEqual(scfg["r2_secret_access_key"], "***REDACTED***")
        self.assertNotIn("sig123456", scfg["r2_dataset_url"])

    def test_logging_crash_doctor_export_and_support_bundle_redaction(self):
        with tempfile.TemporaryDirectory() as tmp:
            proj = Path(tmp)
            try:
                init_app_logging(proj)
                log_app_event("INFO", "启动测试 token=hf_secretlog99887766", project_root=proj)
                log_app_event("ERROR", "模拟运行错误 fail_detail=123", project_root=proj)

                try:
                    raise ValueError("boom with hf_crashsecret12345")
                except ValueError:
                    exc_type, exc_val, exc_tb = sys.exc_info()
                    crash_path = record_crash_report(
                        exc_type,
                        exc_val,
                        exc_tb,
                        context={"engine_id": "kohaku", "hf_token": "hf_ctxsecret12345"},
                        source="unit_test",
                        project_root=proj,
                    )

                self.assertTrue(crash_path.is_file())
                crash_txt = crash_path.read_text(encoding="utf-8")
                self.assertNotIn("hf_crashsecret12345", crash_txt)
                self.assertNotIn("hf_ctxsecret12345", crash_txt)
                self.assertIn("ValueError", crash_txt)

                (proj / "local_config.json").write_text(
                    json.dumps({"lora_name": "demo", "hf_token": "hf_localcfg9999999", "kaggle_key": "secret_kag_00"}),
                    encoding="utf-8",
                )

                raw_rep = {"os": "Windows", "python": "3.12.12", "missing": []}
                txt_out = export_doctor_report(
                    "Doctor Body OK",
                    raw_rep,
                    proj / "exports" / "doc.txt",
                    engine_id="kohaku",
                    python_exe=str(proj / "venv" / "python.exe"),
                    project_root=proj,
                )
                json_out = export_doctor_report(
                    "Doctor Body OK",
                    raw_rep,
                    proj / "exports" / "doc.json",
                    engine_id="kohaku",
                    python_exe=str(proj / "venv" / "python.exe"),
                    project_root=proj,
                )
                self.assertTrue(txt_out.is_file())
                self.assertIn("Doctor Body OK", txt_out.read_text(encoding="utf-8"))
                parsed_json = json.loads(json_out.read_text(encoding="utf-8"))
                self.assertEqual(parsed_json["engine_id"], "kohaku")
                self.assertEqual(parsed_json["report"]["python"], "3.12.12")

                bundle_zip = export_diagnostic_bundle(
                    proj / "exports" / "bundle.zip",
                    project_root=proj,
                    app_context={"engine_id": "kohaku", "hf_token": "hf_bundle_secret_11"},
                    monitor_text="console output Bearer secret_console_tok_999",
                    extra_error_text="Current Error Trace hf_err_secret_223344",
                    latest_doctor_text="Latest Doc Summary",
                    latest_doctor_raw=raw_rep,
                )
                self.assertTrue(bundle_zip.is_file())
                with zipfile.ZipFile(bundle_zip, "r") as zf:
                    names = set(zf.namelist())
                    self.assertIn("system_summary.json", names)
                    self.assertIn("logs/app.log", names)
                    self.assertIn("logs/errors.log", names)
                    self.assertIn("ui_monitor_tail.txt", names)
                    self.assertIn("current_error.txt", names)
                    self.assertIn("latest_doctor_report.txt", names)
                    self.assertTrue(any(n.startswith("crash_reports/crash_") for n in names))

                    joined = "\n".join(zf.read(n).decode("utf-8", errors="ignore") for n in names)
                    for secret in (
                        "hf_secretlog99887766",
                        "hf_crashsecret12345",
                        "hf_ctxsecret12345",
                        "hf_localcfg9999999",
                        "secret_kag_00",
                        "hf_bundle_secret_11",
                        "secret_console_tok_999",
                        "hf_err_secret_223344",
                    ):
                        self.assertNotIn(secret, joined)
            finally:
                shutdown_app_logging()

    def test_detect_missing_system_toolchains_and_script_generation(self):
        rep = {
            "torch_cuda": "13.0",
            "msvc": {"needed": True, "cl_on_path": False, "vswhere_sees_vs": False},
            "missing": [
                {"what": "no MSVC C++ build tools (kernel compilation needs cl.exe)", "fix": "..."},
                {"what": "no CUDA toolkit nvcc (TileLang JIT needs it)", "fix": "..."},
                {"what": "no Windows SDK (kernel JIT links against it)", "fix": "..."},
            ],
        }
        info = detect_missing_system_toolchains(rep)
        self.assertTrue(info["needs_any"])
        self.assertTrue(info["needs_msvc"])
        self.assertTrue(info["needs_win_sdk"])
        self.assertTrue(info["needs_cuda_toolkit"])
        self.assertEqual(info["torch_cuda"], "13.0")

        ok_info = detect_missing_system_toolchains({"missing": [], "msvc": {"cl_on_path": True}})
        self.assertFalse(ok_info["needs_any"])

        with tempfile.TemporaryDirectory() as tmp:
            ps_path = generate_toolchain_install_script(info, project_root=Path(tmp))
            self.assertTrue(ps_path.is_file())
            txt = ps_path.read_text(encoding="utf-8-sig")
            self.assertIn("modify --installPath", txt)
            self.assertIn("--source winget", txt)
            self.assertIn("Microsoft.VisualStudio.2022.BuildTools", txt)
            self.assertIn("Microsoft.VisualStudio.Workload.VCTools", txt)
            self.assertIn("Microsoft.WindowsSDK.10.0.22621", txt)
            self.assertIn("Nvidia.CUDA", txt)
            self.assertIn("13.0", txt)

            # 仅缺 Windows SDK 时应当只走独立 SDK 安装，不再触发 VS Build Tools 或 CUDA 重装
            sdk_only_info = {
                "needs_any": True,
                "needs_msvc": False,
                "needs_win_sdk": True,
                "needs_cuda_toolkit": False,
                "torch_cuda": "13.0",
            }
            sdk_ps = generate_toolchain_install_script(sdk_only_info, project_root=Path(tmp))
            sdk_txt = sdk_ps.read_text(encoding="utf-8-sig")
            self.assertIn("Microsoft.WindowsSDK.10.0.22621", sdk_txt)
            self.assertNotIn("Microsoft.VisualStudio.2022.BuildTools", sdk_txt)
            self.assertNotIn("Nvidia.CUDA", sdk_txt)

    def test_error_report_dialog_and_text_viewer_extra_buttons_ui(self):
        try:
            root = tk.Tk()
        except tk.TclError as err:
            self.skipTest(f"当前无图形显示环境：{err}")
        root.withdraw()
        try:
            clicked = []
            md_sample = (
                "# 一级标题\n"
                "## 二级标题\n"
                "- **粗体条目** 与 `行内代码` 测试\n"
                "> 引用说明提示\n"
                "| 列A | 列B |\n"
                "| --- | --- |\n"
                "| 值1 | 值2 |\n"
                "```bash\n"
                "pip install demo\n"
                "```\n"
            )
            dlg = show_text_viewer_dialog(
                root,
                "诊断报告",
                "头部信息",
                "#89b4fa",
                md_sample,
                size=(720, 560),
                extra_buttons=[
                    ("⚡ 一键补装编译工具链 (MSVC+CUDA)", "#fab387", "#11111b", lambda _d=None: clicked.append("tc")),
                    ("💾 导出诊断报告", "#f9e2af", lambda _d=None: clicked.append("export")),
                ],
            )
            self.assertTrue(dlg.winfo_exists())
            dlg.update_idletasks()
            rendered = dlg._text_widget.get("1.0", tk.END)
            self.assertNotIn("## ", rendered)
            self.assertNotIn("**", rendered)
            self.assertNotIn("```", rendered)
            self.assertNotIn("`行内代码`", rendered)
            self.assertIn("一级标题", rendered)
            self.assertIn("行内代码", rendered)
            # 确认底部操作栏在窗口内高度 > 0 且弹窗宽度足够容纳全部 4 个按钮不被挤截
            self.assertGreater(dlg._btn_bar.winfo_height(), 10)
            self.assertLessEqual(
                dlg._btn_bar.winfo_y() + dlg._btn_bar.winfo_height(),
                dlg.winfo_height(),
            )
            self.assertGreaterEqual(dlg.winfo_width(), dlg._btn_bar.winfo_reqwidth())
            dlg.destroy()

            err_dlg = show_error_report_dialog(
                root,
                "捕获异常",
                "测试异常摘要",
                "Traceback (most recent call last):\n  ValueError: demo",
                crash_path="logs/crash_reports/crash_demo.txt",
                on_export_bundle=lambda **kw: clicked.append(kw.get("extra_error_text", "")),
            )
            self.assertTrue(err_dlg.winfo_exists())
            err_dlg.destroy()
        finally:
            try:
                root.destroy()
            except Exception:
                pass


if __name__ == "__main__":
    unittest.main()
