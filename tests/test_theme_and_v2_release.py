#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Release v2.0.0 alignment, repository rename fallback, and Dark/White dual UI theme tests."""

import gc
import json
import sys
import tkinter as tk
import unittest
from pathlib import Path
from unittest import mock

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core import (
    APP_LEGACY_REPO,
    APP_REPO,
    APP_TARGET_REPO,
    check_app_update,
    load_app_version,
    normalize_local_config,
)
from ui.app import ModernLocalTrainerGUI
from ui.theme import (
    DARK_PALETTE,
    LIGHT_PALETTE,
    PALETTE,
    resolve_preset_button_bg,
    set_palette_mode,
)
from ui.widgets import show_text_viewer_dialog


def _cleanup_gui(root, app) -> None:
    if app is not None:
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
    set_palette_mode("dark")
    gc.collect()


class TestThemeAndV2Release(unittest.TestCase):
    def tearDown(self):
        set_palette_mode("dark")

    def test_v2_release_version_repo_and_changelog_alignment(self):
        version_text = (PROJECT_ROOT / "VERSION").read_text(encoding="utf-8").strip()
        self.assertEqual(version_text, "2.0.0")
        self.assertEqual(load_app_version(), "2.0.0")
        self.assertEqual(APP_REPO, "abysschaos/lohnaz-trainer")
        self.assertEqual(APP_TARGET_REPO, "abysschaos/lohnaz-trainer")
        self.assertEqual(APP_LEGACY_REPO, "abysschaos/kaggle-moss-lora-pipeline")

        changelog_text = (PROJECT_ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
        self.assertIn("## [2.0.0]", changelog_text)
        self.assertIn("https://github.com/abysschaos/lohnaz-trainer/compare/v1.10.7...v2.0.0", changelog_text)

    def test_check_app_update_falls_back_from_new_repo_to_legacy_repo(self):
        called_urls = []
        valid_body = json.dumps({
            "tag_name": "v2.0.0",
            "name": "Lohnaz Trainer v2.0.0",
            "body": "Multi-engine release",
            "html_url": "https://github.com/abysschaos/kaggle-moss-lora-pipeline/releases/tag/v2.0.0",
            "assets": [
                {
                    "name": "Lohnaz_Trainer_v2.0.0_Windows.zip",
                    "browser_download_url": "https://example.invalid/Lohnaz_Trainer_v2.0.0_Windows.zip",
                    "size": 123456,
                }
            ],
        })

        def _fake_get(url, **_kwargs):
            called_urls.append(url)
            if "abysschaos/lohnaz-trainer" in url:
                raise RuntimeError("HTTP 404 Not Found")
            if "abysschaos/kaggle-moss-lora-pipeline" in url:
                return valid_body
            raise RuntimeError(f"Unexpected URL: {url}")

        with mock.patch("core.updater._http_get_text", side_effect=_fake_get):
            res = check_app_update("1.10.7")

        self.assertTrue(res["ok"])
        self.assertTrue(res["has_update"])
        self.assertEqual(res["remote_version"], "2.0.0")
        self.assertEqual(res["zip_name"], "Lohnaz_Trainer_v2.0.0_Windows.zip")
        self.assertGreaterEqual(len(called_urls), 2)
        self.assertIn("abysschaos/lohnaz-trainer", called_urls[0])
        self.assertIn("abysschaos/kaggle-moss-lora-pipeline", called_urls[1])

    def test_dual_palette_parity_and_config_normalization(self):
        self.assertEqual(set(DARK_PALETTE.keys()), set(LIGHT_PALETTE.keys()))
        self.assertEqual(LIGHT_PALETTE["card_bg"], "#f4f6fa")
        self.assertEqual(LIGHT_PALETTE["bg_dark"], "#e8ecf2")
        self.assertEqual(LIGHT_PALETTE["surface_deep"], "#eef1f6")
        self.assertEqual(LIGHT_PALETTE["text_main"], "#383d52")
        self.assertNotEqual(LIGHT_PALETTE["card_bg"].lower(), "#ffffff")
        self.assertEqual(DARK_PALETTE["mode"], "dark")
        self.assertEqual(LIGHT_PALETTE["mode"], "light")

        set_palette_mode("light")
        self.assertEqual(PALETTE["mode"], "light")
        self.assertEqual(PALETTE["card_bg"], "#f4f6fa")
        self.assertEqual(resolve_preset_button_bg("#45475a", LIGHT_PALETTE), LIGHT_PALETTE["border"])
        self.assertEqual(resolve_preset_button_bg("#313244", LIGHT_PALETTE), LIGHT_PALETTE["input_bg"])

        set_palette_mode("dark")
        self.assertEqual(PALETTE["mode"], "dark")
        self.assertEqual(PALETTE["card_bg"], "#1e1e2e")
        self.assertEqual(resolve_preset_button_bg("#45475a", DARK_PALETTE), "#45475a")

        self.assertEqual(normalize_local_config({"ui_theme": "white"})["ui_theme"], "light")
        self.assertEqual(normalize_local_config({"ui_theme": "light"})["ui_theme"], "light")
        self.assertEqual(normalize_local_config({"ui_theme": "dark"})["ui_theme"], "dark")
        self.assertEqual(normalize_local_config({})["ui_theme"], "dark")

    def test_gui_live_theme_switch_preserves_state_and_light_dialog_rendering(self):
        try:
            root = tk.Tk()
        except tk.TclError as err:
            self.skipTest(f"当前无图形显示环境：{err}")
        root.withdraw()
        app = None
        dlg = None
        try:
            with (
                mock.patch.object(ModernLocalTrainerGUI, "_start_background_probes", lambda self: None),
                mock.patch("ui.app.load_local_config", return_value={}),
                mock.patch("ui.app.save_local_config"),
            ):
                app = ModernLocalTrainerGUI(root)
                self.assertEqual(app.ui_theme, "dark")
                self.assertEqual(app.var_ui_theme.get(), "dark")
                header_id_before = str(app.header_frame)
                notebook_id_before = str(app.notebook)

                app.select_tab("train")
                expected_tab = app.notebook.index(app.notebook.select())
                app.monitor.record_loss_point(10, 0.321)
                app.monitor.console.insert(tk.END, "hello theme\n")
                app.highlight_active_preset("style")

                # 原地切换至护眼浅色 UI（零销毁重建）
                mode_after = app.toggle_ui_theme()
                self.assertEqual(mode_after, "light")
                self.assertEqual(app.ui_theme, "light")
                self.assertEqual(app.var_ui_theme.get(), "light")
                self.assertEqual(PALETTE["mode"], "light")
                self.assertEqual(app.card_bg, "#f4f6fa")
                self.assertEqual(str(app.header_frame), header_id_before)
                self.assertEqual(str(app.notebook), notebook_id_before)
                self.assertEqual(app.notebook.index(app.notebook.select()), expected_tab)
                self.assertEqual(len(app.monitor.loss_history), 1)
                self.assertIn("hello theme", app.monitor.get_console_text())
                self.assertEqual(app._active_preset_id, "style")

                # 验证浅色主题下的富文本弹窗底色与无原始 Markdown 符号泄露
                dlg = show_text_viewer_dialog(
                    root,
                    "Light Test",
                    "Header",
                    PALETTE["accent_blue"],
                    "# Title\n- **Bold** item with `code`",
                )
                self.assertEqual(str(dlg.cget("bg")).lower(), "#f4f6fa")
                self.assertEqual(str(dlg._text_widget.cget("bg")).lower(), "#eef1f6")
                rendered = dlg._text_widget.get("1.0", tk.END)
                self.assertNotIn("# ", rendered)
                self.assertNotIn("**", rendered)
                self.assertNotIn("`", rendered)
                dlg.destroy()
                dlg = None

                # 原地切回暗色 UI（零销毁重建）
                mode_back = app.toggle_ui_theme()
                self.assertEqual(mode_back, "dark")
                self.assertEqual(app.ui_theme, "dark")
                self.assertEqual(app.var_ui_theme.get(), "dark")
                self.assertEqual(PALETTE["mode"], "dark")
                self.assertEqual(str(app.header_frame), header_id_before)
                self.assertEqual(str(app.notebook), notebook_id_before)
        finally:
            if dlg is not None:
                try:
                    dlg.destroy()
                except Exception:
                    pass
            _cleanup_gui(root, app)

    def test_fizgig_cloud_jsonl_captions_and_t4_safeguards(self):
        import tempfile
        import train_fizgig_cloud as tfc

        with tempfile.TemporaryDirectory() as td:
            ds_dir = Path(td)
            jsonl_lines = [
                json.dumps({"image": "sub/a.png", "tags": ["1girl", "blue hair"]}, ensure_ascii=False),
                json.dumps({"file_name": "b.jpg", "short": "a calm portrait"}, ensure_ascii=False),
            ]
            (ds_dir / "train.jsonl").write_text("\n".join(jsonl_lines), encoding="utf-8")
            cmap = tfc._load_jsonl_caption_map(ds_dir)
            self.assertEqual(cmap["a.png"], "1girl, blue hair")
            self.assertEqual(cmap["a"], "1girl, blue hair")
            self.assertEqual(cmap["b.jpg"], "a calm portrait")
            self.assertEqual(cmap["b"], "a calm portrait")

        t4 = [{"index": 0, "name": "Tesla T4", "total_gb": 14.56, "sm": 75}]
        cfg_low, env_low, _ = tfc.plan_cloud_vram_safeguards(
            {"family": "krea2", "precision": "bf16", "resolution": 512, "compile_mode": "auto", "sample_every": 0},
            t4,
        )
        self.assertEqual(cfg_low["precision"], "nf4")
        self.assertEqual(cfg_low["compile_mode"], "off")
        self.assertEqual(env_low.get("FIZGIG_PREVIEW_LOWMEM"), "1")

        cfg_hi, _, _ = tfc.plan_cloud_vram_safeguards(
            {"family": "krea2", "precision": "nf4", "resolution": 896, "compile_mode": "off", "blocks_swap": 0, "optimizer": "adamw", "sample_every": 0},
            t4,
        )
        self.assertEqual(cfg_hi["precision"], "int8")
        self.assertEqual(cfg_hi["blocks_swap"], -1)
        self.assertEqual(cfg_hi["optimizer"], "adamw8bit")

        cfg_int8, _, _ = tfc.plan_cloud_vram_safeguards(
            {"family": "krea2", "precision": "int8", "resolution": 1024, "compile_mode": "off", "blocks_swap": 0, "sample_every": 0},
            t4,
        )
        self.assertEqual(cfg_int8["blocks_swap"], -1)

    def test_cloud_packaging_samefile_and_local_output_dir_and_cli_warning_filter(self):
        import tempfile
        import train_fizgig_cloud as tfc
        import train_fizgig_local as tfl
        from core import kaggle_bridge as kb

        # 1. package_cloud_outputs must tolerate metrics_jsonl already inside cold_out_dir
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fiz_out = root / "fiz_out"
            cold_out = root / "output"
            fiz_out.mkdir()
            cold_out.mkdir()
            (fiz_out / "demo.safetensors").write_bytes(b"ok")
            m_path = cold_out / "metrics.jsonl"
            m_path.write_text('{"step": 1, "loss": 0.1}\n', encoding="utf-8")
            zip_p = tfc.package_cloud_outputs(
                fiz_out,
                cold_out,
                m_path,
                {"lora_name": "demo", "family": "anima", "epochs": 1, "precision": "bf16", "resolution": 512},
                0,
            )
            self.assertTrue(zip_p.is_file())
            self.assertTrue((cold_out / "demo-comfy.safetensors").is_file())

        # 2. normalize_fizgig_options must carry output_dir into cfg
        parser = tfl.build_arg_parser()
        args = parser.parse_args(["--family", "anima", "--lora_name", "t", "--output_dir", "custom_out"])
        cfg, _ = tfl.normalize_fizgig_options(args)
        self.assertEqual(cfg["output_dir"], "custom_out")

        # 3. _probe_kernel_failure_message must ignore Kaggle CLI outdated version warning
        fake_res = mock.Mock(
            returncode=0,
            stdout="Warning: Looks like you're using an outdated `kaggle` version (installed: 2.2.5)\n",
        )
        with (
            mock.patch.object(kb, "_resolve_kaggle_python_exe", return_value="python"),
            mock.patch.object(kb.subprocess, "run", return_value=fake_res),
        ):
            self.assertEqual(kb._probe_kernel_failure_message("u/s", {"cmd": ["kaggle"]}, {}), "")


if __name__ == "__main__":
    unittest.main()
