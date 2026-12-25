#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""M3 & M4 Regression Tests: Anima helper patch, toolchain probe, Krea 2 local loop, Fizgig cloud loop, and GUI routing."""

import argparse
import ast
import gc
import json
import os
import subprocess
import sys
import tempfile
import tkinter as tk
import unittest
from pathlib import Path
from unittest import mock

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.engines import FizgigKrea2Adapter, get_adapter
from core.env_manager import probe_host_system_toolchains
from core.kaggle_bridge import (
    build_cloud_config_payload,
    export_manual_upload_bundle,
    extract_kaggle_outputs_from_dir,
    stage_interactive_notebook_bundle,
    stage_kernel_bundle,
)
import train_fizgig_cloud
import train_fizgig_local
from ui.app import ModernLocalTrainerGUI


def _write_dummy_image(path: Path, payload: bytes = b"PNGDUMMY") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)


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
    gc.collect()


class TestM3M4FizgigKrea2AndCloud(unittest.TestCase):
    def test_anima_helper_patch_is_idempotent_and_compiles(self):
        with tempfile.TemporaryDirectory() as tmp:
            fake_dir = Path(tmp) / "Fizgig"
            driver_path = fake_dir / "src" / "fizgig" / "anima" / "driver.py"
            driver_path.parent.mkdir(parents=True, exist_ok=True)
            driver_src = (
                "import os\n"
                "HELPER = 'circlestone-labs/Anima-Base-v1.0-Diffusers'\n"
                "class _TextEncoder:\n"
                "    def __init__(self, path, device):\n"
                '        self.tok = (os.environ["FIZGIG_ANIMA_HELPER_DIR"], subfolder="tokenizer", local_files_only=True)\n'
                '        self.t5 = os.path.join(os.environ["FIZGIG_ANIMA_HELPER_DIR"], "t5_tokenizer", "tokenizer.json")\n'
            )
            driver_src = driver_src.replace(
                '(os.environ["FIZGIG_ANIMA_HELPER_DIR"], subfolder="tokenizer", local_files_only=True)',
                'AutoTokenizer.from_pretrained(os.environ["FIZGIG_ANIMA_HELPER_DIR"], subfolder="tokenizer", local_files_only=True)',
            )
            driver_path.write_text(driver_src, encoding="utf-8")

            res1 = train_fizgig_local.apply_fizgig_compatibility_patches(fake_dir)
            self.assertTrue(res1["ok"])
            self.assertIn("anima/driver.py", res1["patched"])

            patched_txt = driver_path.read_text(encoding="utf-8")
            self.assertIn("def _resolve_anima_helper_dir():", patched_txt)
            self.assertNotIn('os.environ["FIZGIG_ANIMA_HELPER_DIR"]', patched_txt)
            compile(patched_txt, str(driver_path), "exec")

            res2 = train_fizgig_local.apply_fizgig_compatibility_patches(fake_dir)
            self.assertEqual(res2["patched"], [])
            self.assertIn("anima/driver.py", res2["skipped"])

    def test_ensure_anima_helper_files_fetches_and_skips_cached(self):
        with tempfile.TemporaryDirectory() as tmp:
            helper_dir = Path(tmp) / "anima_diffusers"
            calls = []

            def _fake_download(urls, dest, **kwargs):
                calls.append(Path(dest).relative_to(helper_dir).as_posix())
                Path(dest).parent.mkdir(parents=True, exist_ok=True)
                Path(dest).write_bytes(b"ok-helper-data")
                return {"ok": True, "path": str(dest), "bytes": 14}

            with (
                mock.patch("core.wheel_cache.download_file_resumable", side_effect=_fake_download),
                mock.patch("core.kaggle_bridge.detect_system_proxy_url", return_value=""),
            ):
                out_dir = train_fizgig_local.ensure_anima_helper_files(helper_dir)
                self.assertEqual(out_dir, helper_dir.resolve())
                self.assertEqual(sorted(calls), sorted(train_fizgig_local.ANIMA_HELPER_FILES))

                calls.clear()
                train_fizgig_local.ensure_anima_helper_files(helper_dir)
                self.assertEqual(calls, [])

    def test_probe_host_system_toolchains_schema_and_posix(self):
        expected_keys = {
            "needs_any",
            "needs_msvc",
            "needs_win_sdk",
            "needs_cuda_toolkit",
            "has_msvc",
            "has_win_sdk",
            "has_cuda_toolkit",
            "torch_cuda",
        }
        cur = probe_host_system_toolchains("12.8")
        self.assertTrue(expected_keys.issubset(cur.keys()))
        self.assertEqual(cur["torch_cuda"], "12.8")

        with mock.patch("core.env_manager.os.name", "posix"):
            posix_res = probe_host_system_toolchains("12.8")
            self.assertFalse(posix_res["needs_any"])
            self.assertTrue(posix_res["has_msvc"])
            self.assertTrue(posix_res["has_win_sdk"])
            self.assertTrue(posix_res["has_cuda_toolkit"])

    def test_krea2_int8_convrot_guard_and_presets(self):
        base_ns = argparse.Namespace(
            family="krea2",
            precision="int8",
            algo="lora",
            rank=16,
            alpha=16.0,
            lokr_factor=8,
            lr="8e-5",
            epochs=12,
            save_every=2,
            optimizer="adamw8bit",
            ema="0.98",
            lr_scheduler="constant",
            warmup_steps=0,
            grad_acc=1,
            resolution=1024,
            seed=42,
            compile_mode="auto",
            blocks_swap=-1,
            mode="fresh",
            lora_name="krea2_test",
            trigger_word="",
            repeats=1,
            transformer_path="",
            text_encoder_path="C:/models/qwen3vl_4b_int8_convrot.safetensors",
            vae_path="",
            speed_lora_path="",
            comfy_models_dir="",
            copy_to_comfy_loras=False,
            resume_from="",
            init_from="",
            active_gpus=1,
            skip_cache=False,
            sample_every=0,
            sample_prompt="",
        )
        with self.assertRaises(ValueError) as ctx:
            train_fizgig_local.normalize_fizgig_options(base_ns)
        self.assertIn("int8_convrot", str(ctx.exception))

        base_ns.text_encoder_path = "C:/models/qwen3vl_4b_fp8_scaled.safetensors"
        cfg, _warns = train_fizgig_local.normalize_fizgig_options(base_ns)
        self.assertEqual(cfg["family"], "krea2")

        adapter = FizgigKrea2Adapter()
        preset_ids = {p["id"] for p in adapter.get_presets()}
        expected_ids = {
            "krea2_char_int8",
            "krea2_nf4_lowvram",
            "krea2_dual_share",
            "krea2_8g_swapped",
            "krea2_style_lokr",
        }
        self.assertTrue(expected_ids.issubset(preset_ids))

    def test_plan_fizgig_vram_safeguards_krea2_tiers(self):
        # 8GB sm89: nf4 -> int8 + blocks_swap=-1 + compile_mode=off + adamw8bit + sample_every=0
        c8, e8, n8 = train_fizgig_local.plan_fizgig_vram_safeguards(
            {
                "family": "krea2",
                "precision": "nf4",
                "resolution": 896,
                "compile_mode": "auto",
                "optimizer": "adamw",
                "blocks_swap": 0,
                "sample_every": 2,
            },
            detected_gpus=[{"index": 0, "total_gb": 8.0, "arch": "sm89"}],
            gpu_ids=["0"],
        )
        self.assertEqual(c8["precision"], "int8")
        self.assertEqual(c8["blocks_swap"], -1)
        self.assertEqual(c8["compile_mode"], "off")
        self.assertEqual(c8["optimizer"], "adamw8bit")
        self.assertEqual(c8["sample_every"], 0)
        self.assertEqual(e8.get("FIZGIG_PREVIEW_LOWMEM"), "1")
        self.assertTrue(len(n8) >= 2)

        # 12GB sm86 + 1024px: nf4 -> int8 + blocks_swap=-1
        c12, e12, _ = train_fizgig_local.plan_fizgig_vram_safeguards(
            {"family": "krea2", "precision": "nf4", "resolution": 1024, "compile_mode": "auto", "blocks_swap": 0},
            detected_gpus=[{"index": 0, "total_gb": 12.0, "arch": "sm86"}],
            gpu_ids=["0"],
        )
        self.assertEqual(c12["precision"], "int8")
        self.assertEqual(c12["blocks_swap"], -1)
        self.assertEqual(e12.get("FIZGIG_PREVIEW_LOWMEM"), "1")

        # 15GB T4 sm75 + 896px: bf16 -> nf4, compile_mode auto -> off
        c15, e15, _ = train_fizgig_local.plan_fizgig_vram_safeguards(
            {"family": "krea2", "precision": "bf16", "resolution": 896, "compile_mode": "auto", "blocks_swap": 0},
            detected_gpus=[{"index": 0, "total_gb": 15.0, "arch": "sm75"}],
            gpu_ids=["0"],
        )
        self.assertEqual(c15["precision"], "nf4")
        self.assertEqual(c15["compile_mode"], "off")
        self.assertEqual(e15.get("FIZGIG_PREVIEW_LOWMEM"), "1")

    def test_audit_fizgig_dataset_krea2_rules_and_dry_check(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ds = root / "krea_ds"
            _write_dummy_image(ds / "1.png", b"img1")
            _write_dummy_image(ds / "2.png", b"img2")
            _write_dummy_image(ds / "3.png", b"img3")
            _write_dummy_image(ds / "4.png", b"img4")

            (ds / "1.txt").write_text("1girl, blue eyes, smiling, red hair, coat, hat, outdoor", encoding="utf-8")
            (ds / "2.txt").write_text("A calm studio portrait of a woman standing without a hat in warm sunlight.", encoding="utf-8")
            (ds / "3.txt").write_text('A bright yellow street sign reading "Do not enter" stands beside a brick wall.', encoding="utf-8")
            (ds / "4.txt").write_text(" ".join(["sunlight"] * 460), encoding="utf-8")

            staged = train_fizgig_local.stage_fizgig_dataset(
                [{"name": "krea", "path": str(ds), "repeats": 1}],
                root / "stage",
                root / "cache",
            )
            audit = train_fizgig_local.audit_fizgig_dataset(staged, family="krea2")
            self.assertEqual(audit["family"], "krea2")
            self.assertEqual(audit["tag_heavy_captions"], 1)
            self.assertEqual(audit["negation_captions"], 1)
            self.assertEqual(audit["overlong_captions"], 1)

            rc = train_fizgig_local.main([
                "--dry_config_check",
                "--family", "krea2",
                "--precision", "nf4",
                "--simulate_vram_gb", "8",
                "--data_dir", str(ds),
                "--lora_name", "krea2_sim8g_check",
            ])
            self.assertEqual(rc, 0)

    def test_train_fizgig_cloud_stdlib_only_dry_check_and_coordinator(self):
        cloud_path = PROJECT_ROOT / "train_fizgig_cloud.py"
        src = cloud_path.read_text(encoding="utf-8")
        self.assertIn("CLOUD_GUI_CONFIG_JSON = None", src)

        tree = ast.parse(src, filename=str(cloud_path))
        stdlib = set(sys.stdlib_module_names)
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".", 1)[0]
                    self.assertIn(top, stdlib, f"Non-stdlib top-level import found: {top}")
            elif isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".", 1)[0]
                self.assertIn(top, stdlib, f"Non-stdlib top-level from-import found: {top}")

        for fam in ("anima", "krea2"):
            proc = subprocess.run(
                [sys.executable, str(cloud_path), "--dry_config_check", "--family", fam],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                cwd=str(PROJECT_ROOT),
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr or proc.stdout)
            data = json.loads(proc.stdout)
            self.assertTrue(data["ok"])
            self.assertEqual(data["engine"], "fizgig")
            self.assertEqual(data["family"], fam)
            self.assertEqual(data["compile_mode"], "off")
            self.assertIn("latents", data["cache_commands"])
            self.assertIn("text", data["cache_commands"])
            self.assertTrue(isinstance(data["train_lead_command"], list))

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "out"
            worker_dir = Path(tmp) / "worker"
            ep_dir = out_dir / ".helper_share" / "000001"
            ep_dir.mkdir(parents=True, exist_ok=True)
            (ep_dir / "start.safetensors").write_bytes(b"SF")
            (ep_dir / "job.json").write_text(json.dumps({"epoch": 1}), encoding="utf-8")

            coord = train_fizgig_cloud.CloudTrainingShareCoordinator(out_dir, worker_dir, "demo")
            sent = coord.step_once()
            self.assertEqual(sent, 1)
            self.assertTrue((out_dir / ".helper_share.json").is_file())
            job_file = worker_dir / "000001.job.json"
            self.assertTrue(job_file.is_file())
            job_data = json.loads(job_file.read_text(encoding="utf-8"))
            self.assertTrue(job_data["start"].endswith("start.safetensors"))
            self.assertTrue(job_data["out"].endswith("theirs.safetensors"))

    def test_kaggle_bridge_dual_engine_routing_and_output_filtering(self):
        with tempfile.TemporaryDirectory() as tmp:
            stage_root = Path(tmp) / "stage"
            export_root = Path(tmp) / "export"

            fiz_params = {
                "lora_name": "my_krea2_demo",
                "trigger_word": "sks",
                "repeats": 1,
                "epochs": 10,
                "steps": 0,
                "save_every": 2,
                "rank": 16,
                "alpha": 16.0,
                "algo": "lora",
                "lokr_factor": 8,
                "lr": "8e-5",
                "optimizer": "adamw8bit",
                "lr_scheduler": "constant",
                "warmup_steps": 0,
                "grad_acc": 1,
                "ema": "0.98",
                "precision": "nf4",
                "resolution": 896,
                "seed": 42,
                "compile_mode": "off",
            }
            fiz_opts = {
                "engine": "fizgig",
                "model_family": "krea2",
                "accelerator": "NvidiaTeslaT4",
                "dataset_source": "hf",
                "hf_dataset_repo": "demo_user/demo_ds",
            }

            payload = build_cloud_config_payload(fiz_params, fiz_opts)
            self.assertEqual(payload["engine"], "fizgig")
            self.assertEqual(payload["model_family"], "krea2")

            sdir, info = stage_kernel_bundle(
                fiz_params, fiz_opts, "demo_user", "demo_user/ds", "krea2-job", stage_root=stage_root
            )
            self.assertEqual(info["metadata"]["code_file"], "train_fizgig_cloud.py")
            self.assertEqual(info["metadata"]["dataset_sources"], [])
            injected_script = (sdir / "train_fizgig_cloud.py").read_text(encoding="utf-8")
            self.assertNotIn("CLOUD_GUI_CONFIG_JSON = None", injected_script)
            self.assertIn("my_krea2_demo", injected_script)

            nb_dir, nb_info = stage_interactive_notebook_bundle(
                fiz_params, fiz_opts, "demo_user", "demo_user/ds", "krea2-nb", stage_root=stage_root
            )
            self.assertEqual(nb_info["metadata"]["code_file"], "train_fizgig_krea2_interactive.ipynb")
            nb_txt = (nb_dir / "train_fizgig_krea2_interactive.ipynb").read_text(encoding="utf-8")
            self.assertIn("/kaggle/working/train_fizgig_cloud.py", nb_txt)

            exp = export_manual_upload_bundle(fiz_params, {}, fiz_opts, export_root=export_root)
            self.assertTrue(exp["ok"])
            self.assertTrue(Path(exp["notebook_path"]).name.startswith("kaggle_fizgig_krea2_"))
            self.assertTrue(Path(exp["guide_path"]).is_file())

            # Default kohaku routing must remain train_moss.py
            koh_params = dict(fiz_params)
            koh_params.update({
                "lora_name": "moss_keep",
                "lokr_full_matrix": False,
                "lokr_decompose_both": False,
                "train_norms": False,
                "input_dropout": 0.0,
                "rank_dropout": 0.0,
                "module_dropout": 0.0,
                "dora": False,
                "weight_decay": 0.01,
                "timestep": "moss",
                "timestep_mu": 0.0,
                "text_drop": 0.1,
                "flip": False,
            })
            kdir, kinfo = stage_kernel_bundle(
                koh_params,
                {"accelerator": "NvidiaTeslaT4", "dataset_source": "hf", "hf_dataset_repo": "demo/ds"},
                "demo_user",
                "demo_user/ds",
                "moss-job",
                stage_root=stage_root,
            )
            self.assertEqual(kinfo["metadata"]["code_file"], "train_moss.py")
            self.assertTrue((kdir / "train_moss.py").is_file())

            # Output extraction filtering
            dl_dir = Path(tmp) / "dl"
            out_dir = Path(tmp) / "local_out"
            for rel in (
                "output/my_krea2_demo.safetensors",
                "output/my_krea2_demo-000004.safetensors",
                "output/snapshots/fizgig-v8.9.6/lora.safetensors",
                "output/.helper_share/000001/start.safetensors",
                "output/foo-000002-state/model.safetensors",
            ):
                p = dl_dir / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(b"SAFETENSORS_BYTES")

            ext = extract_kaggle_outputs_from_dir(dl_dir, "my_krea2_demo", str(out_dir), prune_download_dir=False)
            self.assertTrue(ext["ok"])
            names = {Path(p).name for p in ext["safetensors"]}
            self.assertIn("my_krea2_demo-comfy.safetensors", names)
            self.assertIn("my_krea2_demo-epoch0004-comfy.safetensors", names)
            self.assertNotIn("lora.safetensors", names)
            self.assertNotIn("start.safetensors", names)
            self.assertNotIn("model.safetensors", names)

    def test_gui_krea2_cloud_opts_summary_and_sanity_guard(self):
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
                self.assertTrue(app.engine_ctrl.switch_engine("krea2", "fizgig", silent=True))
                opts = app._cloud_opts()
                self.assertEqual(opts.get("engine"), "fizgig")
                self.assertEqual(opts.get("model_family"), "krea2")

                app.var_kaggle_accelerator.set("NvidiaTeslaT4")
                app.refresh_cloud_sync_summary()
                summary = app.var_cloud_sync_summary.get()
                self.assertIn("Fizgig/krea2", summary)
                self.assertIn("Training Share", summary)

                with mock.patch("ui.app.messagebox.askyesnocancel") as m_ask:
                    ok = app._confirm_cloud_batch_sanity(
                        {"resolution": 1024, "grad_acc": 4, "steps": 9999, "algo": "lora"},
                        opts,
                    )
                self.assertTrue(ok)
                self.assertEqual(m_ask.call_count, 0)
        finally:
            _cleanup_gui(root, app)


if __name__ == "__main__":
    unittest.main()
