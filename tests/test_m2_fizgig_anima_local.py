"""M2 Unit & CLI Smoke Tests: Anima 2B (Fizgig) local single-GPU & dual-GPU Training Share loop."""

import argparse
import importlib
import json
import shutil
import subprocess
import sys
import tempfile
import tomllib
import unittest
from pathlib import Path

from core.config_store import PROJECT_ROOT
from core.engines import get_adapter
from core.trainer_runner import build_engine_train_command, validate_engine_params
import train_fizgig_local


def _write_dummy_image(path: Path, payload: bytes = b"PNGDATA") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)


class TestM2FizgigAnimaLocal(unittest.TestCase):
    def test_compile_dataset_toml_matches_fizgig_schema(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ds1 = root / "ds1"
            ds2 = root / "ds2"
            _write_dummy_image(ds1 / "a.png", b"imgA")
            (ds1 / "a.txt").write_text("1girl, blue eyes, smiling", encoding="utf-8")
            _write_dummy_image(ds2 / "b.png", b"imgB")
            (ds2 / "b.txt").write_text("1boy, black hair", encoding="utf-8")

            stage_root = root / "stage"
            cache_root = root / "cache"
            subsets = [
                {"name": "char", "path": str(ds1), "repeats": 3},
                {"name": "bg", "path": str(ds2), "repeats": 1},
            ]
            staged = train_fizgig_local.stage_fizgig_dataset(subsets, stage_root, cache_root, trigger_word="sks_hero")
            toml_text = train_fizgig_local.compile_fizgig_dataset_toml(staged, resolution=1030)

            parsed = tomllib.loads(toml_text)
            self.assertEqual(parsed["general"]["resolution"], [1024, 1024])
            self.assertEqual(parsed["general"]["caption_extension"], ".txt")
            self.assertEqual(parsed["general"]["batch_size"], 1)
            self.assertEqual(len(parsed["datasets"]), 2)
            self.assertEqual(parsed["datasets"][0]["num_repeats"], 3)
            self.assertEqual(parsed["datasets"][1]["num_repeats"], 1)
            self.assertNotEqual(parsed["datasets"][0]["cache_directory"], parsed["datasets"][1]["cache_directory"])

            # 若运行时已存在 voluptuous 与 Fizgig 源码，直接用上游真实 ConfigSanitizer 验真
            fizgig_src = str((PROJECT_ROOT / "Fizgig" / "src").resolve())
            if Path(fizgig_src).is_dir() and importlib.util.find_spec("voluptuous") is not None:
                sys.path.insert(0, fizgig_src)
                try:
                    from fizgig.dataset.config import ConfigSanitizer

                    ConfigSanitizer().sanitize_user_config(parsed)
                finally:
                    sys.path.remove(fizgig_src)

    def test_stage_jsonl_and_trigger_without_mutating_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "raw_ds"
            _write_dummy_image(src / "p1.png", b"img1")
            _write_dummy_image(src / "p2.png", b"img2")
            _write_dummy_image(src / "p3.png", b"img3")
            (src / "p1.txt").write_text("sks_girl, outdoor portrait", encoding="utf-8")
            (src / "train.jsonl").write_text(
                json.dumps({"image": "p2.png", "tags": ["1girl", "red_dress"]}) + "\n",
                encoding="utf-8",
            )
            before_files = sorted(p.name for p in src.iterdir())

            staged = train_fizgig_local.stage_fizgig_dataset(
                [{"name": "s1", "path": str(src), "repeats": 2}],
                root / "stage",
                root / "cache",
                trigger_word="sks_girl",
            )
            after_files = sorted(p.name for p in src.iterdir())
            self.assertEqual(before_files, after_files)
            self.assertFalse((src / "p2.txt").exists())

            st_dir = staged[0]["image_dir"]
            p1_txt = (st_dir / "p1.txt").read_text(encoding="utf-8")
            p2_txt = (st_dir / "p2.txt").read_text(encoding="utf-8")
            p3_txt = (st_dir / "p3.txt").read_text(encoding="utf-8")
            self.assertEqual(p1_txt.lower().count("sks_girl"), 1)
            self.assertTrue(p2_txt.startswith("sks_girl, "))
            self.assertIn("1girl, red_dress", p2_txt)
            self.assertEqual(p3_txt, "sks_girl")
            self.assertEqual(staged[0]["missing_captions"], 1)

    def test_parse_subsets_manifest_filters_disabled(self):
        with tempfile.TemporaryDirectory() as tmp:
            m_path = Path(tmp) / "subsets.json"
            m_path.write_text(
                json.dumps([
                    {"name": "active", "path": str(Path(tmp) / "a"), "repeats": 4, "enabled": True},
                    {"name": "disabled", "path": str(Path(tmp) / "b"), "repeats": 9, "enabled": False},
                ]),
                encoding="utf-8",
            )
            parsed = train_fizgig_local.parse_subsets_input("", 1, str(m_path))
            self.assertEqual(len(parsed), 1)
            self.assertEqual(parsed[0]["name"], "active")
            self.assertEqual(parsed[0]["repeats"], 4)

    def test_audit_anima_dataset_detects_duplicates_and_underscores(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "ds"
            _write_dummy_image(src / "1.png", b"SAMEBYTES")
            _write_dummy_image(src / "2.png", b"SAMEBYTES")
            (src / "1.txt").write_text("1girl, long_hair, blue_eyes, school_uniform, looking_at_viewer", encoding="utf-8")
            staged = train_fizgig_local.stage_fizgig_dataset(
                [{"name": "ds", "path": str(src), "repeats": 1}],
                root / "stage",
                root / "cache",
            )
            audit = train_fizgig_local.audit_anima_dataset(staged)
            self.assertEqual(audit["total_images"], 2)
            self.assertEqual(audit["duplicate_images"], 1)
            self.assertEqual(audit["missing_captions"], 1)
            self.assertEqual(audit["underscore_heavy_captions"], 1)
            self.assertTrue(len(audit["warnings"]) >= 3)

    def test_adapter_validate_and_command_contract(self):
        adapter = get_adapter("anima", "fizgig")
        self.assertEqual(adapter.engine_id, "fizgig")
        self.assertEqual(adapter.model_family, "anima")

        # FP8 必须被硬性拒绝
        _, err_fp8 = validate_engine_params(
            {"precision": "fp8", "algo": "lora", "rank": 16, "lr": "1e-4"},
            model_family="anima",
            engine_id="fizgig",
        )
        self.assertIsNotNone(err_fp8)
        self.assertIn("FP8", err_fp8)

        # 不支持的算法也必须被拒绝
        _, err_algo = validate_engine_params(
            {"precision": "bf16", "algo": "oft", "rank": 16, "lr": "1e-4"},
            model_family="anima",
            engine_id="fizgig",
        )
        self.assertIsNotNone(err_algo)

        # 从 Kohaku 切入的参数能自动清洗
        cleaned, err_ok = validate_engine_params(
            {
                "lora_name": "anima_girl",
                "data_dir": "C:/ds",
                "output_dir": "C:/out",
                "trigger_word": "tw_girl",
                "precision": "bf16",
                "algo": "lokr",
                "lokr_factor": "16",
                "rank": "24",
                "alpha": "24",
                "lr": "8e-5",
                "epochs": "14",
                "repeats": "2",
                "save_every": "3",
                "optimizer": "adamw8bit_kernel",
                "ema": "power",
                "compile_mode": "block",
                "active_gpus": 2,
                "transformer_path": "C:/m/anima.safetensors",
                "text_encoder_path": "C:/m/qwen3_06b.safetensors",
                "vae_path": "C:/m/qwen_vae.safetensors",
                "speed_lora_path": "C:/m/turbo.safetensors",
                "copy_to_comfy_loras": True,
                "comfy_models_dir": "C:/ComfyUI/models",
            },
            model_family="anima",
            engine_id="fizgig",
        )
        self.assertIsNone(err_ok)
        self.assertEqual(cleaned["optimizer"], "adamw8bit")
        self.assertEqual(cleaned["ema"], "0.98")
        self.assertEqual(cleaned["compile_mode"], "on")

        cmd = build_engine_train_command(
            cleaned,
            "fresh",
            subsets_manifest_path=Path("C:/tmp/subsets.json"),
            train_python=sys.executable,
            gpu_device="0,1",
            model_family="anima",
            engine_id="fizgig",
        )
        joined = " ".join(cmd)
        for token in (
            "train_fizgig_local.py",
            "--family anima",
            "--transformer_path C:/m/anima.safetensors",
            "--text_encoder_path C:/m/qwen3_06b.safetensors",
            "--vae_path C:/m/qwen_vae.safetensors",
            "--speed_lora_path C:/m/turbo.safetensors",
            "--algo lokr",
            "--lokr_factor 16",
            "--optimizer adamw8bit",
            "--ema 0.98",
            "--active_gpus 2",
            "--gpu_device 0,1",
            "--copy_to_comfy_loras",
            "--subsets_manifest",
        ):
            self.assertIn(token, joined)

        parsed = adapter.parse_log_line("epoch 3/12  avr_loss=0.1452  step=180  1.25s/step  lr=1.000e-04")
        self.assertIsNotNone(parsed)
        self.assertEqual(parsed["epoch"], 3)
        self.assertEqual(parsed["step"], 180)
        self.assertAlmostEqual(parsed["loss"], 0.1452)
        self.assertAlmostEqual(parsed["lr"], 1e-4)

    def test_step_log_bridge_pause_bridge_and_share_coordinator(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fiz_out = root / "output"
            fiz_out.mkdir(parents=True, exist_ok=True)
            step_log = fiz_out / ".fizgig_loss_demo.jsonl"
            metrics_path = root / "metrics.jsonl"

            step_log.write_text(
                json.dumps({"s": 1, "e": 1, "l": 0.4321, "lr": 1e-4}) + "\n"
                + json.dumps({"s": 2, "e": 1, "l": 0.3911, "lr": 1e-4}) + "\n",
                encoding="utf-8",
            )
            bridge = train_fizgig_local.FizgigStepLogBridge(step_log, metrics_path)
            cnt = bridge.flush_once()
            self.assertEqual(cnt, 2)
            bridge.feed_stdout_line("epoch 2/10  avr_loss=0.2500  step=10  1.40s/step  lr=9.500e-05")
            rows = [json.loads(line) for line in metrics_path.read_text(encoding="utf-8").splitlines() if line.strip()]
            self.assertEqual(len(rows), 3)
            self.assertEqual(rows[0]["step"], 1)
            self.assertAlmostEqual(rows[2]["loss"], 0.25)
            self.assertAlmostEqual(rows[2]["step_time"], 1.40)

            gui_pause = root / ".pause_request"
            fiz_pause = fiz_out / ".pause_requested"
            p_bridge = train_fizgig_local.PauseFlagBridge(gui_pause, fiz_pause)
            self.assertFalse(p_bridge.poll_once())
            gui_pause.write_text("pause", encoding="utf-8")
            self.assertTrue(p_bridge.poll_once())
            self.assertTrue(fiz_pause.is_file())

            worker_dir = root / "share_worker"
            coord = train_fizgig_local.LocalTrainingShareCoordinator(fiz_out, worker_dir, "demo", helper_name="GPU 1")
            coord.step_once()
            self.assertTrue((fiz_out / ".helper_share.json").is_file())
            ep_dir = fiz_out / ".helper_share" / "000001"
            ep_dir.mkdir(parents=True, exist_ok=True)
            (ep_dir / "start.safetensors").write_bytes(b"SF")
            (ep_dir / "job.json").write_text(json.dumps({"epoch": 1, "frac": 0.5}), encoding="utf-8")
            self.assertEqual(coord.step_once(), 1)
            dispatched = json.loads((worker_dir / "000001.job.json").read_text(encoding="utf-8"))
            self.assertEqual(dispatched["epoch"], 1)
            self.assertTrue(dispatched["start"].endswith("start.safetensors"))
            self.assertTrue(dispatched["out"].endswith("theirs.safetensors"))
            coord.stop()
            self.assertFalse((fiz_out / ".helper_share.json").exists())
            self.assertTrue((worker_dir / "stop").is_file())

    def test_archive_outputs_and_comfy_sync(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fiz_out = root / "fiz_out"
            run_dir = root / "run_dir"
            dest_dir = root / "final_out" / "my_anima"
            comfy_models = root / "ComfyUI" / "models"
            fiz_out.mkdir(parents=True, exist_ok=True)
            run_dir.mkdir(parents=True, exist_ok=True)
            comfy_models.mkdir(parents=True, exist_ok=True)

            (fiz_out / "my_anima-000002.safetensors").write_bytes(b"EP2")
            (fiz_out / "my_anima.safetensors").write_bytes(b"FINAL")
            (run_dir / "metrics.jsonl").write_text('{"step": 1, "loss": 0.2}\n', encoding="utf-8")
            (run_dir / "dataset.toml").write_text("[general]\n", encoding="utf-8")

            copied, latest_ep = train_fizgig_local.archive_fizgig_outputs(
                fiz_out,
                run_dir,
                dest_dir,
                "my_anima",
                comfy_models_dir=str(comfy_models),
                copy_to_comfy=True,
                quiet=True,
            )
            self.assertEqual(latest_ep, 2)
            self.assertTrue((dest_dir / "my_anima.safetensors").is_file())
            self.assertTrue((dest_dir / "metrics.jsonl").is_file())
            self.assertTrue((dest_dir / "dataset.toml").is_file())
            self.assertEqual((comfy_models / "loras" / "my_anima.safetensors").read_bytes(), b"FINAL")
            self.assertGreaterEqual(len(copied), 5)

    def test_cli_version_and_dry_config_check_single_and_dual_gpu(self):
        res_ver = subprocess.run(
            [sys.executable, str(PROJECT_ROOT / "train_fizgig_local.py"), "--version"],
            cwd=str(PROJECT_ROOT),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=15,
        )
        self.assertEqual(res_ver.returncode, 0, res_ver.stderr)
        self.assertIn("train_fizgig_local.py", res_ver.stdout)

        slug = "m2_unittest_smoke_anima"
        run_cleanup = PROJECT_ROOT / "workspace" / "fizgig_runs" / slug
        try:
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                ds = root / "ds"
                out = root / "out"
                _write_dummy_image(ds / "sample.png", b"FAKEIMG")
                (ds / "sample.txt").write_text("1girl, red scarf", encoding="utf-8")

                # 1) 单卡模式 dry-check
                res_single = subprocess.run(
                    [
                        sys.executable,
                        str(PROJECT_ROOT / "train_fizgig_local.py"),
                        "--dry_config_check",
                        "--family",
                        "anima",
                        "--data_dir",
                        str(ds),
                        "--output_dir",
                        str(out),
                        "--lora_name",
                        slug,
                        "--gpu_device",
                        "0",
                        "--active_gpus",
                        "1",
                    ],
                    cwd=str(PROJECT_ROOT),
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=20,
                )
                self.assertEqual(res_single.returncode, 0, res_single.stdout + "\n" + res_single.stderr)
                self.assertIn("模式: 单卡", res_single.stdout)

                # 2) 双卡 Training Share 模式 dry-check
                res_dry = subprocess.run(
                    [
                        sys.executable,
                        str(PROJECT_ROOT / "train_fizgig_local.py"),
                        "--dry_config_check",
                        "--family",
                        "anima",
                        "--data_dir",
                        str(ds),
                        "--output_dir",
                        str(out),
                        "--lora_name",
                        slug,
                        "--gpu_device",
                        "0,1",
                        "--active_gpus",
                        "2",
                        "--save_every",
                        "100",
                        "--epochs",
                        "8",
                        "--optimizer",
                        "adamw8bit_kernel",
                        "--ema",
                        "power",
                    ],
                    cwd=str(PROJECT_ROOT),
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=20,
                )
                self.assertEqual(res_dry.returncode, 0, res_dry.stdout + "\n" + res_dry.stderr)
                self.assertIn("双卡 Training Share", res_dry.stdout)
                self.assertIn("Train Worker", res_dry.stdout)
                self.assertIn("--gradient_checkpointing on", res_dry.stdout)
                self.assertTrue((run_cleanup / "dataset.toml").is_file())
        finally:
            if run_cleanup.exists():
                shutil.rmtree(run_cleanup, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
