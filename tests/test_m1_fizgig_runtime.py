#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
M1 里程碑专项测试：
- FizgigAnimaAdapter / FizgigKrea2Adapter 契约、模型槽位、共享 VAE 与参数互斥校验
- install_fizgig_from_local_copy 本地干净无损拷贝与版本提取（不污染源目录、保留 user_data）
- probe_python_runtime 按引擎硬校验（拦截 Kohaku TF>=5 / Torch>=2.13 混入 Fizgig，警告 triton>=3.7）
- bootstrap_local_runtime(engine_id="fizgig") 禁用 overlay 叠包保护
- probe_models_for_family 跨家族共享 qwen_image_vae 与跳过 Krea2 int8_convrot TE
- run_fizgig_doctor / run_engine_doctor 结构化输出
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core import (
    ENGINE_RUNTIME_SPECS,
    FizgigAnimaAdapter,
    FizgigKrea2Adapter,
    bootstrap_local_runtime,
    build_config_from_preset,
    discover_python_candidates,
    get_adapter,
    get_local_fizgig_version,
    get_model_catalog_for_family,
    install_fizgig_from_local_copy,
    is_fizgig_ready,
    probe_models_for_family,
    probe_python_runtime,
    resolve_compatible_target,
    run_engine_doctor,
    run_fizgig_doctor,
    validate_profile_engine_binding,
)


def _create_fake_fizgig_tree(root: Path, version: str = "8.9.6") -> Path:
    fam_dir = root / "src" / "fizgig" / "families"
    fam_dir.mkdir(parents=True, exist_ok=True)
    (root / "src" / "fizgig" / "__init__.py").write_text('__version__ = "0.1.0"\n', encoding="utf-8")
    (fam_dir / "__init__.py").write_text("", encoding="utf-8")
    (fam_dir / "train.py").write_text("# train\n", encoding="utf-8")
    (fam_dir / "cache.py").write_text("# cache\n", encoding="utf-8")
    (root / "docs").mkdir(exist_ok=True)
    (root / "docs" / f"RELEASE_NOTES_v{version}.md").write_text("# notes\n", encoding="utf-8")
    return root


class M1FizgigRuntimeTests(unittest.TestCase):
    def test_anima_and_krea2_adapters_and_validation_guards(self):
        anima = get_adapter("anima", "fizgig")
        krea2 = get_adapter("krea2", "fizgig")
        self.assertIsInstance(anima, FizgigAnimaAdapter)
        self.assertIsInstance(krea2, FizgigKrea2Adapter)

        self.assertIn("qwen_image_vae", anima.get_model_catalog())
        self.assertIn("qwen_image_vae", krea2.get_model_catalog())
        self.assertEqual(anima.get_model_catalog()["anima_base_bf16"]["repo_id"], "circlestone-labs/Anima")
        self.assertEqual(krea2.get_model_catalog()["krea2_raw_bf16"]["repo_id"], "Comfy-Org/Krea-2")

        # Anima 严禁 fp8
        _, err_fp8 = anima.validate_params({"precision": "fp8"})
        self.assertIsNotNone(err_fp8)
        _, err_bf16 = anima.validate_params({"precision": "bf16", "algo": "lokr"})
        self.assertIsNone(err_bf16)

        # Krea 2 严禁 int8_convrot Qwen3-VL-4B 与 fp8
        _, err_conv = krea2.validate_params({"text_encoder_path": "D:/models/qwen3vl_4b_int8_convrot.safetensors", "precision": "int8"})
        self.assertIsNotNone(err_conv)
        _, err_k_ok = krea2.validate_params({"text_encoder_path": "D:/models/qwen3vl_4b_fp8_scaled.safetensors", "precision": "nf4"})
        self.assertIsNone(err_k_ok)

    def test_local_fizgig_copy_preserves_user_data_and_ignores_pycache(self):
        with tempfile.TemporaryDirectory() as tmp:
            troot = Path(tmp)
            src = _create_fake_fizgig_tree(troot / "source", "8.9.6")
            (src / "src" / "fizgig" / "__pycache__").mkdir(parents=True)
            (src / "src" / "fizgig" / "__pycache__" / "junk.pyc").write_bytes(b"123")
            (src / "venv").mkdir()
            (src / "venv" / "python.exe").write_bytes(b"exe")

            dst = troot / "proj" / "Fizgig"
            (dst / "user_data").mkdir(parents=True)
            (dst / "user_data" / "prefs.json").write_text('{"keep": true}', encoding="utf-8")

            res = install_fizgig_from_local_copy(src, dst, project_root=troot / "proj")
            self.assertTrue(res["ok"], res)
            self.assertEqual(res["version"], "8.9.6")
            self.assertTrue(is_fizgig_ready(dst))
            self.assertEqual(get_local_fizgig_version(dst), "8.9.6")
            self.assertFalse((dst / "venv").exists())
            self.assertFalse((dst / "src" / "fizgig" / "__pycache__").exists())
            self.assertTrue((dst / "user_data" / "prefs.json").is_file())
            self.assertTrue((src / "venv" / "python.exe").is_file())

    def test_probe_python_runtime_engine_isolation_guards(self):
        with tempfile.TemporaryDirectory() as tmp:
            fake_py = Path(tmp) / "python.exe"
            fake_py.write_bytes(b"py")

            kohaku_payload = {
                "version": "3.12.10",
                "version_tuple": [3, 12],
                "is_64bit": True,
                "has_tkinter": True,
                "has_torch": True,
                "torch_version": "2.13.0+cu128",
                "torch_cuda": "12.8",
                "transformers_version": "5.3.0",
                "triton_version": "3.8.0",
                "cuda_available": True,
                "gpu_arch": "sm89",
                "missing_deps": [],
            }
            with mock.patch(
                "core.env_manager.subprocess.run",
                return_value=SimpleNamespace(returncode=0, stdout=json.dumps(kohaku_payload)),
            ):
                bad_for_fiz = probe_python_runtime(str(fake_py), engine_id="fizgig")
            self.assertFalse(bad_for_fiz["engine_compat_ok"])
            self.assertFalse(bad_for_fiz["usable_for_train"])
            self.assertIn("不兼容", bad_for_fiz["label"])

            fizgig_triton_warn = {
                "version": "3.12.10",
                "version_tuple": [3, 12],
                "is_64bit": True,
                "has_tkinter": True,
                "has_torch": True,
                "torch_version": "2.10.0+cu128",
                "torch_cuda": "12.8",
                "transformers_version": "4.57.6",
                "triton_version": "3.8.0",
                "cuda_available": True,
                "gpu_arch": "sm89",
                "missing_deps": [],
            }
            with mock.patch(
                "core.env_manager.subprocess.run",
                return_value=SimpleNamespace(returncode=0, stdout=json.dumps(fizgig_triton_warn)),
            ):
                warn_res = probe_python_runtime(str(fake_py), engine_id="fizgig")
            self.assertTrue(warn_res["engine_compat_ok"])
            self.assertTrue(warn_res["usable_for_train"])
            self.assertTrue(any("triton>=3.7" in n for n in warn_res["engine_compat_notes"]))

    def test_all_engines_reject_reuse_overlay_and_skip_external_packs(self):
        self.assertFalse(ENGINE_RUNTIME_SPECS["kohaku"]["overlay_supported"])
        self.assertFalse(ENGINE_RUNTIME_SPECS["fizgig"]["overlay_supported"])
        with tempfile.TemporaryDirectory() as tmp:
            troot = Path(tmp)
            # 模拟外部 ComfyUI 整合包目录不应再被 discover_python_candidates 拉入
            comfy_py = troot / "ComfyUI_External" / "python" / "python.exe"
            comfy_py.parent.mkdir(parents=True)
            comfy_py.write_bytes(b"py")

            proj = troot / "proj"
            kohaku_venv_py = proj / "runtime" / "engines" / "kohaku" / "venv" / "Scripts" / "python.exe"
            kohaku_venv_py.parent.mkdir(parents=True)
            kohaku_venv_py.write_bytes(b"py")

            cands = discover_python_candidates(
                saved_train_py=str(comfy_py),
                saved_comfy_dir=str(troot / "ComfyUI_External"),
                include_drive_scan=True,
                engine_id="kohaku",
                project_root=proj,
            )
            paths = [c["path"] for c in cands]
            self.assertNotIn(str(comfy_py.resolve()), paths)
            self.assertIn(str(kohaku_venv_py.resolve()), paths)

            for eid in ("kohaku", "fizgig"):
                with self.assertRaises(RuntimeError):
                    bootstrap_local_runtime(
                        mode="reuse_overlay",
                        target_python="C:/Python312/python.exe",
                        project_root=proj,
                        engine_id=eid,
                    )

    def test_engine_controller_syncs_fizgig_directly_from_repo_without_local_prompt(self):
        from ui.controllers.engine_controller import EngineController

        ad = get_adapter("anima", "fizgig")
        fake_app = SimpleNamespace(
            active_adapter=ad,
            var_trainer_status=SimpleNamespace(set=lambda _v: None),
            monitor=SimpleNamespace(log=lambda _v: None),
            _enqueue_ui=lambda fn: fn(),
            check_trainer_status=lambda: None,
        )
        ctrl = EngineController(fake_app)

        class _ImmediateThread:
            def __init__(self, target=None, daemon=None):
                self._target = target

            def start(self):
                if self._target:
                    self._target()

        fake_ui_mod = SimpleNamespace(
            messagebox=SimpleNamespace(
                askyesnocancel=mock.Mock(side_effect=AssertionError("不应再弹窗询问本地拷贝")),
                askyesno=mock.Mock(return_value=True),
                showinfo=mock.Mock(),
                showerror=mock.Mock(),
            )
        )
        with (
            mock.patch.object(ad, "is_installed", return_value=False),
            mock.patch.dict(sys.modules, {"ui.app": fake_ui_mod}),
            mock.patch("ui.controllers.engine_controller.threading.Thread", _ImmediateThread),
            mock.patch("ui.controllers.engine_controller.update_fizgig_engine_clean", return_value={"ok": True, "version": "8.9.6"}) as m_pull,
        ):
            ctrl.download_or_clone_trainer()
        self.assertEqual(m_pull.call_count, 1)
        self.assertEqual(fake_ui_mod.messagebox.askyesnocancel.call_count, 0)

    def test_probe_models_for_family_shared_vae_and_krea2_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            proj = Path(tmp)
            mroot = proj / "models"
            (mroot / "diffusion_models").mkdir(parents=True)
            (mroot / "text_encoders").mkdir(parents=True)
            (mroot / "vae").mkdir(parents=True)

            (mroot / "diffusion_models" / "anima-base-v1.0.safetensors").write_bytes(b"x" * 2048)
            (mroot / "text_encoders" / "qwen_3_06b_base.safetensors").write_bytes(b"x" * 2048)
            (mroot / "vae" / "qwen_image_vae.safetensors").write_bytes(b"x" * 2048)

            (mroot / "diffusion_models" / "krea2_raw_bf16.safetensors").write_bytes(b"x" * 2048)
            (mroot / "text_encoders" / "qwen3vl_4b_int8_convrot.safetensors").write_bytes(b"x" * 2048)

            res_anima = probe_models_for_family("anima", project_root=proj, include_drive_scan=False)
            self.assertTrue(res_anima["transformer"].endswith("anima-base-v1.0.safetensors"))
            self.assertTrue(res_anima["text_encoder"].endswith("qwen_3_06b_base.safetensors"))
            self.assertTrue(res_anima["vae"].endswith("qwen_image_vae.safetensors"))

            res_krea = probe_models_for_family("krea2", project_root=proj, include_drive_scan=False)
            self.assertTrue(res_krea["transformer"].endswith("krea2_raw_bf16.safetensors"))
            self.assertEqual(res_krea["text_encoder"], "")
            self.assertTrue(any("int8_convrot" in w for w in res_krea["warnings"]))
            self.assertEqual(res_krea["vae"], res_anima["vae"])

    def test_run_fizgig_doctor_routing(self):
        with tempfile.TemporaryDirectory() as tmp:
            troot = Path(tmp)
            tdir = _create_fake_fizgig_tree(troot / "Fizgig")
            fake_py = troot / "py.exe"
            fake_py.write_bytes(b"py")

            rep = {"engine": "fizgig", "os": "Windows", "python": "3.12.10", "missing": [], "warnings": []}
            with mock.patch(
                "core.env_manager.subprocess.run",
                return_value=SimpleNamespace(returncode=0, stdout=json.dumps(rep), stderr=""),
            ):
                out = run_engine_doctor("fizgig", str(fake_py), tdir)
            self.assertTrue(out["ok"])
            self.assertEqual(out["report"]["engine"], "fizgig")

            out_miss = run_fizgig_doctor(str(troot / "nonexistent.exe"), tdir)
            self.assertFalse(out_miss["ok"])

    def test_bidirectional_ecosystem_resolution_and_profile_binding_helpers(self):
        # 1. Anima 下切 Kohaku（仅 MOSS）-> 自动回 MOSS
        fam1, eng1, note1 = resolve_compatible_target("anima", "kohaku", changed_by="engine")
        self.assertEqual((fam1, eng1), ("moss", "kohaku"))
        self.assertIn("MOSS-Image", note1)

        # 2. MOSS 下切 Fizgig -> 自动切至当前就绪默认生态 Anima
        fam2, eng2, note2 = resolve_compatible_target("moss", "fizgig", changed_by="engine")
        self.assertEqual((fam2, eng2), ("anima", "fizgig"))
        self.assertIn("Anima", note2)

        # 3. Krea2 下切 Fizgig -> 保持 Krea2 无冗余提示
        fam3, eng3, note3 = resolve_compatible_target("krea2", "fizgig", changed_by="engine")
        self.assertEqual((fam3, eng3, note3), ("krea2", "fizgig", ""))

        # 4. build_config_from_preset 支持通过 Adapter 预设构建 Anima / Krea2 档案
        cfg_a = build_config_from_preset(
            "anima_style_lokr",
            "kaggle_t4x2",
            model_family="anima",
            engine="fizgig",
            lora_name="ani_lokr",
        )
        self.assertEqual(cfg_a["model_family"], "anima")
        self.assertEqual(cfg_a["engine"], "fizgig")
        self.assertEqual(cfg_a["algo"], "lokr")
        self.assertEqual(cfg_a["precision"], "bf16")

        # 5. validate_profile_engine_binding 精确校验跨引擎一致性
        rec = {"id": "p1", "name": "moss_job", "config": {"model_family": "moss", "engine": "kohaku"}}
        ok_same, msg_same = validate_profile_engine_binding(rec, "moss", "kohaku")
        self.assertTrue(ok_same)
        self.assertEqual(msg_same, "")
        ok_diff, msg_diff = validate_profile_engine_binding(rec, "anima", "fizgig")
        self.assertFalse(ok_diff)
        self.assertIn("moss / kohaku", msg_diff)
        self.assertIn("anima / fizgig", msg_diff)

    def test_updater_chunked_download_progress_and_cancel(self):
        import io
        import threading
        from core.updater import _download_file_chunked, update_fizgig_engine_clean

        payload = b"ABCD" * 30000  # 120 KB

        class _FakeResp(io.BytesIO):
            def __init__(self, data):
                super().__init__(data)
                self.headers = {"Content-Length": str(len(data))}

            def __enter__(self):
                return self

            def __exit__(self, *args):
                self.close()

        class _FakeOpener:
            def open(self, req, timeout=60):
                return _FakeResp(payload)

        with tempfile.TemporaryDirectory() as tmp:
            troot = Path(tmp)
            dst = troot / "archive.zip"
            events = []
            got = _download_file_chunked(
                _FakeOpener(),
                "https://example.com/archive.zip",
                dst,
                on_progress=lambda g, t, lbl: events.append((g, t, lbl)),
                label="archive.zip",
            )
            self.assertEqual(got, len(payload))
            self.assertEqual(dst.read_bytes(), payload)
            self.assertGreaterEqual(len(events), 2)
            self.assertEqual(events[-1], (len(payload), len(payload), "archive.zip"))

            # 测试取消中断分块下载与 clean cancel 返回值
            cancel_evt = threading.Event()
            cancel_evt.set()
            with self.assertRaises(RuntimeError):
                _download_file_chunked(
                    _FakeOpener(),
                    "https://example.com/archive.zip",
                    troot / "aborted.zip",
                    cancel_event=cancel_evt,
                )

            fiz_dir = troot / "Fizgig"
            fiz_dir.mkdir()
            res = update_fizgig_engine_clean(
                fiz_dir,
                troot,
                cancel_event=cancel_evt,
            )
            self.assertFalse(res.get("ok"))
            self.assertTrue(res.get("cancelled"))

    def test_kohakumoss_editable_metadata_auto_heals_before_doctor(self):
        from core.env_manager import ensure_kohakumoss_editable_metadata, run_kohakumoss_doctor

        with tempfile.TemporaryDirectory() as tmp:
            troot = Path(tmp)
            trainer_dir = troot / "KohakuMossTrainer"
            doc_py = trainer_dir / "src" / "kohakumoss" / "cli" / "doctor.py"
            doc_py.parent.mkdir(parents=True)
            doc_py.write_text("# stub", encoding="utf-8")
            (trainer_dir / "pyproject.toml").write_text("[project]\nname='kohakumoss'\n", encoding="utf-8")

            fake_py = troot / "python.exe"
            fake_py.write_bytes(b"py")

            calls = []

            def _fake_run(cmd, **kwargs):
                calls.append(list(cmd))
                if "-c" in cmd:
                    # 首次元数据探测失败，安装 --no-deps -e 后复检成功
                    has_installed = any("-e" in c for c in calls)
                    return SimpleNamespace(returncode=0 if has_installed else 1, stdout="", stderr="")
                if "-m" in cmd and "kohakumoss.cli.doctor" in cmd:
                    json_idx = cmd.index("--json") + 1
                    Path(cmd[json_idx]).write_text(
                        json.dumps({"os": "Windows", "python": "3.12.12", "devices": [], "missing": []}),
                        encoding="utf-8",
                    )
                    return SimpleNamespace(returncode=0, stdout="", stderr="")
                return SimpleNamespace(returncode=0, stdout="", stderr="")

            with mock.patch("core.env_manager.subprocess.run", side_effect=_fake_run):
                ok_meta = ensure_kohakumoss_editable_metadata(str(fake_py), trainer_dir, troot)
                self.assertTrue(ok_meta)
                self.assertTrue(any("--no-deps" in c and "-e" in c for c in calls))

                calls.clear()
                res_doc = run_kohakumoss_doctor(str(fake_py), trainer_dir)
                self.assertTrue(res_doc.get("ok"))
                self.assertEqual(res_doc["report"]["python"], "3.12.12")
                self.assertTrue(any("--no-deps" in c and "-e" in c for c in calls))

    def test_patch_kohakumoss_toolchain_encoding_fixes_gbk_subprocess(self):
        import train_local

        sample_tc = (
            "def _vswhere():\n"
            "    out = subprocess.run(\n"
            "        ['vswhere'],\n"
            "        capture_output=True,\n"
            "        text=True,\n"
            "        check=False,\n"
            "    ).stdout\n"
            "    return out\n\n"
            "def _run_vcvars(script):\n"
            "    out = subprocess.run(\n"
            "        f'cmd /d /s /c \"\"{script}\" >nul 2>&1 && set\"',\n"
            "        capture_output=True,\n"
            "        text=True,\n"
            "        check=False,\n"
            "    ).stdout\n"
            "    return out\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp) / "KohakuMossTrainer"
            tc = tdir / "src" / "kohakumoss_kernels" / "hardware" / "toolchain.py"
            tc.parent.mkdir(parents=True)
            tc.write_text(sample_tc, encoding="utf-8")

            self.assertTrue(train_local.patch_kohakumoss_toolchain_encoding(tdir))
            patched_txt = tc.read_text(encoding="utf-8")
            self.assertIn("chcp 65001 >nul", patched_txt)
            self.assertIn('errors="replace"', patched_txt)
            self.assertIn("MOSS_PIPELINE_PATCH_TOOLCHAIN_UTF8", patched_txt)
            compile(patched_txt, str(tc), "exec")
            # 幂等校验
            self.assertFalse(train_local.patch_kohakumoss_toolchain_encoding(tdir))


if __name__ == "__main__":
    unittest.main()
