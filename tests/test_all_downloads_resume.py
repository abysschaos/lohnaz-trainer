"""Offline regression suite covering ALL non-venv download paths:
1. core.wheel_cache.probe_url_size (HEAD Content-Length, X-Linked-Size, Range 0-0 fallback) & download_file_resumable (extra_headers, 416 bogus oversized .part cleanup)
2. core.updater.download_and_verify_release_zip (cancel preserves .part -> Range 206 resume -> SHA256 verify -> unpack)
3. core.updater.update_fizgig_engine_clean & update_trainer_engine_clean (ZIP cache .part preserve on cancel -> Range 206 resume -> exact progress -> post-extract cleanup)
4. core.model_downloader.download_missing_models (concurrent batch size probe, pre-seeded .part initial offset, batch progress, cancel preserve & resume)
5. core.kaggle_bridge.install_kaggle_cli (wheel prefetch + cancel semantics) & pull_and_extract_kaggle_outputs (direct manifest Range 206 resume + archive to output)
"""

import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import sys
import tempfile
import threading
import unittest
from unittest import mock
import urllib.parse
import zipfile

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import core.kaggle_bridge as kb
import core.model_downloader as md
import core.updater as upd
import core.wheel_cache as wc


class _ResumableAllPathsHTTPHandler(BaseHTTPRequestHandler):
    """Serves HEAD/Range/GET routes with X-Linked-Size, 405 HEAD fallback, and recorded Authorization/Range headers."""

    routes = {}  # path -> {"data": bytes, "head_405": bool, "x_linked": bool}
    range_requests = []
    auth_headers = []

    def log_message(self, format, *args):  # noqa: A002
        return

    def do_HEAD(self):  # noqa: N802
        path = urllib.parse.unquote(self.path.split("?", 1)[0])
        auth = self.headers.get("Authorization")
        if auth:
            self.auth_headers.append(auth)
        entry = self.routes.get(path)
        if not entry:
            self.send_response(404)
            self.end_headers()
            return
        if entry.get("head_405"):
            self.send_response(405)
            self.end_headers()
            return
        data = entry["data"]
        self.send_response(200)
        self.send_header("Content-Type", "application/octet-stream")
        if entry.get("x_linked"):
            self.send_header("X-Linked-Size", str(len(data)))
            self.send_header("Content-Length", "0")
        else:
            self.send_header("Content-Length", str(len(data)))
        self.send_header("Accept-Ranges", "bytes")
        self.end_headers()

    def do_GET(self):  # noqa: N802
        path = urllib.parse.unquote(self.path.split("?", 1)[0])
        auth = self.headers.get("Authorization")
        if auth:
            self.auth_headers.append(auth)
        entry = self.routes.get(path)
        if not entry:
            self.send_response(404)
            self.end_headers()
            return
        data = entry["data"]
        total = len(data)
        rng = self.headers.get("Range")
        if rng and rng.startswith("bytes="):
            self.range_requests.append((path, rng))
            bounds = rng[len("bytes=") :].split("-", 1)
            start = int(bounds[0]) if bounds[0].isdigit() else 0
            if start >= total:
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{total}")
                self.end_headers()
                return
            if len(bounds) > 1 and bounds[1].isdigit():
                end = min(total - 1, int(bounds[1]))
            else:
                end = total - 1
            chunk = data[start : end + 1]
            self.send_response(206)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Range", f"bytes {start}-{end}/{total}")
            self.send_header("Content-Length", str(len(chunk)))
            self.end_headers()
            self.wfile.write(chunk)
            return

        self.send_response(200)
        self.send_header("Content-Type", "application/octet-stream")
        self.send_header("Content-Length", str(total))
        self.send_header("Accept-Ranges", "bytes")
        self.end_headers()
        self.wfile.write(data)


def _build_zip_bytes(file_map: dict, prefix: str = "") -> bytes:
    with tempfile.TemporaryDirectory() as td:
        zp = Path(td) / "arch.zip"
        with zipfile.ZipFile(zp, "w", compression=zipfile.ZIP_STORED) as zf:
            for rel, content in file_map.items():
                arc = f"{prefix}/{rel}".lstrip("/") if prefix else rel
                zf.writestr(arc, content)
        return zp.read_bytes()


class TestAllDownloadsResume(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # 1) Release ZIP payload (> 600 KB so multi-chunk cancel works)
        cls.release_zip_bytes = _build_zip_bytes(
            {
                "VERSION": "9.9.9\n",
                "gui_local.py": "# rel gui\n",
                "train_local.py": "# rel train\n",
                "big_blob.bin": b"R" * (600 * 1024),
            },
            prefix="Lohnaz_Trainer_v9.9.9",
        )
        cls.release_sha = hashlib.sha256(cls.release_zip_bytes).hexdigest()

        # 2) Fizgig source ZIP payload (> 600 KB)
        cls.fizgig_zip_bytes = _build_zip_bytes(
            {
                "src/fizgig/__init__.py": '__version__ = "8.9.7"\n',
                "src/fizgig/families/__init__.py": "",
                "src/fizgig/families/train.py": "# train\n",
                "src/fizgig/families/cache.py": "# cache\n",
                "docs/RELEASE_NOTES_v8.9.7.md": "# notes\n",
                "assets_blob.bin": b"F" * (600 * 1024),
            },
            prefix="Fizgig-8.9.7",
        )

        # 3) Kohaku source ZIP payload (> 600 KB)
        cls.kohaku_zip_bytes = _build_zip_bytes(
            {
                "pyproject.toml": '[project]\nname = "kohakumoss"\n',
                "src/kohakumoss/__init__.py": "__version__ = '0.2'\n",
                "src/kohakumoss/cli/train.py": "# train\n",
                "assets_blob.bin": b"K" * (600 * 1024),
            },
            prefix="KohakuMossTrainer-main",
        )

        # 4) Base model files (m1 > 1.2 MB for multi-chunk cancel, m2 = 64 KB)
        cls.model_dit_bytes = b"DIT_HEADER_" + (b"D" * (1200 * 1024))
        cls.model_vae_bytes = b"VAE_HEADER_" + (b"V" * (64 * 1024))

        # 5) Kaggle cloud output weights (> 1.1 MB for multi-chunk cancel)
        cls.kaggle_out_bytes = b"KAGGLE_SAFETENSORS_" + (b"S" * (1150 * 1024))

        _ResumableAllPathsHTTPHandler.routes = {
            "/probe/head.bin": {"data": b"HEAD_" + b"X" * 1000},
            "/probe/xlinked.bin": {"data": b"XLNK_" + b"Y" * 2048, "x_linked": True},
            "/probe/range405.bin": {"data": b"R405_" + b"Z" * 4096, "head_405": True},
            "/rel/Lohnaz_v9.9.9.zip": {"data": cls.release_zip_bytes},
            "/engine/fizgig.zip": {"data": cls.fizgig_zip_bytes},
            "/engine/kohaku.zip": {"data": cls.kohaku_zip_bytes},
            "/models/dit.safetensors": {"data": cls.model_dit_bytes, "x_linked": True},
            "/models/vae.safetensors": {"data": cls.model_vae_bytes, "head_405": True},
            "/kaggle_out/my_lora-comfy.safetensors": {"data": cls.kaggle_out_bytes},
        }
        cls.srv = ThreadingHTTPServer(("127.0.0.1", 0), _ResumableAllPathsHTTPHandler)
        cls.base_url = f"http://127.0.0.1:{cls.srv.server_port}"
        cls.thread = threading.Thread(target=cls.srv.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()
        cls.srv.server_close()

    def setUp(self):
        _ResumableAllPathsHTTPHandler.range_requests.clear()
        _ResumableAllPathsHTTPHandler.auth_headers.clear()

    def test_probe_url_size_xlinked_head405_extra_headers_and_416_oversized_part(self):
        self.assertEqual(wc.probe_url_size(f"{self.base_url}/probe/head.bin"), 1005)
        self.assertEqual(
            wc.probe_url_size(
                f"{self.base_url}/probe/xlinked.bin",
                extra_headers={"Authorization": "Bearer secret_probe"},
            ),
            2053,
        )
        self.assertIn("Bearer secret_probe", _ResumableAllPathsHTTPHandler.auth_headers)
        self.assertEqual(wc.probe_url_size(f"{self.base_url}/probe/range405.bin"), 4101)

        with tempfile.TemporaryDirectory() as tmp:
            dst = Path(tmp) / "oversized.bin"
            part = dst.with_name(dst.name + ".part")
            # Simulate corrupted oversized .part (>= remote total -> server returns HTTP 416)
            part.write_bytes(b"BAD" * 3000)
            res = wc.download_file_resumable(
                [f"{self.base_url}/probe/head.bin"],
                dst,
                extra_headers={"Authorization": "Bearer dl_tok"},
                max_retries=2,
            )
            self.assertTrue(res["ok"], res)
            self.assertEqual(dst.read_bytes(), b"HEAD_" + b"X" * 1000)
            self.assertFalse(part.exists())
            self.assertIn("Bearer dl_tok", _ResumableAllPathsHTTPHandler.auth_headers)

    def test_release_zip_cancel_preserves_part_resumes_and_verifies_sha(self):
        with tempfile.TemporaryDirectory() as tmp:
            stage = Path(tmp) / "_update_stage"
            cancel = threading.Event()
            seen = []

            def _on_prog(got, tot, fn):
                seen.append((got, tot, fn))
                if got > 0 and got < len(self.release_zip_bytes):
                    cancel.set()

            sums_txt = f"{self.release_sha}  Lohnaz_v9.9.9.zip\n"
            upd_info = {
                "tag": "v9.9.9",
                "zip_name": "Lohnaz_v9.9.9.zip",
                "zip_size": 0,
                "zip_url": f"{self.base_url}/rel/Lohnaz_v9.9.9.zip",
                "checksum_url": f"{self.base_url}/rel/SHA256SUMS.txt",
            }
            with mock.patch("core.updater._http_get_text", return_value=sums_txt):
                with self.assertRaises(RuntimeError):
                    upd.download_and_verify_release_zip(upd_info, stage, on_progress=_on_prog, cancel_event=cancel)

            part = stage / "Lohnaz_v9.9.9.zip.part"
            self.assertTrue(part.is_file())
            part_sz = part.stat().st_size
            self.assertGreater(part_sz, 0)
            self.assertLess(part_sz, len(self.release_zip_bytes))
            self.assertTrue(any(tot == len(self.release_zip_bytes) for _, tot, _ in seen))

            # Resume second pass without cancel -> must preserve & use Range, then verify & unpack
            resumed_events = []
            with mock.patch("core.updater._http_get_text", return_value=sums_txt):
                unpacked = upd.download_and_verify_release_zip(
                    upd_info,
                    stage,
                    on_progress=lambda g, t, f: resumed_events.append((g, t, f)),
                )
            self.assertEqual((unpacked / "VERSION").read_text(encoding="utf-8").strip(), "9.9.9")
            self.assertFalse(part.exists())
            self.assertTrue(
                any(p == "/rel/Lohnaz_v9.9.9.zip" and r == f"bytes={part_sz}-" for p, r in _ResumableAllPathsHTTPHandler.range_requests)
            )
            self.assertEqual(resumed_events[-1][:2], (len(self.release_zip_bytes), len(self.release_zip_bytes)))

    def test_fizgig_and_kohaku_engine_zip_cancel_preserves_cache_and_resumes(self):
        with tempfile.TemporaryDirectory() as tmp:
            proj = Path(tmp) / "proj"
            fiz_dir = proj / "Fizgig"
            kohaku_dir = proj / "KohakuMossTrainer"

            # --- Fizgig ---
            cancel_f = threading.Event()
            fiz_events = []

            def _fiz_prog(g, t, lbl):
                fiz_events.append((g, t, lbl))
                if g > 0 and g < len(self.fizgig_zip_bytes):
                    cancel_f.set()

            orig_dl = wc.download_file_resumable

            def _local_fiz_dl(urls, dest_path, **kw):
                return orig_dl([f"{self.base_url}/engine/fizgig.zip"], dest_path, **kw)

            with (
                mock.patch("core.updater.shutil.which", return_value=None),
                mock.patch("core.updater.probe_url_size", return_value=len(self.fizgig_zip_bytes)),
                mock.patch("core.updater.download_file_resumable", side_effect=_local_fiz_dl),
            ):
                res_cancel = upd.update_fizgig_engine_clean(
                    fiz_dir, proj, ref="v8.9.7", on_progress=_fiz_prog, cancel_event=cancel_f
                )
            self.assertFalse(res_cancel["ok"])
            self.assertTrue(res_cancel.get("cancelled"))
            fiz_part = proj / "workspace" / "_engine_cache" / "Fizgig-v8.9.7.zip.part"
            self.assertTrue(fiz_part.is_file())
            fiz_part_sz = fiz_part.stat().st_size

            with (
                mock.patch("core.updater.shutil.which", return_value=None),
                mock.patch("core.updater.probe_url_size", return_value=len(self.fizgig_zip_bytes)),
                mock.patch("core.updater.download_file_resumable", side_effect=_local_fiz_dl),
            ):
                res_ok = upd.update_fizgig_engine_clean(fiz_dir, proj, ref="v8.9.7")
            self.assertTrue(res_ok["ok"], res_ok)
            self.assertEqual(res_ok["version"], "8.9.7")
            self.assertFalse(fiz_part.exists())
            self.assertFalse((proj / "workspace" / "_engine_cache" / "Fizgig-v8.9.7.zip").exists())
            self.assertTrue(
                any(p == "/engine/fizgig.zip" and r == f"bytes={fiz_part_sz}-" for p, r in _ResumableAllPathsHTTPHandler.range_requests)
            )

            # --- Kohaku ---
            def _local_koh_dl(urls, dest_path, **kw):
                return orig_dl([f"{self.base_url}/engine/kohaku.zip"], dest_path, **kw)

            cancel_k = threading.Event()
            with (
                mock.patch("core.updater.shutil.which", return_value=None),
                mock.patch("core.updater.probe_url_size", return_value=len(self.kohaku_zip_bytes)),
                mock.patch("core.updater.download_file_resumable", side_effect=_local_koh_dl),
            ):
                res_k_cancel = upd.update_trainer_engine_clean(
                    kohaku_dir,
                    proj,
                    on_progress=lambda g, t, l: cancel_k.set() if 0 < g < len(self.kohaku_zip_bytes) else None,
                    cancel_event=cancel_k,
                )
            self.assertFalse(res_k_cancel["ok"])
            self.assertTrue(res_k_cancel.get("cancelled"))
            koh_part = proj / "workspace" / "_engine_cache" / "KohakuMossTrainer-main.zip.part"
            self.assertTrue(koh_part.is_file())
            koh_part_sz = koh_part.stat().st_size

            fake_tl = mock.MagicMock()
            with (
                mock.patch("core.updater.shutil.which", return_value=None),
                mock.patch("core.updater.probe_url_size", return_value=len(self.kohaku_zip_bytes)),
                mock.patch("core.updater.download_file_resumable", side_effect=_local_koh_dl),
                mock.patch("core.updater.check_trainer_update", return_value={}),
                mock.patch.dict(sys.modules, {"train_local": fake_tl}),
            ):
                res_k_ok = upd.update_trainer_engine_clean(kohaku_dir, proj)
            self.assertTrue(res_k_ok["ok"], res_k_ok)
            self.assertEqual(res_k_ok["mode"], "zip")
            self.assertFalse(koh_part.exists())
            self.assertTrue(
                any(p == "/engine/kohaku.zip" and r == f"bytes={koh_part_sz}-" for p, r in _ResumableAllPathsHTTPHandler.range_requests)
            )

    def test_download_missing_models_probes_batch_totals_preserves_part_and_resumes(self):
        fake_catalog = {
            "fake_dit": {
                "category": "diffusion_models",
                "repo_id": "Org/Model",
                "remote_path": "dit.safetensors",
                "filename": "dit.safetensors",
                "size_hint": "~1.2 MB",
            },
            "fake_vae": {
                "category": "vae",
                "repo_id": "Org/Model",
                "remote_path": "vae.safetensors",
                "filename": "vae.safetensors",
                "size_hint": "~64 KB",
            },
        }

        def _fake_urls(repo_id, remote_path, mirror_mode="auto", proxy_url=""):
            if "dit" in remote_path:
                return [f"{self.base_url}/models/dit.safetensors"]
            return [f"{self.base_url}/models/vae.safetensors"]

        with tempfile.TemporaryDirectory() as tmp:
            mroot = Path(tmp) / "models"
            # Pre-seed vae .part at 32 KB -> should contribute to initial_got immediately
            vae_part = mroot / "vae" / "vae.safetensors.part"
            vae_part.parent.mkdir(parents=True, exist_ok=True)
            pre_vae = self.model_vae_bytes[:32768]
            vae_part.write_bytes(pre_vae)

            rst = md.get_model_resume_status(fake_catalog["fake_vae"], mroot)
            self.assertEqual(rst["part_bytes"], 32768)

            cancel = threading.Event()
            batch_evs = []

            def _on_batch(ev):
                batch_evs.append(ev)
                if ev.get("downloaded", 0) > 32768 and "dit.safetensors" in ev.get("detail", ""):
                    cancel.set()

            with (
                mock.patch.dict(md.MODEL_CATALOG, fake_catalog, clear=True),
                mock.patch("core.model_downloader.build_hf_download_urls", side_effect=_fake_urls),
            ):
                res1 = md.download_missing_models(
                    ["fake_dit", "fake_vae"],
                    target_root=mroot,
                    on_batch_progress=_on_batch,
                    cancel_event=cancel,
                )

            self.assertFalse(res1["ok"])
            self.assertTrue(res1.get("cancelled"))
            exp_total = len(self.model_dit_bytes) + len(self.model_vae_bytes)
            self.assertEqual(batch_evs[0]["total"], exp_total)
            self.assertEqual(batch_evs[0]["downloaded"], 32768)
            dit_part = mroot / "diffusion_models" / "dit.safetensors.part"
            self.assertTrue(dit_part.is_file())
            dit_part_sz = dit_part.stat().st_size
            self.assertGreater(dit_part_sz, 0)

            # Resume cleanly without cancellation
            batch_evs2 = []
            with (
                mock.patch.dict(md.MODEL_CATALOG, fake_catalog, clear=True),
                mock.patch("core.model_downloader.build_hf_download_urls", side_effect=_fake_urls),
            ):
                res2 = md.download_missing_models(
                    ["fake_dit", "fake_vae"],
                    target_root=mroot,
                    on_batch_progress=batch_evs2.append,
                )

            self.assertTrue(res2["ok"], res2)
            self.assertEqual((mroot / "diffusion_models" / "dit.safetensors").read_bytes(), self.model_dit_bytes)
            self.assertEqual((mroot / "vae" / "vae.safetensors").read_bytes(), self.model_vae_bytes)
            self.assertEqual(batch_evs2[-1]["downloaded"], exp_total)
            self.assertTrue(
                any(p == "/models/dit.safetensors" and r == f"bytes={dit_part_sz}-" for p, r in _ResumableAllPathsHTTPHandler.range_requests)
            )
            self.assertTrue(
                any(p == "/models/vae.safetensors" and r == "bytes=32768-" for p, r in _ResumableAllPathsHTTPHandler.range_requests)
            )

    def test_install_kaggle_cli_prefetch_cancel_and_pull_manifest_resumable(self):
        cancel = threading.Event()
        cancel.set()
        with mock.patch("core.kaggle_bridge._stream_subprocess") as m_sub:
            ok, msg = kb.install_kaggle_cli(cancel_event=cancel)
        self.assertFalse(ok)
        self.assertIn("取消", msg)
        m_sub.assert_not_called()

        with tempfile.TemporaryDirectory() as tmp:
            proj = Path(tmp) / "proj"
            out_dir = proj / "output"
            fake_cli = {"found": True, "cmd": ["kaggle"], "exe_path": "kaggle", "version": "2.2.5", "source": "test"}
            manifest = [
                {
                    "file_name": "output/my_lora/my_lora-comfy.safetensors",
                    "url": f"{self.base_url}/kaggle_out/my_lora-comfy.safetensors",
                    "size": len(self.kaggle_out_bytes),
                }
            ]

            cancel_p = threading.Event()
            prog_evs = []

            def _on_pull_prog(ev):
                prog_evs.append(ev)
                if ev.get("downloaded", 0) > 0 and "my_lora-comfy.safetensors" in ev.get("detail", ""):
                    cancel_p.set()

            with (
                mock.patch("core.kaggle_bridge.PROJECT_ROOT", proj),
                mock.patch("core.kaggle_bridge._probe_kaggle_output_manifest", return_value=manifest),
                mock.patch("core.kaggle_bridge.detect_system_proxy_url", return_value=""),
            ):
                res_p1 = kb.pull_and_extract_kaggle_outputs(
                    "user/kernel",
                    "my_lora",
                    str(out_dir),
                    cli_info=fake_cli,
                    on_progress=_on_pull_prog,
                    cancel_event=cancel_p,
                )

            self.assertFalse(res_p1["ok"])
            self.assertTrue(res_p1.get("cancelled"))
            self.assertTrue(res_p1.get("resumable"))
            self.assertEqual(prog_evs[0]["total"], len(self.kaggle_out_bytes))
            part = proj / "workspace" / "kaggle_outputs" / "my_lora" / "output" / "my_lora" / "my_lora-comfy.safetensors.part"
            self.assertTrue(part.is_file())
            part_sz = part.stat().st_size
            self.assertGreater(part_sz, 0)

            # Resume without cancel -> completes via Range and archives into output/my_lora/
            prog_evs2 = []
            with (
                mock.patch("core.kaggle_bridge.PROJECT_ROOT", proj),
                mock.patch("core.kaggle_bridge._probe_kaggle_output_manifest", return_value=manifest),
                mock.patch("core.kaggle_bridge.detect_system_proxy_url", return_value=""),
            ):
                res_p2 = kb.pull_and_extract_kaggle_outputs(
                    "user/kernel",
                    "my_lora",
                    str(out_dir),
                    cli_info=fake_cli,
                    on_progress=prog_evs2.append,
                )

            self.assertTrue(res_p2["ok"], res_p2)
            self.assertEqual((out_dir / "my_lora" / "my_lora-comfy.safetensors").read_bytes(), self.kaggle_out_bytes)
            self.assertFalse(part.exists())
            self.assertTrue(
                any(
                    p == "/kaggle_out/my_lora-comfy.safetensors" and r == f"bytes={part_sz}-"
                    for p, r in _ResumableAllPathsHTTPHandler.range_requests
                )
            )


if __name__ == "__main__":
    unittest.main()
