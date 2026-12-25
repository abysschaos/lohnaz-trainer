"""Offline regression tests for PEP 503/PyPI resolution, HTTP Range .part resume, wheel cache prefetching, and progress dialog speed baselines."""

import hashlib
import gc
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
from pathlib import Path
import tempfile
import threading
import tkinter as tk
import unittest
from unittest import mock
import urllib.parse

import core.wheel_cache as wc
from ui.widgets import ExternalProgressDialog


class _MockRangePEP503Handler(BaseHTTPRequestHandler):
    """Serves PEP 503 HTML indexes, HEAD sizes, and HTTP 206 Range wheel downloads."""

    routes = {}  # path -> bytes
    html_pages = {}  # path -> html str
    range_requests = []  # recorded Range headers

    def log_message(self, format, *args):  # noqa: A002
        return

    def do_HEAD(self):  # noqa: N802
        path = urllib.parse.unquote(self.path.split("?", 1)[0])
        if path in self.routes:
            data = self.routes[path]
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Accept-Ranges", "bytes")
            self.end_headers()
            return
        if path in self.html_pages:
            raw = self.html_pages[path].encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            return
        self.send_response(404)
        self.end_headers()

    def do_GET(self):  # noqa: N802
        path = urllib.parse.unquote(self.path.split("?", 1)[0])
        if path in self.html_pages:
            raw = self.html_pages[path].encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
            return

        if path not in self.routes:
            self.send_response(404)
            self.end_headers()
            return

        data = self.routes[path]
        total = len(data)
        range_hdr = self.headers.get("Range")
        if range_hdr and range_hdr.startswith("bytes="):
            self.range_requests.append((path, range_hdr))
            spec = range_hdr[len("bytes=") :].split("-", 1)[0]
            start = int(spec) if spec else 0
            if start >= total:
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{total}")
                self.end_headers()
                return
            chunk = data[start:]
            self.send_response(206)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Range", f"bytes {start}-{total - 1}/{total}")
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


class TestWheelCacheResume(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.torch_old_whl = b"TORCH_210_OLD_" + b"A" * 4096
        cls.torch_new_whl = b"TORCH_214_NEW_" + b"B" * (1200 * 1024)
        cls.torch_linux_whl = b"LINUX_WHEEL"
        cls.extra_whl = b"EXTRA_DEP_WHEEL_" + b"C" * (64 * 1024)

        cls.torch_new_sha = hashlib.sha256(cls.torch_new_whl).hexdigest()
        cls.torch_old_sha = hashlib.sha256(cls.torch_old_whl).hexdigest()
        cls.extra_sha = hashlib.sha256(cls.extra_whl).hexdigest()

        html_torch = (
            "<html><body>"
            f'<a href="/files/torch-2.10.0%2Bcu128-cp312-cp312-win_amd64.whl#sha256={cls.torch_old_sha}">old</a>'
            f'<a href="/files/torch-2.14.1%2Bcu128-cp312-cp312-win_amd64.whl#sha256={cls.torch_new_sha}">new</a>'
            '<a href="/files/torch-2.14.1%2Bcu128-cp312-cp312-manylinux_2_28_x86_64.whl#sha256=deadbeef">linux</a>'
            '<a href="/files/torch-2.14.1%2Bcu128-cp311-cp311-win_amd64.whl#sha256=deadbeef">py311</a>'
            "</body></html>"
        )
        html_extra = (
            "<html><body>"
            f'<a href="/files/samplepkg-1.2.3-py3-none-any.whl#sha256={cls.extra_sha}">samplepkg</a>'
            "</body></html>"
        )
        _MockRangePEP503Handler.html_pages = {
            "/cu128/torch/": html_torch,
            "/cu128/samplepkg/": html_extra,
        }
        _MockRangePEP503Handler.routes = {
            "/files/torch-2.10.0+cu128-cp312-cp312-win_amd64.whl": cls.torch_old_whl,
            "/files/torch-2.14.1+cu128-cp312-cp312-win_amd64.whl": cls.torch_new_whl,
            "/files/samplepkg-1.2.3-py3-none-any.whl": cls.extra_whl,
        }
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), _MockRangePEP503Handler)
        cls.port = cls.server.server_port
        cls.base_url = f"http://127.0.0.1:{cls.port}"
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def setUp(self):
        _MockRangePEP503Handler.range_requests.clear()

    def test_resolve_pep503_wheel_filters_version_tags_and_heads_size(self):
        hit_exact = wc.resolve_pep503_wheel(f"{self.base_url}/cu128/", "torch", "==2.10.0")
        self.assertIsNotNone(hit_exact)
        self.assertEqual(hit_exact["filename"], "torch-2.10.0+cu128-cp312-cp312-win_amd64.whl")
        self.assertEqual(hit_exact["size"], len(self.torch_old_whl))
        self.assertEqual(hit_exact["sha256"], self.torch_old_sha)

        hit_range = wc.resolve_pep503_wheel(f"{self.base_url}/cu128/", "torch", ">=2.13,<2.15")
        self.assertIsNotNone(hit_range)
        self.assertEqual(hit_range["filename"], "torch-2.14.1+cu128-cp312-cp312-win_amd64.whl")
        self.assertEqual(hit_range["size"], len(self.torch_new_whl))
        self.assertEqual(hit_range["sha256"], self.torch_new_sha)

    def test_resolve_pypi_wheel_prefers_compatible_wheel_and_skips_sdist_only(self):
        fake_exact_payload = {
            "info": {"version": "2.4.0"},
            "urls": [
                {
                    "packagetype": "sdist",
                    "filename": "demopkg-2.4.0.tar.gz",
                    "url": "https://files.example/demopkg-2.4.0.tar.gz",
                    "size": 999,
                    "digests": {"sha256": "111"},
                },
                {
                    "packagetype": "bdist_wheel",
                    "filename": "demopkg-2.4.0-py3-none-any.whl",
                    "url": "https://files.example/demopkg-2.4.0-py3-none-any.whl",
                    "size": 12000,
                    "digests": {"sha256": "aaa"},
                },
                {
                    "packagetype": "bdist_wheel",
                    "filename": "demopkg-2.4.0-cp312-cp312-win_amd64.whl",
                    "url": "https://files.example/demopkg-2.4.0-cp312-cp312-win_amd64.whl",
                    "size": 45000,
                    "digests": {"sha256": "bbb"},
                },
            ],
        }
        fake_range_payload = {
            "info": {"version": "1.9.0"},
            "releases": {
                "1.5.0": [
                    {
                        "packagetype": "bdist_wheel",
                        "filename": "rangepkg-1.5.0-cp312-abi3-win_amd64.whl",
                        "url": "https://files.example/rangepkg-1.5.0-cp312-abi3-win_amd64.whl",
                        "size": 30000,
                        "digests": {"sha256": "ccc"},
                    }
                ],
                "1.9.0": [
                    {
                        "packagetype": "bdist_wheel",
                        "filename": "rangepkg-1.9.0-cp312-abi3-win_amd64.whl",
                        "url": "https://files.example/rangepkg-1.9.0-cp312-abi3-win_amd64.whl",
                        "size": 31000,
                        "digests": {"sha256": "ddd"},
                    }
                ],
            },
        }
        fake_sdist_only = {
            "info": {"version": "0.2.8.post1"},
            "urls": [
                {
                    "packagetype": "sdist",
                    "filename": "hqq-0.2.8.post1.tar.gz",
                    "url": "https://files.example/hqq-0.2.8.post1.tar.gz",
                    "size": 55000,
                    "digests": {"sha256": "eee"},
                }
            ],
        }

        class _FakeResp(io.BytesIO):
            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                self.close()

        class _FakeOpener:
            def open(self, req, timeout=15):
                url = getattr(req, "full_url", str(req))
                if "/demopkg/2.4.0/json" in url:
                    return _FakeResp(json.dumps(fake_exact_payload).encode("utf-8"))
                if "/rangepkg/json" in url:
                    return _FakeResp(json.dumps(fake_range_payload).encode("utf-8"))
                if "/hqq/0.2.8.post1/json" in url:
                    return _FakeResp(json.dumps(fake_sdist_only).encode("utf-8"))
                raise AssertionError(f"Unexpected PyPI URL: {url}")

        with mock.patch.object(wc, "_build_opener", return_value=_FakeOpener()):
            exact = wc.resolve_pypi_wheel("demopkg==2.4.0")
            self.assertEqual(exact["filename"], "demopkg-2.4.0-cp312-cp312-win_amd64.whl")
            self.assertEqual(exact["size"], 45000)

            ranged = wc.resolve_pypi_wheel("rangepkg>=1.4,<1.8")
            self.assertEqual(ranged["filename"], "rangepkg-1.5.0-cp312-abi3-win_amd64.whl")
            self.assertEqual(ranged["size"], 30000)

            sdist = wc.resolve_pypi_wheel("hqq==0.2.8.post1")
            self.assertIsNone(sdist)

    def test_download_cancel_preserves_part_resumes_range_and_skips_completed(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "torch-2.14.1+cu128-cp312-cp312-win_amd64.whl"
            url = f"{self.base_url}/files/torch-2.14.1+cu128-cp312-cp312-win_amd64.whl"
            cancel = threading.Event()
            seen_progress = []

            def on_prog(got, tot, name):
                seen_progress.append((got, tot, name))
                if got >= 16384:
                    cancel.set()

            res1 = wc.download_file_resumable(
                [url],
                dest,
                expected_size=len(self.torch_new_whl),
                expected_sha256=self.torch_new_sha,
                on_progress=on_prog,
                cancel_event=cancel,
                chunk_size=16384,
            )
            self.assertFalse(res1["ok"])
            self.assertTrue(res1.get("cancelled"))
            part_file = dest.with_name(dest.name + ".part")
            self.assertTrue(part_file.is_file())
            part_size = part_file.stat().st_size
            self.assertGreaterEqual(part_size, 16384)
            self.assertLess(part_size, len(self.torch_new_whl))
            self.assertFalse(dest.exists())

            # Resume without cancellation -> must send Range header and complete cleanly
            res2 = wc.download_file_resumable(
                [url],
                dest,
                expected_size=len(self.torch_new_whl),
                expected_sha256=self.torch_new_sha,
                chunk_size=16384,
            )
            self.assertTrue(res2["ok"])
            self.assertFalse(res2["skipped"])
            self.assertTrue(dest.is_file())
            self.assertFalse(part_file.exists())
            self.assertEqual(dest.read_bytes(), self.torch_new_whl)
            self.assertTrue(
                any(req[1] == f"bytes={part_size}-" for req in _MockRangePEP503Handler.range_requests)
            )

            # Third call with valid file -> skipped=True with zero network requests
            range_count_before = len(_MockRangePEP503Handler.range_requests)
            res3 = wc.download_file_resumable(
                ["http://127.0.0.1:9/unreachable.whl"],
                dest,
                expected_size=len(self.torch_new_whl),
                expected_sha256=self.torch_new_sha,
            )
            self.assertTrue(res3["ok"])
            self.assertTrue(res3["skipped"])
            self.assertEqual(len(_MockRangePEP503Handler.range_requests), range_count_before)

    def test_prefetch_wheels_resumable_tracks_total_bytes_and_preserves_partial_on_cancel(self):
        with tempfile.TemporaryDirectory() as tmp:
            cdir = Path(tmp) / "wheel_cache"
            cdir.mkdir()
            # Pre-seed samplepkg.part at 50% size so initial_got reflects partial progress immediately
            partial_bytes = self.extra_whl[: len(self.extra_whl) // 2]
            part_path = cdir / "samplepkg-1.2.3-py3-none-any.whl.part"
            part_path.write_bytes(partial_bytes)

            events = []
            cancel = threading.Event()

            def _on_prog(ev):
                events.append(ev)
                if "torch-2.14.1" in ev.get("detail", ""):
                    cancel.set()

            with self.assertRaises(RuntimeError):
                wc.prefetch_wheels_resumable(
                    ["torch>=2.13,<2.15", "samplepkg"],
                    cache_dir=cdir,
                    index_url=f"{self.base_url}/cu128/",
                    on_progress=_on_prog,
                    cancel_event=cancel,
                )

            self.assertTrue(events)
            expected_total = len(self.torch_new_whl) + len(self.extra_whl)
            self.assertEqual(events[0]["total"], expected_total)
            self.assertEqual(events[0]["downloaded"], len(partial_bytes))
            self.assertTrue(part_path.is_file())

            # Re-run cleanly -> finishes both wheels using existing .part offsets
            events2 = []
            res = wc.prefetch_wheels_resumable(
                ["torch>=2.13,<2.15", "samplepkg"],
                cache_dir=cdir,
                index_url=f"{self.base_url}/cu128/",
                on_progress=events2.append,
            )
            self.assertEqual(res["total_bytes"], expected_total)
            self.assertEqual(len(res["wheels"]), 2)
            self.assertEqual((cdir / "samplepkg-1.2.3-py3-none-any.whl").read_bytes(), self.extra_whl)
            self.assertEqual((cdir / "torch-2.14.1+cu128-cp312-cp312-win_amd64.whl").read_bytes(), self.torch_new_whl)

    def test_external_progress_dialog_resume_offset_avoids_fake_speed_spike(self):
        root = tk.Tk()
        root.withdraw()
        dlg = None
        try:
            dlg = ExternalProgressDialog(root, "断点下载测试", stage="准备中...")
            # Simulating resuming Stage 3 from an existing 1.5 GB .part out of 2.7 GB total
            dlg.set_progress(
                1_500_000_000,
                2_700_000_000,
                stage="阶段 3/4 · 正在断点下载 PyTorch",
                detail="已从断点恢复",
                byte_label="已下载",
            )
            root.update_idletasks()
            self.assertTrue(dlg._is_determinate)
            self.assertEqual(dlg._speed_bps, 0.0)
            self.assertNotIn("GB/s", dlg.var_metrics.get())
            self.assertIn("55.6%", dlg.var_metrics.get())
            self.assertIn("已下载", dlg.var_metrics.get())
        finally:
            if dlg is not None:
                dlg.close()
                dlg = None
            root.destroy()
            gc.collect()

    def test_cleanup_runtime_install_caches_reclaims_wheels_and_preserves_uv_archive(self):
        from core.env_manager import cleanup_runtime_install_caches

        with tempfile.TemporaryDirectory() as tmp:
            proj = Path(tmp)
            wdir = proj / "runtime" / "wheel_cache"
            uv_tmp = proj / "runtime" / "uv_cache" / ".tmpABC123"
            uv_arch = proj / "runtime" / "uv_cache" / "archive-v0"
            wdir.mkdir(parents=True)
            uv_tmp.mkdir(parents=True)
            uv_arch.mkdir(parents=True)
            (wdir / "torch-2.10.0.whl").write_bytes(b"W" * 4096)
            (uv_tmp / "partial.bin").write_bytes(b"T" * 1024)
            keep_dll = uv_arch / "c10.dll"
            keep_dll.write_bytes(b"HARDLINKED")

            logs = []
            freed = cleanup_runtime_install_caches(proj, on_log=logs.append)
            self.assertEqual(freed, 5120)
            self.assertFalse(wdir.exists())
            self.assertFalse(uv_tmp.exists())
            self.assertTrue(keep_dll.is_file())
            self.assertTrue(any("空间回收" in line for line in logs))


if __name__ == "__main__":
    unittest.main()
