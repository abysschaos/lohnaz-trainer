"""PEP 503 / PyPI metadata resolver and HTTP Range resumable wheel prefetcher."""

from concurrent.futures import ThreadPoolExecutor
from html.parser import HTMLParser
import hashlib
import json
import os
from pathlib import Path
import re
import time
from typing import Optional
import urllib.error
import urllib.parse
import urllib.request

_DEFAULT_UA = "Lohnaz-Trainer/2.0"


def format_bytes_human(num_bytes: int) -> str:
    """将字节数格式化为人类可读单位（B / KB / MB / GB）。"""
    val = float(max(0, int(num_bytes or 0)))
    units = ("B", "KB", "MB", "GB", "TB")
    idx = 0
    while val >= 1024.0 and idx < len(units) - 1:
        val /= 1024.0
        idx += 1
    if idx == 0:
        return f"{int(val)} B"
    if idx == 1:
        return f"{val:.1f} KB"
    return f"{val:.2f} GB" if units[idx] == "GB" else f"{val:.2f} {units[idx]}"


def _normalize_pkg_name(name: str) -> str:
    return re.sub(r"[-_.]+", "-", str(name or "").strip()).lower()


def _parse_version_tuple(ver_str: str) -> tuple:
    """提取版本号数字主段（忽略 +cu128 等本地标识）。"""
    core = str(ver_str or "").strip().split("+", 1)[0]
    m = re.match(r"^v?(\d+(?:\.\d+)*)", core, re.IGNORECASE)
    if not m:
        return (0,)
    return tuple(int(x) for x in m.group(1).split("."))


def _is_prerelease(ver_str: str) -> bool:
    core = str(ver_str or "").strip().split("+", 1)[0].lower()
    return bool(re.search(r"(?:a\d+|b\d+|rc\d+|\.dev\d+|dev\d+)", core))


def _pad_ver(a: tuple, b: tuple) -> tuple:
    n = max(len(a), len(b))
    return a + (0,) * (n - len(a)), b + (0,) * (n - len(b))


def _version_matches_spec(ver_str: str, spec_str: str) -> bool:
    """校验版本字符串是否满足 PEP 440 版本条件列表（支持 ==, >=, <=, >, <, !=, ~=）。"""
    spec = str(spec_str or "").strip()
    if not spec:
        return True
    v_raw = str(ver_str or "").strip()
    if _is_prerelease(v_raw) and not any(tok in spec.lower() for tok in ("a", "b", "rc", "dev")):
        return False
    v_tup = _parse_version_tuple(v_raw)

    for clause in spec.split(","):
        clause = clause.strip()
        if not clause:
            continue
        m = re.match(r"^(==|!=|>=|<=|~=|===|>|<)\s*(.+)$", clause)
        if not m:
            continue
        op, target = m.group(1), m.group(2).strip()
        t_tup = _parse_version_tuple(target)
        va, vb = _pad_ver(v_tup, t_tup)
        if op in ("==", "==="):
            if va != vb:
                return False
        elif op == "!=":
            if va == vb:
                return False
        elif op == ">=":
            if va < vb:
                return False
        elif op == "<=":
            if va > vb:
                return False
        elif op == ">":
            if va <= vb:
                return False
        elif op == "<":
            if va >= vb:
                return False
        elif op == "~=":
            prefix = t_tup[:-1] if len(t_tup) > 1 else t_tup
            if va < vb or v_tup[: len(prefix)] != prefix:
                return False
    return True


def parse_requirement_spec(req_str: str) -> tuple:
    """拆分 requirement 字符串（剔除环境标记 ; ...），返回 (pkg_name, version_spec)。"""
    raw = str(req_str or "").strip()
    if ";" in raw:
        raw, _marker = raw.split(";", 1)
    raw = raw.strip()
    # 移除 extras，如 pkg[cuda]>=1.0 -> pkg>=1.0
    m = re.match(r"^([A-Za-z0-9_.\-]+)(?:\[[^\]]*\])?\s*(.*)$", raw)
    if not m:
        return "", ""
    return m.group(1).strip(), m.group(2).strip()


def _wheel_compat_rank(filename: str, py_tag: str = "cp312", plat_tag: str = "win_amd64") -> int:
    """为 wheel 文件名评估兼容性得分；不兼容返回 -1。"""
    fn = urllib.parse.unquote(str(filename or "").strip())
    if not fn.lower().endswith(".whl"):
        return -1
    stem = fn[:-4]
    parts = stem.split("-")
    if len(parts) < 5:
        return -1
    py_seg, abi_seg, plat_seg = parts[-3], parts[-2], parts[-1]
    py_tokens = {p.lower() for p in py_seg.split(".")}
    plat_tokens = {p.lower() for p in plat_seg.split(".")}
    abi_l = abi_seg.lower()
    py_l = py_tag.lower()
    plat_l = plat_tag.lower()

    if plat_l not in plat_tokens and "any" not in plat_tokens:
        return -1

    score = 0
    if py_l in py_tokens and abi_l == py_l:
        score += 400
    elif py_l in py_tokens:
        score += 300
    elif abi_l == "abi3" and (py_l in py_tokens or any(t.startswith("cp3") and int(t[3:] or 0) <= int(py_l[3:] or 12) for t in py_tokens if t[3:].isdigit())):
        score += 200
    elif "py3" in py_tokens or "py2.py3" in py_tokens:
        score += 100
    else:
        return -1

    if plat_l in plat_tokens:
        score += 50
    elif "any" in plat_tokens:
        score += 10
    return score


def _extract_wheel_version(filename: str, pkg_norm: str) -> str:
    fn = urllib.parse.unquote(str(filename or "").strip())
    if not fn.lower().endswith(".whl"):
        return ""
    parts = fn[:-4].split("-")
    if len(parts) < 5:
        return ""
    if _normalize_pkg_name(parts[0]) != pkg_norm:
        return ""
    return parts[1]


def _build_opener(proxy_url: str = ""):
    if str(proxy_url or "").strip():
        return urllib.request.build_opener(urllib.request.ProxyHandler({"http": proxy_url, "https": proxy_url}))
    return urllib.request.build_opener()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            buf = f.read(1024 * 1024)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest().lower()


def _is_cached_file_valid(dest: Path, expected_size: int = 0, expected_sha256: str = "") -> bool:
    if not dest.is_file():
        return False
    size = dest.stat().st_size
    if size <= 0:
        return False
    if expected_size > 0 and size != expected_size:
        return False
    if expected_sha256:
        try:
            if _sha256_file(dest) != expected_sha256.strip().lower():
                return False
        except OSError:
            return False
    return True


def _parse_content_range_total(header_val: str) -> int:
    m = re.match(r"bytes\s+\d+-\d+/(\d+)", str(header_val or "").strip(), re.IGNORECASE)
    return int(m.group(1)) if m else 0


def _is_cancelled(cancel_event=None) -> bool:
    return cancel_event is not None and cancel_event.is_set()


def _sleep_cancellable(seconds: float, cancel_event=None) -> bool:
    deadline = time.monotonic() + max(0.0, float(seconds or 0.0))
    while time.monotonic() < deadline:
        if _is_cancelled(cancel_event):
            return True
        time.sleep(min(0.1, max(0.0, deadline - time.monotonic())))
    return _is_cancelled(cancel_event)


def _merge_extra_headers(headers: dict, extra_headers: dict = None) -> dict:
    if isinstance(extra_headers, dict):
        for k, v in extra_headers.items():
            ks = str(k or "").strip()
            if ks and v is not None:
                headers[ks] = str(v)
    return headers


def download_file_resumable(
    urls,
    dest_path: Path,
    *,
    expected_size: int = 0,
    expected_sha256: str = "",
    proxy_url: str = "",
    extra_headers: dict = None,
    on_progress=None,
    on_log=None,
    cancel_event=None,
    chunk_size: int = 512 * 1024,
    max_retries: int = 3,
    timeout: int = 30,
) -> dict:
    """
    通用 HTTP Range (.part) 真断点续传下载器（含精确大小/SHA256 校验，取消时严格保留 .part）。
    """
    dest = Path(dest_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    url_list = [urls] if isinstance(urls, str) else [str(u).strip() for u in (urls or ()) if str(u).strip()]
    exp_size = max(0, int(expected_size or 0))
    exp_sha = str(expected_sha256 or "").strip().lower()

    if _is_cached_file_valid(dest, exp_size, exp_sha):
        sz = dest.stat().st_size
        if on_progress:
            on_progress(sz, sz, dest.name)
        return {"ok": True, "skipped": True, "path": str(dest), "bytes": sz, "url": url_list[0] if url_list else ""}

    part_path = dest.with_name(dest.name + ".part")
    opener = _build_opener(proxy_url)
    last_err = "无可用下载链接"

    for url in url_list:
        for attempt in range(max(1, int(max_retries or 1))):
            if _is_cancelled(cancel_event):
                got_now = part_path.stat().st_size if part_path.is_file() else 0
                return {
                    "ok": False,
                    "cancelled": True,
                    "bytes": got_now,
                    "error": "用户已取消下载（已保留 .part 断点，下次安装将自动续传）",
                }

            existing_bytes = part_path.stat().st_size if part_path.is_file() else 0
            if exp_size > 0 and existing_bytes > exp_size:
                part_path.unlink(missing_ok=True)
                existing_bytes = 0

            if exp_size > 0 and existing_bytes == exp_size:
                if not exp_sha or _sha256_file(part_path) == exp_sha:
                    os.replace(str(part_path), str(dest))
                    if on_progress:
                        on_progress(exp_size, exp_size, dest.name)
                    return {"ok": True, "skipped": False, "path": str(dest), "bytes": exp_size, "url": url}
                part_path.unlink(missing_ok=True)
                existing_bytes = 0

            headers = _merge_extra_headers({"User-Agent": _DEFAULT_UA, "Accept-Encoding": "identity"}, extra_headers)
            if existing_bytes > 0:
                headers["Range"] = f"bytes={existing_bytes}-"
                if on_log and attempt == 0:
                    on_log(f"[断点续传] {dest.name} 从 {format_bytes_human(existing_bytes)} 处继续拉取...\n")

            try:
                req = urllib.request.Request(url, headers=headers)
                with opener.open(req, timeout=timeout) as resp:
                    status = getattr(resp, "status", 200)
                    is_partial = status == 206 and existing_bytes > 0
                    if not is_partial and existing_bytes > 0:
                        existing_bytes = 0

                    clen_raw = str(resp.headers.get("Content-Length") or "").strip()
                    clen = int(clen_raw) if clen_raw.isdigit() else 0
                    cr_total = _parse_content_range_total(resp.headers.get("Content-Range", ""))
                    if is_partial:
                        total_bytes = cr_total or (existing_bytes + clen if clen > 0 else exp_size)
                    else:
                        total_bytes = clen or exp_size

                    downloaded = existing_bytes
                    if on_progress:
                        on_progress(downloaded, total_bytes, dest.name)

                    last_emit = 0.0
                    file_mode = "ab" if is_partial else "wb"
                    with open(part_path, file_mode) as out_f:
                        while True:
                            if cancel_event is not None and cancel_event.is_set():
                                out_f.flush()
                                return {
                                    "ok": False,
                                    "cancelled": True,
                                    "bytes": downloaded,
                                    "error": "用户已取消下载（已保留 .part 断点，下次安装将自动续传）",
                                }
                            chunk = resp.read(chunk_size)
                            if not chunk:
                                break
                            out_f.write(chunk)
                            downloaded += len(chunk)
                            now = time.monotonic()
                            if on_progress and (now - last_emit >= 0.1 or (total_bytes > 0 and downloaded >= total_bytes)):
                                last_emit = now
                                on_progress(downloaded, total_bytes, dest.name)

                if not part_path.is_file() or part_path.stat().st_size == 0:
                    last_err = "下载结果为空文件"
                    continue

                actual_size = part_path.stat().st_size
                if exp_size > 0 and actual_size != exp_size:
                    last_err = f"体积校验不完整 ({actual_size}/{exp_size})"
                    if actual_size > exp_size:
                        part_path.unlink(missing_ok=True)
                    continue

                if exp_sha and _sha256_file(part_path) != exp_sha:
                    last_err = f"SHA256 校验失败: {dest.name}"
                    part_path.unlink(missing_ok=True)
                    continue

                os.replace(str(part_path), str(dest))
                if on_progress:
                    on_progress(actual_size, total_bytes or actual_size, dest.name)
                return {"ok": True, "skipped": False, "path": str(dest), "bytes": actual_size, "url": url}

            except urllib.error.HTTPError as http_err:
                if http_err.code == 416 and part_path.is_file() and part_path.stat().st_size > 0:
                    actual_size = part_path.stat().st_size
                    cr_hdr = str(http_err.headers.get("Content-Range", "") if http_err.headers else "")
                    m_tot = re.search(r"bytes\s+\*/(\d+)", cr_hdr, re.IGNORECASE)
                    remote_total = int(m_tot.group(1)) if m_tot else 0
                    size_ok = (remote_total == 0 or actual_size == remote_total) and (
                        exp_size == 0 or actual_size == exp_size
                    )
                    if size_ok and (not exp_sha or _sha256_file(part_path) == exp_sha):
                        os.replace(str(part_path), str(dest))
                        if on_progress:
                            on_progress(actual_size, actual_size, dest.name)
                        return {"ok": True, "skipped": False, "path": str(dest), "bytes": actual_size, "url": url}
                    part_path.unlink(missing_ok=True)
                last_err = f"HTTP {http_err.code}: {http_err.reason}"
            except Exception as err:
                last_err = str(err)

            if attempt + 1 < max(1, int(max_retries or 1)):
                if _sleep_cancellable(min(2.0, 0.5 * (attempt + 1)), cancel_event):
                    got_now = part_path.stat().st_size if part_path.is_file() else 0
                    return {
                        "ok": False,
                        "cancelled": True,
                        "bytes": got_now,
                        "error": "用户已取消下载（已保留 .part 断点，下次安装将自动续传）",
                    }

        if on_log:
            on_log(f"  ↳ 下载通道失败 ({dest.name}): {last_err}\n")

    return {"ok": False, "error": f"下载 {dest.name} 失败: {last_err}"}


class _Pep503LinkParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = []

    def handle_starttag(self, tag, attrs):
        if tag.lower() != "a":
            return
        for k, v in attrs:
            if k.lower() == "href" and v:
                self.links.append(v)


def _extract_headers_total_size(headers) -> int:
    if not headers:
        return 0
    for key in ("X-Linked-Size", "Content-Length"):
        val = str(headers.get(key) or "").strip()
        if val.isdigit() and int(val) > 0:
            return int(val)
    return 0


def _probe_head_size(url: str, opener, timeout: int = 15, extra_headers: dict = None) -> int:
    base_hdrs = _merge_extra_headers({"User-Agent": _DEFAULT_UA, "Accept-Encoding": "identity"}, extra_headers)
    try:
        req = urllib.request.Request(url, method="HEAD", headers=dict(base_hdrs))
        with opener.open(req, timeout=timeout) as resp:
            sz = _extract_headers_total_size(resp.headers)
            if sz > 0:
                return sz
    except Exception:
        pass

    try:
        rng_hdrs = dict(base_hdrs)
        rng_hdrs["Range"] = "bytes=0-0"
        req_get = urllib.request.Request(url, method="GET", headers=rng_hdrs)
        with opener.open(req_get, timeout=timeout) as resp:
            status = getattr(resp, "status", 200)
            if status == 206:
                cr_tot = _parse_content_range_total(resp.headers.get("Content-Range", ""))
                if cr_tot > 0:
                    return cr_tot
            else:
                sz = _extract_headers_total_size(resp.headers)
                if sz > 0:
                    return sz
    except Exception:
        pass
    return 0


def probe_url_size(
    urls,
    *,
    proxy_url: str = "",
    extra_headers: dict = None,
    timeout: int = 15,
) -> int:
    """探测单个或候选列表 URL 的精确字节大小（支持 HEAD + X-Linked-Size 与 Range bytes=0-0 回退）。"""
    url_list = [urls] if isinstance(urls, str) else [str(u).strip() for u in (urls or ()) if str(u).strip()]
    if not url_list:
        return 0
    opener = _build_opener(proxy_url)
    for url in url_list:
        sz = _probe_head_size(url, opener, timeout=timeout, extra_headers=extra_headers)
        if sz > 0:
            return sz
    return 0


def resolve_pep503_wheel(
    index_url: str,
    package: str,
    version_spec: str = "",
    *,
    py_tag: str = "cp312",
    plat_tag: str = "win_amd64",
    proxy_url: str = "",
    timeout: int = 20,
) -> Optional[dict]:
    """从 PEP 503 HTML 索引页（如 PyTorch cu128/cu130/xpu）解析最佳兼容 wheel、SHA256 与精确字节大小。"""
    pkg_norm = _normalize_pkg_name(package)
    base = str(index_url or "").strip().rstrip("/")
    if not base or not pkg_norm:
        return None
    page_url = f"{base}/{pkg_norm}/"
    opener = _build_opener(proxy_url)

    try:
        req = urllib.request.Request(page_url, headers={"User-Agent": _DEFAULT_UA})
        with opener.open(req, timeout=timeout) as resp:
            html_txt = resp.read().decode("utf-8", errors="ignore")
    except Exception:
        return None

    parser = _Pep503LinkParser()
    parser.feed(html_txt)

    best = None
    best_key = None
    for raw_href in parser.links:
        full_url = urllib.parse.urljoin(page_url, raw_href)
        clean_url, frag = urllib.parse.urldefrag(full_url)
        fn = urllib.parse.unquote(urllib.parse.urlparse(clean_url).path.rsplit("/", 1)[-1])
        compat = _wheel_compat_rank(fn, py_tag=py_tag, plat_tag=plat_tag)
        if compat < 0:
            continue
        ver = _extract_wheel_version(fn, pkg_norm)
        if not ver or not _version_matches_spec(ver, version_spec):
            continue
        sha256 = ""
        m_sha = re.search(r"sha256=([0-9a-fA-F]{64})", frag or "")
        if m_sha:
            sha256 = m_sha.group(1).lower()
        rank_key = (_parse_version_tuple(ver), compat, fn)
        if best_key is None or rank_key > best_key:
            best_key = rank_key
            best = {
                "package": pkg_norm,
                "version": ver,
                "filename": fn,
                "url": clean_url,
                "sha256": sha256,
            }

    if best is None:
        return None
    best["size"] = _probe_head_size(best["url"], opener, timeout=timeout)
    return best


def _pick_wheel_from_pypi_files(files: list, pkg_norm: str, py_tag: str, plat_tag: str) -> Optional[dict]:
    best = None
    best_rank = -1
    for item in files or []:
        if not isinstance(item, dict) or item.get("packagetype") != "bdist_wheel" or item.get("yanked"):
            continue
        fn = str(item.get("filename") or "").strip()
        compat = _wheel_compat_rank(fn, py_tag=py_tag, plat_tag=plat_tag)
        if compat < 0:
            continue
        if compat > best_rank:
            best_rank = compat
            best = {
                "package": pkg_norm,
                "filename": fn,
                "url": str(item.get("url") or "").strip(),
                "size": int(item.get("size") or 0),
                "sha256": str((item.get("digests") or {}).get("sha256") or "").lower(),
            }
    return best


def resolve_pypi_wheel(
    req_spec: str,
    *,
    py_tag: str = "cp312",
    plat_tag: str = "win_amd64",
    proxy_url: str = "",
    timeout: int = 15,
) -> Optional[dict]:
    """从官方 PyPI JSON API 解析最优兼容 wheel（含精确 size 与 sha256；纯源码 sdist 包返回 None）。"""
    pkg_name, ver_spec = parse_requirement_spec(req_spec)
    pkg_norm = _normalize_pkg_name(pkg_name)
    if not pkg_norm:
        return None
    opener = _build_opener(proxy_url)

    exact_match = re.match(r"^==\s*([A-Za-z0-9_.+]+)$", ver_spec)
    if exact_match:
        exact_ver = exact_match.group(1)
        api_url = f"https://pypi.org/pypi/{pkg_norm}/{exact_ver}/json"
        try:
            with opener.open(urllib.request.Request(api_url, headers={"User-Agent": _DEFAULT_UA}), timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8", errors="ignore"))
            picked = _pick_wheel_from_pypi_files(data.get("urls") or [], pkg_norm, py_tag, plat_tag)
            if picked:
                picked["version"] = exact_ver
            return picked
        except Exception:
            return None

    api_url = f"https://pypi.org/pypi/{pkg_norm}/json"
    try:
        with opener.open(urllib.request.Request(api_url, headers={"User-Agent": _DEFAULT_UA}), timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="ignore"))
    except Exception:
        return None

    releases = data.get("releases") or {}
    matching_vers = []
    for ver in releases.keys():
        if _version_matches_spec(ver, ver_spec):
            matching_vers.append(ver)
    matching_vers.sort(key=_parse_version_tuple, reverse=True)

    for ver in matching_vers:
        picked = _pick_wheel_from_pypi_files(releases.get(ver) or [], pkg_norm, py_tag, plat_tag)
        if picked:
            picked["version"] = ver
            return picked
    return None


def _resolve_single_spec(
    req_spec: str,
    *,
    index_url: str,
    py_tag: str,
    plat_tag: str,
    proxy_url: str,
) -> Optional[dict]:
    pkg_name, ver_spec = parse_requirement_spec(req_spec)
    if not pkg_name:
        return None
    if index_url:
        hit = resolve_pep503_wheel(
            index_url,
            pkg_name,
            ver_spec,
            py_tag=py_tag,
            plat_tag=plat_tag,
            proxy_url=proxy_url,
        )
        if hit and hit.get("url"):
            return hit
    return resolve_pypi_wheel(req_spec, py_tag=py_tag, plat_tag=plat_tag, proxy_url=proxy_url)


def prefetch_wheels_resumable(
    specs: list,
    *,
    cache_dir: Path,
    index_url: str = "",
    py_tag: str = "cp312",
    plat_tag: str = "win_amd64",
    proxy_url: str = "",
    stage_title: str = "正在断点下载运行依赖",
    on_log=None,
    on_progress=None,
    cancel_event=None,
) -> dict:
    """
    并发解析包大小与校验信息后，按总字节精确汇报进度并以 HTTP Range (.part) 断点下载至本地 wheel 缓存目录。
    """
    cdir = Path(cache_dir).resolve()
    cdir.mkdir(parents=True, exist_ok=True)
    clean_specs = [str(s).strip() for s in (specs or []) if str(s).strip()]

    # 检查环境标记（当前仅在 Windows 支持 ; sys_platform == 'win32' 等常用条件）
    filtered_specs = []
    for s in clean_specs:
        if ";" in s and "sys_platform" in s and "'win32'" in s and os.name != "nt":
            continue
        filtered_specs.append(s)

    resolved = []
    seen_files = set()
    with ThreadPoolExecutor(max_workers=min(6, max(1, len(filtered_specs)))) as pool:
        futs = [
            pool.submit(
                _resolve_single_spec,
                sp,
                index_url=index_url,
                py_tag=py_tag,
                plat_tag=plat_tag,
                proxy_url=proxy_url,
            )
            for sp in filtered_specs
        ]
        for fut in futs:
            if cancel_event is not None and cancel_event.is_set():
                raise RuntimeError("用户已取消环境配置操作。")
            try:
                meta = fut.result()
            except Exception:
                meta = None
            if meta and meta.get("filename") and meta["filename"] not in seen_files:
                seen_files.add(meta["filename"])
                resolved.append(meta)

    if not resolved:
        return {"wheels": [], "total_bytes": 0, "cache_dir": cdir, "resolved": [], "skipped_count": 0}

    total_bytes = sum(int(item.get("size") or 0) for item in resolved)
    initial_got = 0
    for item in resolved:
        dest = cdir / item["filename"]
        part = dest.with_name(dest.name + ".part")
        sz = int(item.get("size") or 0)
        if _is_cached_file_valid(dest, sz, item.get("sha256", "")):
            initial_got += dest.stat().st_size
        elif part.is_file():
            psz = part.stat().st_size
            initial_got += min(psz, sz) if sz > 0 else psz

    stage_hdr = (
        f"{stage_title}（共 {len(resolved)} 个包，总计 {format_bytes_human(total_bytes)}）"
        if total_bytes > 0
        else f"{stage_title}（共 {len(resolved)} 个包）"
    )
    if on_progress:
        on_progress({
            "stage": stage_hdr,
            "detail": f"缓存目录: {cdir.name} | 已有断点/完成: {format_bytes_human(initial_got)}",
            "downloaded": initial_got,
            "total": total_bytes,
            "byte_label": "已下载",
        })

    wheels = []
    skipped_count = 0
    completed_bytes = 0
    n_tot = len(resolved)

    for idx, item in enumerate(resolved, start=1):
        if cancel_event is not None and cancel_event.is_set():
            raise RuntimeError("用户已取消下载（已保留 .part 断点，下次安装将自动续传）。")

        fn = item["filename"]
        dest = cdir / fn
        exp_sz = int(item.get("size") or 0)
        exp_sha = str(item.get("sha256") or "")

        # 计算后续已完成或有断点的剩余基线之外的当前累积进度
        pending_base = 0
        for later in resolved[idx:]:
            ldest = cdir / later["filename"]
            lpart = ldest.with_name(ldest.name + ".part")
            lsz = int(later.get("size") or 0)
            if _is_cached_file_valid(ldest, lsz, later.get("sha256", "")):
                pending_base += ldest.stat().st_size
            elif lpart.is_file():
                pending_base += min(lpart.stat().st_size, lsz) if lsz > 0 else lpart.stat().st_size

        def _file_prog(got_file: int, tot_file: int, fname: str):
            if on_progress is None:
                return
            tot_show = max(total_bytes, completed_bytes + got_file + pending_base)
            got_show = min(tot_show, completed_bytes + got_file + pending_base) if tot_show > 0 else (completed_bytes + got_file)
            f_tot_txt = format_bytes_human(tot_file) if tot_file > 0 else "未知"
            on_progress({
                "stage": stage_hdr,
                "detail": f"[{idx}/{n_tot}] {fname} ({format_bytes_human(got_file)} / {f_tot_txt})",
                "downloaded": got_show,
                "total": tot_show,
                "byte_label": "已下载",
            })

        res = download_file_resumable(
            [item["url"]],
            dest,
            expected_size=exp_sz,
            expected_sha256=exp_sha,
            proxy_url=proxy_url,
            on_progress=_file_prog,
            on_log=on_log,
            cancel_event=cancel_event,
        )
        if res.get("cancelled"):
            raise RuntimeError(res.get("error") or "用户已取消下载（已保留 .part 断点，下次安装将自动续传）。")
        if res.get("ok"):
            wheels.append(Path(res["path"]))
            completed_bytes += int(res.get("bytes") or exp_sz or 0)
            if res.get("skipped"):
                skipped_count += 1
        elif on_log:
            on_log(f"  ↳ 预缓存跳过 {fn} ({res.get('error')})，交由 uv 回退安装。\n")

    return {
        "wheels": wheels,
        "total_bytes": total_bytes,
        "cache_dir": cdir,
        "resolved": resolved,
        "skipped_count": skipped_count,
    }
