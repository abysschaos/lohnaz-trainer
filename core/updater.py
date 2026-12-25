"""One-click GUI update checker, verified release downloader, atomic updater with rollback, and clean trainer sync."""

import hashlib
import json
import os
import re
import shutil
import subprocess
import threading
import time
import urllib.request
import zipfile
from pathlib import Path

from .config_store import APP_EXE_NAME, LEGACY_APP_EXE_NAME, PROJECT_ROOT, is_trainer_ready
from .trainer_runner import NO_WINDOW, force_kill_process_tree
from .wheel_cache import download_file_resumable, format_bytes_human, probe_url_size

APP_LEGACY_REPO = "abysschaos/kaggle-moss-lora-pipeline"
APP_TARGET_REPO = "abysschaos/lohnaz-trainer"
APP_REPO = APP_TARGET_REPO
TRAINER_REPO = "KohakuBlueleaf/KohakuMossTrainer"
FIZGIG_REPO = "shootthesound/Fizgig"
FIZGIG_DEFAULT_REF = "v8.9.6"
ENGINE_REPOS = {
    "kohaku": "KohakuBlueleaf/KohakuMossTrainer",
    "fizgig": FIZGIG_REPO,
}

# 热更新时严格保留不动的用户资产/运行环境白名单
PROTECTED_USER_PATHS = frozenset({
    "local_config.json",
    "task_profiles",
    "models",
    "dataset",
    "output",
    "workspace",
    "logs",
    "venv",
    ".venv",
    "runtime",
    "KohakuMossTrainer",
    "Fizgig",
    ".git",
    ".kaggle",
    "kaggle.json",
    "r2_credentials.json",
})


def parse_semver(ver_str: str) -> tuple:
    """将 v1.10.0 / 1.9.1 解析为可比大小的 (major, minor, patch) 整数三元组。"""
    clean = str(ver_str or "").strip().lstrip("vV")
    m = re.match(r"^(\d+)(?:\.(\d+))?(?:\.(\d+))?", clean)
    if not m:
        return (0, 0, 0)
    return (int(m.group(1)), int(m.group(2) or 0), int(m.group(3) or 0))


def is_newer_version(remote_ver: str, local_ver: str) -> bool:
    return parse_semver(remote_ver) > parse_semver(local_ver)


def _detect_proxy_url(proxy_url: str = "") -> str:
    if str(proxy_url or "").strip():
        return str(proxy_url).strip()
    try:
        from .kaggle_bridge import detect_system_proxy_url

        return detect_system_proxy_url()
    except Exception:
        return ""


def _http_get_text(url: str, *, proxy_url: str = "", timeout: int = 12) -> str:
    proxy = _detect_proxy_url(proxy_url)
    opener = (
        urllib.request.build_opener(urllib.request.ProxyHandler({"http": proxy, "https": proxy}))
        if proxy
        else urllib.request.build_opener()
    )
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "Lohnaz-Trainer-Updater/2.0",
            "Accept": "application/vnd.github+json",
        },
    )
    with opener.open(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8", errors="replace")


def check_app_update(current_version: str, *, proxy_url: str = "") -> dict:
    """
    检查 GitHub Releases 最新版本（优先新仓库 APP_REPO，自动兼容回退旧仓库 APP_LEGACY_REPO；
    API 限流/超时时自动降级读取镜像 VERSION + CHANGELOG）。
    """
    candidate_repos = (APP_REPO, APP_LEGACY_REPO) if APP_REPO != APP_LEGACY_REPO else (APP_REPO,)
    last_api_err = None
    for repo_slug in candidate_repos:
        api_url = f"https://api.github.com/repos/{repo_slug}/releases/latest"
        try:
            data = json.loads(_http_get_text(api_url, proxy_url=proxy_url, timeout=10))
            tag = str(data.get("tag_name", "") or "").strip()
            remote_ver = tag.lstrip("vV")
            assets = data.get("assets") or []
            zip_url = ""
            checksum_url = ""
            zip_name = ""
            zip_size = 0
            for a in assets:
                aname = str(a.get("name", "") or "")
                dl = str(a.get("browser_download_url", "") or "")
                if aname.lower().endswith(".zip") and not zip_url:
                    zip_url = dl
                    zip_name = aname
                    zip_size = int(a.get("size") or 0)
                elif aname.lower() == "sha256sums.txt":
                    checksum_url = dl
            if not zip_url:
                zip_url = str(data.get("zipball_url") or f"https://github.com/{repo_slug}/archive/refs/tags/{tag}.zip")
                zip_name = f"{tag}.zip"
                zip_size = 0
            return {
                "ok": True,
                "current_version": current_version,
                "remote_version": remote_ver,
                "tag": tag or f"v{remote_ver}",
                "has_update": is_newer_version(remote_ver, current_version),
                "title": str(data.get("name") or tag),
                "notes": str(data.get("body") or "").strip(),
                "html_url": str(data.get("html_url") or f"https://github.com/{repo_slug}/releases/tag/{tag}"),
                "zip_url": zip_url,
                "zip_name": zip_name,
                "zip_size": zip_size,
                "checksum_url": checksum_url,
                "source": "github_release_api",
            }
        except Exception as api_err:
            last_api_err = api_err
            continue

    # 降级渠道：国内镜像 raw VERSION + CHANGELOG（同时兼容新旧仓库名）
    for repo_slug in candidate_repos:
        for raw_prefix in (
            f"https://ghfast.top/https://raw.githubusercontent.com/{repo_slug}/main",
            f"https://raw.githubusercontent.com/{repo_slug}/main",
        ):
            try:
                ver_txt = _http_get_text(f"{raw_prefix}/VERSION", proxy_url=proxy_url, timeout=10).strip()
                if not ver_txt or len(ver_txt) > 32:
                    continue
                tag = f"v{ver_txt.lstrip('vV')}"
                notes_txt = ""
                try:
                    chl = _http_get_text(f"{raw_prefix}/CHANGELOG.md", proxy_url=proxy_url, timeout=10)
                    sec_m = re.search(rf"## \[{re.escape(ver_txt.lstrip('vV'))}\][^\n]*\n(.*?)(?=\n## \[|\Z)", chl, re.S)
                    if sec_m:
                        notes_txt = sec_m.group(1).strip()
                except Exception:
                    pass
                return {
                    "ok": True,
                    "current_version": current_version,
                    "remote_version": ver_txt.lstrip("vV"),
                    "tag": tag,
                    "has_update": is_newer_version(ver_txt, current_version),
                    "title": f"{tag}（通过镜像通道检出）",
                    "notes": notes_txt or "已从仓库同步变更信息。",
                    "html_url": f"https://github.com/{repo_slug}/releases/tag/{tag}",
                    "zip_url": f"https://github.com/{repo_slug}/releases/download/{tag}/Lohnaz_Trainer_{tag}_Windows.zip",
                    "zip_name": f"Lohnaz_Trainer_{tag}_Windows.zip",
                    "zip_size": 0,
                    "checksum_url": f"https://github.com/{repo_slug}/releases/download/{tag}/SHA256SUMS.txt",
                    "source": "raw_fallback",
                }
            except Exception:
                continue
    return {"ok": False, "error": f"检查更新失败：{last_api_err}"}


def get_local_trainer_sha(trainer_dir: Path) -> str:
    """读取本地 KohakuMossTrainer 的 Git HEAD 或离线标记 .upstream_sha。"""
    tdir = Path(trainer_dir)
    if (tdir / ".git").exists() and shutil.which("git"):
        try:
            res = subprocess.run(
                ["git", "-C", str(tdir), "rev-parse", "HEAD"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=4,
                creationflags=NO_WINDOW,
            )
            if res.returncode == 0 and res.stdout.strip():
                return res.stdout.strip()
        except Exception:
            pass
    sha_file = tdir / ".upstream_sha"
    if sha_file.is_file():
        return sha_file.read_text(encoding="utf-8", errors="ignore").strip()
    return ""


def check_trainer_update(trainer_dir: Path, *, proxy_url: str = "") -> dict:
    local_sha = get_local_trainer_sha(trainer_dir)
    api_url = f"https://api.github.com/repos/{TRAINER_REPO}/commits/main"
    try:
        data = json.loads(_http_get_text(api_url, proxy_url=proxy_url, timeout=10))
        remote_sha = str(data.get("sha", "") or "").strip()
        msg = str((data.get("commit") or {}).get("message", "") or "").splitlines()[0]
        return {
            "ok": True,
            "installed": is_trainer_ready(Path(trainer_dir)),
            "local_sha": local_sha[:8] if local_sha else "未知",
            "remote_sha": remote_sha[:8] if remote_sha else "",
            "remote_sha_full": remote_sha,
            "commit_message": msg,
            "has_update": bool(remote_sha and (not local_sha or not remote_sha.startswith(local_sha[:8]))),
        }
    except Exception as err:
        return {
            "ok": False,
            "installed": is_trainer_ready(Path(trainer_dir)),
            "local_sha": local_sha[:8] if local_sha else "未知",
            "error": str(err),
        }


def _sha256_file(path_obj: Path) -> str:
    h = hashlib.sha256()
    with open(path_obj, "rb") as fp:
        for chunk in iter(lambda: fp.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest().lower()


def _parse_checksums(text: str, target_name: str) -> str:
    for line in str(text or "").splitlines():
        parts = line.strip().split()
        if len(parts) >= 2 and parts[1].strip("*").lower() == target_name.lower():
            return parts[0].strip().lower()
    return ""


def _unwrap_single_root(extract_dir: Path) -> Path:
    entries = [p for p in extract_dir.iterdir() if p.name != "__MACOSX"]
    if len(entries) == 1 and entries[0].is_dir():
        return entries[0]
    return extract_dir


def download_and_verify_release_zip(
    update_info: dict,
    stage_dir: Path,
    *,
    proxy_url: str = "",
    on_progress=None,
    on_log=None,
    cancel_event=None,
) -> Path:
    """下载主程序发行包 ZIP（支持镜像回退、.part 断点续传与 SHA-256 验真），解压并返回可直接覆写的代码根目录。"""
    if cancel_event is not None and cancel_event.is_set():
        raise RuntimeError("用户已取消更新下载（已保留 .part 断点，下次将自动续传）。")

    stage = Path(stage_dir)
    stage.mkdir(parents=True, exist_ok=True)
    extract_dir = stage / "unpacked"
    shutil.rmtree(extract_dir, ignore_errors=True)

    proxy = _detect_proxy_url(proxy_url)

    zip_url = str(update_info.get("zip_url") or "").strip()
    tag = str(update_info.get("tag") or "").strip()
    zip_name = str(update_info.get("zip_name") or f"{tag or 'release'}.zip").strip()
    expected_size = max(0, int(update_info.get("zip_size") or 0))
    fallback_src_zip = f"https://github.com/{APP_REPO}/archive/refs/tags/{tag}.zip" if tag else ""

    primary_urls = [zip_url, f"https://ghfast.top/{zip_url}"] if zip_url else []
    fallback_urls = (
        [fallback_src_zip, f"https://ghfast.top/{fallback_src_zip}"]
        if fallback_src_zip and fallback_src_zip != zip_url
        else []
    )

    expected_sha = ""
    csum_url = str(update_info.get("checksum_url") or "").strip()
    if csum_url:
        for cu in (csum_url, f"https://ghfast.top/{csum_url}"):
            try:
                csum_txt = _http_get_text(cu, proxy_url=proxy, timeout=8)
                expected_sha = _parse_checksums(csum_txt, zip_name)
                if expected_sha:
                    break
            except Exception:
                continue

    dl_zip = None
    downloaded_from = ""
    last_err = "无可用更新包地址"

    if primary_urls:
        if expected_size <= 0:
            expected_size = probe_url_size(primary_urls, proxy_url=proxy, timeout=12)
        if on_log:
            sz_note = f" ({format_bytes_human(expected_size)})" if expected_size > 0 else ""
            on_log(f"[更新下载] 准备断点拉取 {zip_name}{sz_note}: {primary_urls[0]}\n")
        res = download_file_resumable(
            primary_urls,
            stage / zip_name,
            expected_size=expected_size,
            expected_sha256=expected_sha,
            proxy_url=proxy,
            on_progress=on_progress,
            on_log=on_log,
            cancel_event=cancel_event,
            chunk_size=256 * 1024,
            max_retries=2,
            timeout=45,
        )
        if res.get("cancelled"):
            raise RuntimeError("用户已取消更新下载（已保留 .part 断点，下次将自动续传）。")
        if res.get("ok"):
            dl_zip = Path(res["path"])
            downloaded_from = str(res.get("url") or primary_urls[0])
        else:
            last_err = str(res.get("error") or last_err)

    if dl_zip is None and fallback_urls:
        fb_name = f"{tag or 'release'}-source.zip"
        fb_size = probe_url_size(fallback_urls, proxy_url=proxy, timeout=12)
        if on_log:
            on_log(f"[更新下载] 主发行包拉取失败，切换源码标签归档兜底：{fallback_urls[0]}\n")
        res_fb = download_file_resumable(
            fallback_urls,
            stage / fb_name,
            expected_size=fb_size,
            proxy_url=proxy,
            on_progress=on_progress,
            on_log=on_log,
            cancel_event=cancel_event,
            chunk_size=256 * 1024,
            max_retries=2,
            timeout=45,
        )
        if res_fb.get("cancelled"):
            raise RuntimeError("用户已取消更新下载（已保留 .part 断点，下次将自动续传）。")
        if res_fb.get("ok"):
            dl_zip = Path(res_fb["path"])
            downloaded_from = str(res_fb.get("url") or fallback_urls[0])
        else:
            last_err = str(res_fb.get("error") or last_err)

    if dl_zip is None or not dl_zip.is_file():
        raise RuntimeError(f"更新包下载失败：{last_err}")

    # 仅对命中同包名的二进制发布 ZIP 做严格 SHA256 核验
    if expected_sha and zip_name.lower() in downloaded_from.lower():
        actual_sha = _sha256_file(dl_zip)
        if actual_sha != expected_sha:
            raise RuntimeError(f"SHA-256 校验未通过！期望 {expected_sha}，实际 {actual_sha}")
        if on_log:
            on_log(f"[更新验真] SHA-256 校验通过 ({actual_sha[:12]}...)\n")

    extract_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(dl_zip, "r") as zf:
        zf.extractall(extract_dir)

    root_dir = _unwrap_single_root(extract_dir)
    for sentinel in ("VERSION", "gui_local.py", "train_local.py"):
        if not (root_dir / sentinel).is_file():
            raise RuntimeError(f"更新包结构不完整，缺少关键文件：{sentinel}")
    return root_dir


def generate_apply_update_script(
    unpacked_dir: Path,
    project_root: Path,
    current_ver: str,
    target_ver: str,
    parent_pid: int,
    relaunch_cmd: list = None,
) -> Path:
    """
    生成独立 PowerShell 热替换脚本：
    等待旧 GUI 退出释放文件锁 -> 仅备份代码资产 -> 按保护清单覆写新版文件（绝不动用户数据与 venv）-> 失败回滚 -> 重启。
    """
    proj = Path(project_root).resolve()
    src = Path(unpacked_dir).resolve()
    backup_dir = proj / "workspace" / f"_update_backup_v{current_ver}"
    script_path = proj / "workspace" / "_apply_update.ps1"
    script_path.parent.mkdir(parents=True, exist_ok=True)

    protected_ps = ", ".join(f'"{x}"' for x in sorted(PROTECTED_USER_PATHS))
    relaunch_exe = ""
    relaunch_args = ""
    if relaunch_cmd:
        relaunch_exe = str(relaunch_cmd[0]).replace("'", "''")
        if len(relaunch_cmd) > 1:
            relaunch_args = " ".join(f'"{str(a)}"' for a in relaunch_cmd[1:]).replace("'", "''")
    else:
        new_exe_cand = proj / APP_EXE_NAME
        legacy_exe_cand = proj / LEGACY_APP_EXE_NAME
        if (src / APP_EXE_NAME).is_file() or new_exe_cand.is_file():
            relaunch_exe = str(new_exe_cand).replace("'", "''")
        elif (src / LEGACY_APP_EXE_NAME).is_file() or legacy_exe_cand.is_file():
            relaunch_exe = str(legacy_exe_cand).replace("'", "''")
        else:
            relaunch_exe = str(proj / "launch_ui.vbs").replace("'", "''")

    ps_code = f"""$ErrorActionPreference = 'Stop'
$ParentPid = {int(parent_pid)}
$SrcDir = '{str(src).replace("'", "''")}'
$DstDir = '{str(proj).replace("'", "''")}'
$BackupDir = '{str(backup_dir).replace("'", "''")}'
$Protected = @({protected_ps})

# 1. 等待旧控制台进程彻底退出（最多 20 秒）
for ($i = 0; $i -lt 40; $i++) {{
    if (-not (Get-Process -Id $ParentPid -ErrorAction SilentlyContinue)) {{ break }}
    Start-Sleep -Milliseconds 500
}}
Start-Sleep -Milliseconds 300

if (Test-Path $BackupDir) {{ Remove-Item -Path $BackupDir -Recurse -Force -ErrorAction SilentlyContinue }}
New-Item -ItemType Directory -Path $BackupDir -Force | Out-Null

# 2. 仅备份会被更新的源码与根目录入口（绝不触碰 models / dataset / task_profiles / local_config.json / venv）
Get-ChildItem -Path $DstDir -Force | ForEach-Object {{
    if ($Protected -contains $_.Name) {{ return }}
    $bTarget = Join-Path $BackupDir $_.Name
    Copy-Item -Path $_.FullName -Destination $bTarget -Recurse -Force
}}

# 3. 原子替换，任何失败立即回滚
try {{
    Get-ChildItem -Path $SrcDir -Force | ForEach-Object {{
        if ($Protected -contains $_.Name) {{ return }}
        $dest = Join-Path $DstDir $_.Name
        if ($_.PSIsContainer) {{
            if (Test-Path $dest) {{ Remove-Item -Path $dest -Recurse -Force }}
            Copy-Item -Path $_.FullName -Destination $dest -Recurse -Force
        }} else {{
            Copy-Item -Path $_.FullName -Destination $dest -Force
        }}
    }}
}} catch {{
    # 回滚备份
    Get-ChildItem -Path $BackupDir -Force | ForEach-Object {{
        $rDest = Join-Path $DstDir $_.Name
        Copy-Item -Path $_.FullName -Destination $rDest -Recurse -Force -ErrorAction SilentlyContinue
    }}
    Add-Type -AssemblyName System.Windows.Forms
    [System.Windows.Forms.MessageBox]::Show("更新应用失败并已自动回滚至 v{current_ver}：`n$($_.Exception.Message)", "MOSS LoRA 更新回滚", 0, 16) | Out-Null
    exit 1
}}

Remove-Item -Path (Join-Path $DstDir 'workspace\\_update_stage') -Recurse -Force -ErrorAction SilentlyContinue

# 4. 重启新版控制台
$RelaunchExe = '{relaunch_exe}'
$RelaunchArgs = '{relaunch_args}'
if ($RelaunchArgs) {{
    Start-Process -FilePath $RelaunchExe -ArgumentList $RelaunchArgs -WorkingDirectory $DstDir
}} else {{
    Start-Process -FilePath $RelaunchExe -WorkingDirectory $DstDir
}}
"""
    script_path.write_text(ps_code, encoding="utf-8-sig")
    return script_path


def _download_file_chunked(
    opener,
    url: str,
    dst_path: Path,
    *,
    headers: dict = None,
    timeout: int = 60,
    on_progress=None,
    cancel_event=None,
    label: str = "",
) -> int:
    """分块下载文件并周期性上报字节进度与响应取消事件。"""
    req = urllib.request.Request(url, headers=headers or {"User-Agent": "Lohnaz-Trainer-Updater/2.0"})
    got = 0
    last_emit = 0.0
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    with opener.open(req, timeout=timeout) as resp, open(dst_path, "wb") as out_f:
        clen = str(resp.headers.get("Content-Length") or "").strip()
        total = int(clen) if clen.isdigit() else 0
        if on_progress:
            on_progress(0, total, label or dst_path.name)
        while True:
            if cancel_event is not None and cancel_event.is_set():
                raise RuntimeError("用户取消了下载。")
            chunk = resp.read(65536)
            if not chunk:
                break
            out_f.write(chunk)
            got += len(chunk)
            now = time.monotonic()
            if on_progress and (now - last_emit >= 0.1 or (total > 0 and got >= total)):
                last_emit = now
                on_progress(got, total, label or dst_path.name)
    if on_progress:
        on_progress(got, total or got, label or dst_path.name)
    return got


def _dir_bytes_size(target_dir: Path) -> int:
    total = 0
    if not target_dir or not target_dir.exists():
        return 0
    try:
        for root, _dirs, files in os.walk(target_dir):
            for fn in files:
                try:
                    total += os.path.getsize(os.path.join(root, fn))
                except OSError:
                    pass
    except OSError:
        pass
    return total


def _run_git_with_progress(
    cmd: list,
    cwd: Path,
    *,
    watch_dir: Path = None,
    on_progress=None,
    cancel_event=None,
    label: str = "Git 同步源码",
) -> tuple:
    """运行 git clone/fetch --progress，实时解析百分比/写入字节并支持取消强杀进程树。"""
    if cancel_event is not None and cancel_event.is_set():
        return -99, "CANCELLED_BY_USER"

    run_cmd = list(cmd)
    if "--progress" not in run_cmd:
        for sub in ("clone", "fetch"):
            if sub in run_cmd:
                idx = run_cmd.index(sub)
                run_cmd.insert(idx + 1, "--progress")
                break

    proc = subprocess.Popen(
        run_cmd,
        cwd=str(cwd),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        creationflags=NO_WINDOW,
    )
    chunks = []
    unit_mult = {"b": 1, "kib": 1024, "mib": 1024 ** 2, "gib": 1024 ** 3}

    def _reader():
        buf = b""
        while True:
            ch = proc.stdout.read(512) if proc.stdout else b""
            if not ch:
                break
            chunks.append(ch)
            buf += ch
            parts = re.split(rb"[\r\n]+", buf)
            buf = parts[-1]
            for seg in parts[:-1]:
                txt = seg.decode("utf-8", errors="replace").strip()
                if not txt or on_progress is None:
                    continue
                m = re.search(
                    r"(?:Receiving|Resolving)\s+(?:objects|deltas):\s*(\d+)%\s*\((\d+)/(\d+)\)(?:,\s*([0-9.]+)\s*(GiB|MiB|KiB|B))?",
                    txt,
                    re.IGNORECASE,
                )
                if m:
                    pct = max(0, min(100, int(m.group(1))))
                    val_s, unit_s = m.group(4), m.group(5)
                    recv_b = 0
                    if val_s and unit_s:
                        try:
                            recv_b = int(float(val_s) * unit_mult.get(unit_s.lower(), 1))
                        except Exception:
                            recv_b = 0
                    if recv_b > 0 and pct > 0:
                        est_tot = max(recv_b, int(recv_b * 100 / pct))
                        on_progress(recv_b, est_tot, f"{label} ({pct}%)")
                    else:
                        disk_b = _dir_bytes_size(watch_dir) if watch_dir else 0
                        on_progress(disk_b, 0, f"{label} ({pct}%)")

    t_read = threading.Thread(target=_reader, daemon=True)
    t_read.start()

    last_disk = -1
    try:
        while proc.poll() is None:
            if cancel_event is not None and cancel_event.is_set():
                force_kill_process_tree(proc.pid)
                return -99, "CANCELLED_BY_USER"
            if watch_dir is not None and on_progress is not None:
                cur_disk = _dir_bytes_size(watch_dir)
                if cur_disk > last_disk:
                    last_disk = cur_disk
                    on_progress(cur_disk, 0, label)
            time.sleep(0.25)
    finally:
        t_read.join(timeout=1.0)

    out_txt = b"".join(chunks).decode("utf-8", errors="replace")
    return proc.returncode if proc.returncode is not None else -1, out_txt


def update_trainer_engine_clean(
    trainer_dir: Path,
    project_root: Path = PROJECT_ROOT,
    *,
    proxy_url: str = "",
    on_log=None,
    on_progress=None,
    cancel_event=None,
) -> dict:
    """
    无损更新 KohakuMossTrainer（兼容本地补丁造成的 Git 脏工作区：先备份 runs/ 与 configs/user/，
    Git 仓执行 fetch + reset --hard，非 Git 仓走系统代理下载 .part 断点 ZIP 暂存切换并重打兼容补丁）。
    """
    tdir = Path(trainer_dir)
    proj = Path(project_root)
    backup_dir = proj / "workspace" / "_trainer_preserve"
    shutil.rmtree(backup_dir, ignore_errors=True)
    for rel in ("runs", os.path.join("configs", "user")):
        src = tdir / rel
        if src.exists():
            dst = backup_dir / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(src, dst, dirs_exist_ok=True)

    proxy = _detect_proxy_url(proxy_url)
    updated_ok = False
    used_mode = ""

    def _restore_and_cleanup():
        for rel in ("runs", os.path.join("configs", "user")):
            src = backup_dir / rel
            if src.exists():
                dst = tdir / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copytree(src, dst, dirs_exist_ok=True)
        shutil.rmtree(backup_dir, ignore_errors=True)

    if cancel_event is not None and cancel_event.is_set():
        _restore_and_cleanup()
        return {"ok": False, "cancelled": True, "error": "用户已取消同步（已保留 .part 断点，下次将自动续传）。"}

    if is_trainer_ready(tdir) and (tdir / ".git").exists() and shutil.which("git"):
        if on_progress:
            on_progress(0, 0, "正在通过 Git 拉取 KohakuMossTrainer 更新...")
        git_prefix = ["git"]
        if proxy:
            git_prefix.extend(["-c", f"http.proxy={proxy}", "-c", f"https.proxy={proxy}"])
        f_rc, _f_out = _run_git_with_progress(
            [*git_prefix, "-C", str(tdir), "fetch", "--depth", "1", "origin", "main"],
            tdir,
            watch_dir=tdir,
            on_progress=on_progress,
            cancel_event=cancel_event,
            label="正在通过 Git 拉取 KohakuMossTrainer 更新",
        )
        if f_rc == -99 or (cancel_event is not None and cancel_event.is_set()):
            _restore_and_cleanup()
            return {"ok": False, "cancelled": True, "error": "用户已取消同步。"}
        if f_rc == 0:
            r_res = subprocess.run(
                ["git", "-C", str(tdir), "reset", "--hard", "origin/main"],
                capture_output=True, text=True, encoding="utf-8", errors="replace", creationflags=NO_WINDOW,
            )
            if r_res.returncode == 0 and is_trainer_ready(tdir):
                updated_ok = True
                used_mode = "git_fetch_reset"

    if cancel_event is not None and cancel_event.is_set():
        _restore_and_cleanup()
        return {"ok": False, "cancelled": True, "error": "用户已取消同步（已保留 .part 断点，下次将自动续传）。"}

    if not updated_ok:
        stage_dir = proj / "workspace" / "_trainer_stage"
        cache_dir = proj / "workspace" / "_engine_cache"
        cache_dir.mkdir(parents=True, exist_ok=True)
        cached_zip = cache_dir / "KohakuMossTrainer-main.zip"
        ext_dir = proj / "workspace" / "_trainer_extract"

        zip_urls = [
            f"https://github.com/{TRAINER_REPO}/archive/refs/heads/main.zip",
            f"https://ghfast.top/https://github.com/{TRAINER_REPO}/archive/refs/heads/main.zip",
        ]
        # 若已有 .part 断点且未处于强制 Git，优先走断点续传 ZIP，否则先试 Git clone 再回退断点 ZIP
        has_zip_resume = cached_zip.with_name(cached_zip.name + ".part").is_file() or cached_zip.is_file()

        if not has_zip_resume and shutil.which("git"):
            cmds = []
            if proxy:
                cmds.append(["git", "-c", f"http.proxy={proxy}", "-c", f"https.proxy={proxy}", "clone", "--depth", "1", f"https://github.com/{TRAINER_REPO}.git", str(stage_dir)])
            cmds.extend([
                ["git", "clone", "--depth", "1", f"https://github.com/{TRAINER_REPO}.git", str(stage_dir)],
                ["git", "clone", "--depth", "1", f"https://ghfast.top/https://github.com/{TRAINER_REPO}.git", str(stage_dir)],
            ])
            for cmd in cmds:
                if cancel_event is not None and cancel_event.is_set():
                    shutil.rmtree(stage_dir, ignore_errors=True)
                    _restore_and_cleanup()
                    return {"ok": False, "cancelled": True, "error": "用户已取消同步。"}
                if on_progress:
                    on_progress(0, 0, "正在通过 Git 克隆 KohakuMossTrainer 源码...")
                shutil.rmtree(stage_dir, ignore_errors=True)
                rc, _out = _run_git_with_progress(
                    cmd,
                    proj,
                    watch_dir=stage_dir,
                    on_progress=on_progress,
                    cancel_event=cancel_event,
                    label="正在通过 Git 克隆 KohakuMossTrainer",
                )
                if rc == -99 or (cancel_event is not None and cancel_event.is_set()):
                    shutil.rmtree(stage_dir, ignore_errors=True)
                    _restore_and_cleanup()
                    return {"ok": False, "cancelled": True, "error": "用户已取消同步。"}
                if rc == 0 and is_trainer_ready(stage_dir):
                    updated_ok = True
                    used_mode = "git_clone"
                    break

        if not updated_ok:
            shutil.rmtree(ext_dir, ignore_errors=True)
            shutil.rmtree(stage_dir, ignore_errors=True)
            probed_sz = probe_url_size(zip_urls, proxy_url=proxy, timeout=12)
            res_dl = download_file_resumable(
                zip_urls,
                cached_zip,
                expected_size=probed_sz,
                proxy_url=proxy,
                on_progress=on_progress,
                on_log=on_log,
                cancel_event=cancel_event,
                chunk_size=256 * 1024,
                max_retries=2,
                timeout=45,
            )
            if res_dl.get("cancelled"):
                shutil.rmtree(ext_dir, ignore_errors=True)
                _restore_and_cleanup()
                return {"ok": False, "cancelled": True, "error": "用户已取消同步（已保留 .part 断点，下次将自动续传）。"}
            if res_dl.get("ok"):
                try:
                    if on_progress:
                        on_progress(0, 0, "正在解压 KohakuMossTrainer 源码归档...")
                    with zipfile.ZipFile(cached_zip, "r") as zf:
                        zf.extractall(ext_dir)
                    sub = ext_dir / "KohakuMossTrainer-main"
                    if not sub.is_dir():
                        sub = _unwrap_single_root(ext_dir)
                    if is_trainer_ready(sub):
                        shutil.move(str(sub), str(stage_dir))
                    if is_trainer_ready(stage_dir):
                        updated_ok = True
                        used_mode = "zip"
                except Exception as err:
                    if on_log:
                        on_log(f"  ↳ 解压 KohakuMossTrainer 归档失败 ({err})。\n")
                finally:
                    shutil.rmtree(ext_dir, ignore_errors=True)
                    if updated_ok:
                        cached_zip.unlink(missing_ok=True)

        if updated_ok:
            shutil.rmtree(tdir, ignore_errors=True)
            shutil.move(str(stage_dir), str(tdir))

    # 恢复 runs/ 与 configs/user/
    _restore_and_cleanup()

    if not updated_ok:
        return {"ok": False, "error": "全部 Git / 镜像通道均同步失败，原有 KohakuMossTrainer 目录完整保留。"}

    try:
        info = check_trainer_update(tdir, proxy_url=proxy)
        if info.get("remote_sha_full"):
            (tdir / ".upstream_sha").write_text(info["remote_sha_full"], encoding="utf-8")
    except Exception:
        pass

    import train_local

    train_local.apply_compatibility_patches(tdir)
    if on_log:
        on_log(f"[引擎同步] KohakuMossTrainer 更新完成 ({used_mode}) 并已重打兼容补丁。\n")
    return {"ok": True, "mode": used_mode, "sha": get_local_trainer_sha(tdir)}


def is_fizgig_ready(trainer_dir: Path) -> bool:
    """校验 Fizgig 引擎源码目录是否完整包含统一 CLI 入口（families/train.py 与 families/cache.py）。"""
    tdir = Path(trainer_dir)
    return (
        (tdir / "src" / "fizgig" / "families" / "train.py").is_file()
        and (tdir / "src" / "fizgig" / "families" / "cache.py").is_file()
    )


def get_local_fizgig_version(trainer_dir: Path) -> str:
    """读取本地 Fizgig 引擎版本号（.upstream_version -> .kohya-fizgig-source.json -> RELEASE_NOTES -> 父目录名 -> pyproject/init）。"""
    tdir = Path(trainer_dir)
    uv_file = tdir / ".upstream_version"
    if uv_file.is_file():
        txt = uv_file.read_text(encoding="utf-8", errors="ignore").strip().lstrip("vV")
        if txt:
            return txt

    meta_json = tdir / ".kohya-fizgig-source.json"
    if meta_json.is_file():
        try:
            obj = json.loads(meta_json.read_text(encoding="utf-8", errors="ignore"))
            v = str(obj.get("version") or "").strip().lstrip("vV")
            if v:
                return v
        except Exception:
            pass

    docs_dir = tdir / "docs"
    if docs_dir.is_dir():
        rel_vers = []
        for f in docs_dir.glob("RELEASE_NOTES_v*.md"):
            m_rel = re.search(r"RELEASE_NOTES_v(\d+\.\d+\.\d+)\.md$", f.name)
            if m_rel:
                rel_vers.append(m_rel.group(1))
        if rel_vers:
            rel_vers.sort(key=parse_semver, reverse=True)
            return rel_vers[0]

    parent_name = tdir.parent.name if tdir.name.lower() == "source" else tdir.name
    m_dir = re.search(r"v?(\d+\.\d+\.\d+)", parent_name)
    if m_dir:
        return m_dir.group(1)

    pyproj = tdir / "pyproject.toml"
    if pyproj.is_file():
        content = pyproj.read_text(encoding="utf-8", errors="ignore")
        m = re.search(r'(?m)^\s*version\s*=\s*["\']([^"\']+)["\']', content)
        if m:
            return m.group(1).strip().lstrip("vV")

    init_py = tdir / "src" / "fizgig" / "__init__.py"
    if init_py.is_file():
        content = init_py.read_text(encoding="utf-8", errors="ignore")
        m = re.search(r'__version__\s*=\s*["\']([^"\']+)["\']', content)
        if m:
            return m.group(1).strip().lstrip("vV")
    return ""


def _list_drives_for_source_scan() -> list:
    if os.name != "nt":
        return ["/"]
    drives = []
    for letter in "CDEFGHIJKLMNOPQRSTUVWXYZ":
        root = f"{letter}:\\"
        if os.path.exists(root):
            drives.append(root)
    return drives


def discover_local_fizgig_sources(extra_roots=None, project_root: Path = PROJECT_ROOT) -> list:
    """
    检索本机已存在的 Fizgig 源码目录（绝不返回与修改目标 project_root/Fizgig 自身）。
    按版本号倒序返回 [{"path": str, "version": str, "label": str}]。
    """
    proj = Path(project_root).resolve()
    own_target = (proj / "Fizgig").resolve()
    candidates = []
    seen = set()

    def _try_add(cand: Path):
        try:
            rp = Path(cand).resolve()
        except Exception:
            return
        if rp == own_target or str(rp).lower() in seen:
            return
        if is_fizgig_ready(rp):
            seen.add(str(rp).lower())
            ver = get_local_fizgig_version(rp) or "未知版本"
            candidates.append({
                "path": str(rp),
                "version": ver,
                "label": f"Fizgig v{ver} ({rp})",
            })

    search_roots = []
    if extra_roots:
        search_roots.extend(Path(r) for r in extra_roots if r)
    search_roots.append(proj.parent)
    for drv in _list_drives_for_source_scan():
        search_roots.append(Path(drv))
    for sp in (Path.home() / "Downloads", Path.home() / "Desktop"):
        if sp.is_dir():
            search_roots.append(sp)

    # 可选通过环境变量指定自定义离线引擎归档检索目录（零硬编码本机私有路径）
    hint_env = os.environ.get("LOHNAZ_FIZGIG_HINT_DIR", "").strip()
    if hint_env:
        known_hint = Path(hint_env)
        if known_hint.is_dir():
            for sub in known_hint.glob("*/source"):
                _try_add(sub)
            for sub in known_hint.iterdir():
                if sub.is_dir():
                    _try_add(sub)

    glob_patterns = (
        "*Fizgig*",
        "*fizgig*",
        "*lora*/*/*fizgig_versions/*/source",
        "*KohyaLoraTool*/kohya_ss/fizgig_versions/*/source",
        "*/KohyaLoraTool_data/kohya_ss/fizgig_versions/*/source",
    )
    for root in search_roots:
        if not root.exists():
            continue
        _try_add(root)
        for pat in glob_patterns:
            try:
                for hit in root.glob(pat):
                    if hit.is_dir():
                        _try_add(hit)
                        if (hit / "source").is_dir():
                            _try_add(hit / "source")
            except Exception:
                pass

    candidates.sort(key=lambda d: parse_semver(d.get("version", "")), reverse=True)
    return candidates


def _preserve_fizgig_user_data(trainer_dir: Path, backup_dir: Path) -> None:
    if backup_dir.exists():
        shutil.rmtree(backup_dir, ignore_errors=True)
    for rel in ("user_data", "runs"):
        src = Path(trainer_dir) / rel
        if src.exists():
            dst = backup_dir / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(src, dst, dirs_exist_ok=True)


def _restore_fizgig_user_data(backup_dir: Path, trainer_dir: Path) -> None:
    if not backup_dir.exists():
        return
    for rel in ("user_data", "runs"):
        src = backup_dir / rel
        if src.exists():
            dst = Path(trainer_dir) / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(src, dst, dirs_exist_ok=True)


def install_fizgig_from_local_copy(
    src_dir: Path,
    dst_dir: Path,
    project_root: Path = PROJECT_ROOT,
    *,
    on_log=None,
) -> dict:
    """
    从本机已有 Fizgig 源码目录干净无损拷贝至 dst_dir（绝不修改 src_dir，跳过 __pycache__/venv/.git）。
    """
    src = Path(src_dir).resolve()
    dst = Path(dst_dir).resolve()
    proj = Path(project_root).resolve()

    if not is_fizgig_ready(src):
        return {"ok": False, "error": f"源目录不是完整的 Fizgig 源码（缺少 train.py 或 cache.py）：{src}"}
    if src == dst:
        return {"ok": False, "error": "源目录与目标目录相同，无需重复拷贝。"}

    ver = get_local_fizgig_version(src)
    backup_dir = proj / "workspace" / "_fizgig_preserve"
    stage_dir = proj / "workspace" / "_fizgig_stage"

    try:
        if on_log:
            on_log(f"[引擎复用] 正在从本机干净拷贝 Fizgig (v{ver or 'unknown'}): {src} -> {dst}\n")
        _preserve_fizgig_user_data(dst, backup_dir)
        if stage_dir.exists():
            shutil.rmtree(stage_dir, ignore_errors=True)
        stage_dir.parent.mkdir(parents=True, exist_ok=True)

        shutil.copytree(
            src,
            stage_dir,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".git", "venv", ".venv", "venv-*", "user_data", "runs"),
        )
        if not is_fizgig_ready(stage_dir):
            raise RuntimeError("暂存拷贝后 Fizgig 校验失败，已中止替换。")

        if dst.exists():
            shutil.rmtree(dst, ignore_errors=True)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(stage_dir), str(dst))
        _restore_fizgig_user_data(backup_dir, dst)
        if ver:
            (dst / ".upstream_version").write_text(ver, encoding="utf-8")
        try:
            import train_fizgig_local

            p_res = train_fizgig_local.apply_fizgig_compatibility_patches(dst)
            if on_log and p_res.get("patched"):
                on_log(f"[兼容补丁] 已自动修补 Fizgig 模块: {', '.join(p_res['patched'])}\n")
        except Exception as p_err:
            if on_log:
                on_log(f"[提示] Fizgig 兼容补丁跳过: {p_err}\n")

        if on_log:
            on_log(f"[引擎就绪] Fizgig v{ver or 'unknown'} 已完成无损本地落盘：{dst}\n")
        return {"ok": True, "mode": "local_copy", "version": ver, "path": str(dst)}
    except Exception as err:
        return {"ok": False, "error": f"本地拷贝 Fizgig 失败：{err}"}
    finally:
        shutil.rmtree(stage_dir, ignore_errors=True)
        shutil.rmtree(backup_dir, ignore_errors=True)


def check_fizgig_update(trainer_dir: Path, *, proxy_url: str = "") -> dict:
    """检查 shootthesound/Fizgig GitHub Releases 最新版本信息（支持系统代理）。"""
    local_ver = get_local_fizgig_version(trainer_dir)
    api_url = f"https://api.github.com/repos/{FIZGIG_REPO}/releases/latest"
    try:
        data = json.loads(_http_get_text(api_url, proxy_url=proxy_url, timeout=10))
        tag = str(data.get("tag_name") or "").strip()
        remote_ver = tag.lstrip("vV")
        return {
            "ok": True,
            "installed": is_fizgig_ready(Path(trainer_dir)),
            "local_version": local_ver or "未知",
            "remote_version": remote_ver or FIZGIG_DEFAULT_REF.lstrip("vV"),
            "tag": tag or FIZGIG_DEFAULT_REF,
            "title": str(data.get("name") or tag),
            "html_url": str(data.get("html_url") or f"https://github.com/{FIZGIG_REPO}/releases/tag/{tag}"),
            "zipball_url": str(data.get("zipball_url") or ""),
            "has_update": bool(remote_ver and (not local_ver or is_newer_version(remote_ver, local_ver))),
        }
    except Exception as err:
        return {
            "ok": False,
            "installed": is_fizgig_ready(Path(trainer_dir)),
            "local_version": local_ver or "未知",
            "error": str(err),
        }


def update_fizgig_engine_clean(
    trainer_dir: Path,
    project_root: Path = PROJECT_ROOT,
    *,
    ref: str = FIZGIG_DEFAULT_REF,
    proxy_url: str = "",
    on_log=None,
    on_progress=None,
    cancel_event=None,
) -> dict:
    """
    无损拉取/同步 Fizgig 源码至 trainer_dir（保留 user_data/ 与 runs/，支持 .part 断点续传 Tag ZIP、国内镜像与 git clone 兜底）。
    """
    tdir = Path(trainer_dir).resolve()
    proj = Path(project_root).resolve()
    proxy = _detect_proxy_url(proxy_url)

    if cancel_event is not None and cancel_event.is_set():
        return {"ok": False, "cancelled": True, "error": "用户已取消拉取（已保留 .part 断点，下次将自动续传）。"}

    target_ref = str(ref or FIZGIG_DEFAULT_REF).strip()
    if target_ref.lower() == "latest":
        rel_info = check_fizgig_update(tdir, proxy_url=proxy)
        target_ref = str(rel_info.get("tag") or FIZGIG_DEFAULT_REF)

    backup_dir = proj / "workspace" / "_fizgig_preserve"
    stage_dir = proj / "workspace" / "_fizgig_stage"
    ext_dir = proj / "workspace" / "_fizgig_extract"
    cache_dir = proj / "workspace" / "_engine_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cached_zip = cache_dir / f"Fizgig-{target_ref}.zip"

    _preserve_fizgig_user_data(tdir, backup_dir)
    updated_ok = False
    used_mode = ""

    tag_urls = [
        f"https://github.com/{FIZGIG_REPO}/archive/refs/tags/{target_ref}.zip",
        f"https://ghfast.top/https://github.com/{FIZGIG_REPO}/archive/refs/tags/{target_ref}.zip",
    ]

    probed_sz = probe_url_size(tag_urls, proxy_url=proxy, timeout=12)
    if on_log:
        sz_note = f" ({format_bytes_human(probed_sz)})" if probed_sz > 0 else ""
        on_log(f"[Fizgig拉取] 正在断点下载源码归档 {target_ref}{sz_note}: {tag_urls[0]}\n")

    shutil.rmtree(ext_dir, ignore_errors=True)
    shutil.rmtree(stage_dir, ignore_errors=True)

    res_dl = download_file_resumable(
        tag_urls,
        cached_zip,
        expected_size=probed_sz,
        proxy_url=proxy,
        on_progress=on_progress,
        on_log=on_log,
        cancel_event=cancel_event,
        chunk_size=256 * 1024,
        max_retries=2,
        timeout=45,
    )
    if res_dl.get("cancelled"):
        shutil.rmtree(ext_dir, ignore_errors=True)
        _restore_fizgig_user_data(backup_dir, tdir)
        shutil.rmtree(backup_dir, ignore_errors=True)
        shutil.rmtree(stage_dir, ignore_errors=True)
        return {"ok": False, "cancelled": True, "error": "用户已取消拉取（已保留 .part 断点，下次将自动续传）。"}

    if res_dl.get("ok"):
        try:
            if on_progress:
                on_progress(0, 0, f"正在解压 Fizgig ({target_ref}) 源码归档...")
            with zipfile.ZipFile(cached_zip, "r") as zf:
                zf.extractall(ext_dir)
            unpacked_root = _unwrap_single_root(ext_dir)
            if is_fizgig_ready(unpacked_root):
                shutil.move(str(unpacked_root), str(stage_dir))
                updated_ok = True
                used_mode = "tag_zip"
        except Exception as err:
            if on_log:
                on_log(f"  ↳ Fizgig 源码归档解压校验失败 ({err})。\n")
        finally:
            shutil.rmtree(ext_dir, ignore_errors=True)
            if updated_ok:
                cached_zip.unlink(missing_ok=True)

    if not updated_ok and shutil.which("git"):
        cmds = []
        if proxy:
            cmds.append([
                "git", "-c", f"http.proxy={proxy}", "-c", f"https.proxy={proxy}",
                "clone", "--depth", "1", "--branch", target_ref,
                f"https://github.com/{FIZGIG_REPO}.git", str(stage_dir),
            ])
        cmds.extend([
            ["git", "clone", "--depth", "1", "--branch", target_ref, f"https://github.com/{FIZGIG_REPO}.git", str(stage_dir)],
            ["git", "clone", "--depth", "1", "--branch", target_ref, f"https://ghfast.top/https://github.com/{FIZGIG_REPO}.git", str(stage_dir)],
        ])
        for cmd in cmds:
            if cancel_event is not None and cancel_event.is_set():
                shutil.rmtree(stage_dir, ignore_errors=True)
                _restore_fizgig_user_data(backup_dir, tdir)
                shutil.rmtree(backup_dir, ignore_errors=True)
                return {"ok": False, "cancelled": True, "error": "用户已取消拉取。"}
            if on_progress:
                on_progress(0, 0, f"正在通过 Git 克隆 Fizgig ({target_ref})...")
            shutil.rmtree(stage_dir, ignore_errors=True)
            if on_log:
                on_log(f"[Fizgig拉取] 尝试 git clone {target_ref}...\n")
            rc, _out = _run_git_with_progress(
                cmd,
                proj,
                watch_dir=stage_dir,
                on_progress=on_progress,
                cancel_event=cancel_event,
                label=f"正在通过 Git 克隆 Fizgig ({target_ref})",
            )
            if rc == -99 or (cancel_event is not None and cancel_event.is_set()):
                shutil.rmtree(stage_dir, ignore_errors=True)
                _restore_fizgig_user_data(backup_dir, tdir)
                shutil.rmtree(backup_dir, ignore_errors=True)
                return {"ok": False, "cancelled": True, "error": "用户已取消拉取。"}
            if rc == 0 and is_fizgig_ready(stage_dir):
                updated_ok = True
                used_mode = "git_clone"
                break

    if updated_ok:
        if tdir.exists():
            shutil.rmtree(tdir, ignore_errors=True)
        tdir.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(stage_dir), str(tdir))
        _restore_fizgig_user_data(backup_dir, tdir)
        ver_val = get_local_fizgig_version(tdir) or target_ref.lstrip("vV")
        (tdir / ".upstream_version").write_text(ver_val, encoding="utf-8")
        try:
            import train_fizgig_local

            p_res = train_fizgig_local.apply_fizgig_compatibility_patches(tdir)
            if on_log and p_res.get("patched"):
                on_log(f"[兼容补丁] 已自动修补 Fizgig 模块: {', '.join(p_res['patched'])}\n")
        except Exception as p_err:
            if on_log:
                on_log(f"[提示] Fizgig 兼容补丁跳过: {p_err}\n")
        shutil.rmtree(backup_dir, ignore_errors=True)
        shutil.rmtree(stage_dir, ignore_errors=True)
        if on_log:
            on_log(f"[引擎同步] Fizgig v{ver_val} 拉取完成 ({used_mode})。\n")
        return {"ok": True, "mode": used_mode, "version": ver_val, "path": str(tdir)}

    _restore_fizgig_user_data(backup_dir, tdir)
    shutil.rmtree(backup_dir, ignore_errors=True)
    shutil.rmtree(stage_dir, ignore_errors=True)
    return {"ok": False, "error": f"全部 GitHub Release / Git 通道均拉取 Fizgig ({target_ref}) 失败。"}
