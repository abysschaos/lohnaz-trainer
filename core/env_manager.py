"""Cross-PC runtime discovery, zero-pollution overlay reuse, GPU/CUDA/XPU probing, safe cache paths, and uv isolation."""

import ctypes
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import zipfile
from pathlib import Path

from .config_store import PROJECT_ROOT, is_project_isolated_python
from .trainer_runner import NO_WINDOW
from .wheel_cache import (
    download_file_resumable,
    format_bytes_human,
    prefetch_wheels_resumable,
)

TRAINER_REQUIRED_PACKAGES = (
    "kohaku-engine",
    "kohakuvault",
    "lycoris-lora",
    "anyschedule",
    "safetensors",
    "diffusers",
    "transformers",
    "accelerate",
    "pillow",
    "requests",
    "tqdm",
    "packaging",
)

FIZGIG_REQUIRED_PACKAGES = (
    "transformers",
    "tokenizers",
    "diffusers",
    "accelerate",
    "safetensors",
    "bitsandbytes",
    "hqq",
    "comfy-kitchen",
    "voluptuous",
    "sentencepiece",
    "opencv-python",
    "einops",
    "numpy",
    "pillow",
    "tqdm",
    "toml",
    "huggingface-hub",
)

ENGINE_RUNTIME_SPECS = {
    "kohaku": {
        "engine_id": "kohaku",
        "python_min": "3.10",
        "torch_spec": "torch>=2.13,<2.15",
        "transformers_spec": "transformers>=5.3",
        "overlay_supported": False,
        "required_packages": TRAINER_REQUIRED_PACKAGES,
    },
    "fizgig": {
        "engine_id": "fizgig",
        "python_min": "3.10",
        "torch_spec": "torch==2.10.0",
        "transformers_spec": "transformers==4.57.6",
        "triton_max_minor": (3, 7),
        "transformers_max_major": 5,
        "torch_max_minor": (2, 13),
        "recommended_torch": "torch==2.10.0",
        "recommended_wheel": "cu128",
        "overlay_supported": False,
        "required_packages": FIZGIG_REQUIRED_PACKAGES,
    },
}


def normalize_engine_id(engine_id: str = "kohaku") -> str:
    """规范化训练引擎 ID（目前支持 kohaku / fizgig，未知值安全回退 kohaku）。"""
    eng = str(engine_id or "kohaku").strip().lower()
    return eng if eng in ENGINE_RUNTIME_SPECS else "kohaku"


def get_engine_runtime_root(engine_id: str = "kohaku", project_root: Path = PROJECT_ROOT) -> Path:
    """返回指定引擎的独立运行时隔离根目录（runtime/engines/<engine_id>）。"""
    return Path(project_root) / "runtime" / "engines" / normalize_engine_id(engine_id)


def get_engine_venv_dir(engine_id: str = "kohaku", project_root: Path = PROJECT_ROOT) -> Path:
    """
    返回指定引擎专属 venv 目录：
    - kohaku 若根目录已存在历史 ./venv 则兼容复用，否则落盘至 runtime/engines/kohaku/venv；
    - fizgig 始终强隔离于 runtime/engines/fizgig/venv（规避 transformers 4.x 与 5.x 冲突）。
    """
    proj = Path(project_root)
    eng = normalize_engine_id(engine_id)
    if eng == "kohaku":
        legacy_venv = proj / "venv"
        if legacy_venv.is_dir():
            return legacy_venv
    return get_engine_runtime_root(eng, proj) / "venv"

EXCLUDED_MODEL_SUBDIRS = frozenset({
    "loras",
    "lora",
    "lycoris",
    "embeddings",
    "embedding",
    "controlnet",
    "hypernetworks",
    "upscale_models",
    "esrgan",
    "ipadapter",
    "insightface",
    "sams",
    "ultralytics",
    "animatediff_models",
    "configs",
})

MODEL_CATEGORY_ALIASES = frozenset({
    "diffusion_models",
    "diffusion_model",
    "unet",
    "checkpoints",
    "text_encoders",
    "text_encoder",
    "clip",
    "vae",
})


def list_windows_drives() -> list:
    """动态枚举本机全部真实本地磁盘盘符（支持 A~Z 全盘符，不硬编码 C~G）。"""
    if os.name != "nt":
        return ["/"]
    drives = []
    try:
        bitmask = ctypes.windll.kernel32.GetLogicalDrives()
        get_drive_type = ctypes.windll.kernel32.GetDriveTypeW
        for idx in range(26):
            if not (bitmask & (1 << idx)):
                continue
            letter = chr(ord("A") + idx)
            root = f"{letter}:\\"
            dtype = get_drive_type(root)
            # 2=Removable, 3=Fixed, 4=Remote(mapped), 6=RAMDisk; skip 0/1(invalid) & 5(CDROM)
            if dtype in (2, 3, 4, 6) and os.path.exists(root):
                drives.append(f"{letter}:/")
    except Exception:
        pass
    if not drives:
        for idx in range(2, 26):
            cand = f"{chr(ord('A') + idx)}:/"
            if os.path.exists(cand):
                drives.append(cand)
    return drives


def _strip_yaml_comment_and_quotes(val: str) -> str:
    s = str(val or "").strip()
    if not s:
        return ""
    # 提取引号包裹字符串并忽略引号外注释，如: "D:/AI/models" # comment
    if s[0] in ("'", '"'):
        quote = s[0]
        end_idx = s.find(quote, 1)
        if end_idx > 0:
            return s[1:end_idx].strip()
    if "#" in s:
        s = s.split("#", 1)[0].strip()
    if len(s) >= 2 and s[0] in ("'", '"') and s[-1] == s[0]:
        s = s[1:-1].strip()
    return s


def parse_comfy_extra_model_paths(comfy_root: Path) -> list:
    """
    无第三方 YAML 依赖解析 ComfyUI 根目录 extra_model_paths.yaml（支持 base_path、单行与多行列表）。
    提取存在且属于底模/文本编码器/VAE 类别的真实目录路径。
    """
    root = Path(comfy_root)
    yaml_file = None
    for cand_name in ("extra_model_paths.yaml", "extra_model_paths.yml"):
        cand = root / cand_name
        if cand.is_file():
            yaml_file = cand
            break
    if yaml_file is None:
        return []

    try:
        lines = yaml_file.read_text(encoding="utf-8", errors="ignore").splitlines()
    except Exception:
        return []

    sections = []
    cur_section = None
    cur_key = None

    for raw_line in lines:
        if not raw_line.strip() or raw_line.lstrip().startswith("#"):
            continue
        indent = len(raw_line) - len(raw_line.lstrip(" \t"))
        stripped = raw_line.strip()

        if indent == 0 and stripped.endswith(":") and not stripped.startswith("-"):
            cur_section = {"base_path": "", "entries": {}}
            sections.append(cur_section)
            cur_key = None
            continue

        if cur_section is None:
            continue

        if stripped.startswith("- "):
            item = _strip_yaml_comment_and_quotes(stripped[2:])
            if cur_key and item:
                cur_section["entries"].setdefault(cur_key, []).append(item)
            continue

        if ":" in stripped:
            k_part, v_part = stripped.split(":", 1)
            k_clean = _strip_yaml_comment_and_quotes(k_part).lower()
            v_clean = _strip_yaml_comment_and_quotes(v_part)
            if k_clean == "base_path":
                cur_section["base_path"] = v_clean
                cur_key = None
            else:
                cur_key = k_clean
                if v_clean:
                    for seg in v_clean.splitlines():
                        seg_c = seg.strip()
                        if seg_c:
                            cur_section["entries"].setdefault(k_clean, []).append(seg_c)

    resolved_roots = []
    seen = set()

    def _add_path(p_obj: Path):
        try:
            r = p_obj.resolve()
            key = str(r).lower()
            if r.is_dir() and key not in seen:
                seen.add(key)
                resolved_roots.append(r)
        except Exception:
            pass

    for sec in sections:
        base_str = sec.get("base_path", "")
        if base_str:
            bp = Path(base_str)
            if not bp.is_absolute():
                bp = root / bp
            if bp.is_dir():
                _add_path(bp)
        else:
            bp = root

        for key_name, rel_list in sec.get("entries", {}).items():
            if key_name not in MODEL_CATEGORY_ALIASES and not any(
                tag in key_name for tag in ("diffusion", "unet", "text_enc", "clip", "vae", "checkpoint")
            ):
                continue
            for rel_item in rel_list:
                cand_p = Path(rel_item)
                if not cand_p.is_absolute():
                    cand_p = bp / cand_p
                _add_path(cand_p)

    return resolved_roots


def _find_comfy_root_from_models_dir(models_dir: Path) -> Path:
    """从已知 ComfyUI/models 或整合包路径推断含 extra_model_paths.yaml 的 ComfyUI 根目录。"""
    cur = Path(models_dir)
    for cand in (cur, cur.parent, cur / "ComfyUI"):
        if (cand / "extra_model_paths.yaml").is_file() or (cand / "extra_model_paths.yml").is_file():
            return cand
    return cur


def discover_ai_model_roots(saved_comfy_dir: str = "", include_drive_scan: bool = True) -> list:
    """
    全盘宽域发现本地已有 AI 模型库根目录：
    覆盖显式设置、环境变量(COMFYUI_*/KOHAKUMOSS_WEIGHTS/HF_HOME)、extra_model_paths.yaml 共享库、
    ComfyUI Desktop / 秋叶 ComfyUI-aki / StabilityMatrix / Forge / Pinokio 与 HuggingFace 本地缓存。
    """
    roots = []
    seen = set()

    def _append_dir(path_obj: Path):
        try:
            resolved = path_obj.resolve()
            key = str(resolved).lower()
            if resolved.is_dir() and key not in seen:
                seen.add(key)
                roots.append(resolved)
        except Exception:
            pass

    def _register_comfy_base(base_dir: Path):
        if not base_dir.is_dir():
            return
        for m_pat in ("models", "ComfyUI/models", "*/ComfyUI/models", "Data/Models"):
            try:
                for m in base_dir.glob(m_pat):
                    _append_dir(m)
            except Exception:
                pass
        for yaml_host in (base_dir, base_dir / "ComfyUI"):
            for extra_dir in parse_comfy_extra_model_paths(yaml_host):
                _append_dir(extra_dir)

    # 1. 用户显式指定的 ComfyUI / 模型路径（及同级 extra_model_paths.yaml）
    if saved_comfy_dir and os.path.exists(saved_comfy_dir):
        saved_p = Path(saved_comfy_dir)
        _append_dir(saved_p)
        yaml_root = _find_comfy_root_from_models_dir(saved_p)
        for extra_dir in parse_comfy_extra_model_paths(yaml_root):
            _append_dir(extra_dir)

    # 2. 环境变量（含 HF_HOME 与 KOHAKUMOSS_WEIGHTS）
    for env_key in (
        "COMFYUI_PATH",
        "COMFY_PATH",
        "COMFYUI_MODELS",
        "KOHAKUMOSS_WEIGHTS",
        "HUGGINGFACE_HUB_CACHE",
    ):
        val = str(os.environ.get(env_key, "") or "").strip()
        if val and os.path.exists(val):
            vp = Path(val)
            _append_dir(vp)
            _register_comfy_base(vp)
    hf_home = str(os.environ.get("HF_HOME", "") or "").strip()
    if hf_home:
        hub_dir = Path(hf_home) / "hub"
        _append_dir(hub_dir if hub_dir.is_dir() else Path(hf_home))

    # 3. 项目内 ./models 及 ~/.cache/huggingface/hub
    _append_dir(PROJECT_ROOT / "models")
    default_hf_hub = Path.home() / ".cache" / "huggingface" / "hub"
    _append_dir(default_hf_hub)

    # 4. 项目同级与上级整合包、ComfyUI Desktop 与常见便携包目录
    desktop_candidates = [
        Path.home() / "Documents" / "ComfyUI",
        Path.home() / "Documents" / "ComfyUI_Desktop",
    ]
    local_app = os.environ.get("LOCALAPPDATA", "").strip()
    if local_app:
        desktop_candidates.append(Path(local_app) / "Programs" / "@comfyorgcomfyui-electron")
    for dc in desktop_candidates:
        _register_comfy_base(dc)

    for parent in (PROJECT_ROOT, PROJECT_ROOT.parent, PROJECT_ROOT.parent.parent):
        for pat in ("*[Cc]omfy*", "*[Ss]tability[Mm]atrix*", "*[Ff]orge*", "*sd-webui*"):
            try:
                for p in parent.glob(pat):
                    if p.is_dir():
                        _register_comfy_base(p)
            except Exception:
                pass

    if include_drive_scan:
        base_search_roots = []
        for drv in list_windows_drives():
            base_search_roots.append(Path(drv))
        for sub in ("Downloads", "Desktop"):
            sp = Path.home() / sub
            if sp.is_dir():
                base_search_roots.append(sp)

        dir_globs = (
            "*[Cc]omfy*",
            "*/*[Cc]omfy*",
            "*[Ss]tability[Mm]atrix*",
            "*/*[Ss]tability[Mm]atrix*",
            "*[Pp]inokio*",
            "*sd-webui*",
            "*/*sd-webui*",
            "*[Ff]orge*",
        )
        for s_root in base_search_roots:
            if not s_root.exists():
                continue
            for pat in dir_globs:
                try:
                    for p in s_root.glob(pat):
                        if p.is_dir():
                            _register_comfy_base(p)
                except Exception:
                    pass

    return roots


def discover_python_candidates(
    saved_train_py: str = "",
    saved_comfy_dir: str = "",
    include_drive_scan: bool = True,
    *,
    engine_id: str = "kohaku",
    project_root: Path = PROJECT_ROOT,
) -> list:
    """
    仅检索当前引擎专属独立 venv 候选（严格禁止捞取外部 ComfyUI / 秋叶 / Conda 等整合包环境，避免跨引擎依赖冲突）。
    返回 [{"path": str, "source": str}]。
    """
    candidates = []
    seen = set()
    proj = Path(project_root)

    def _add(py_path, source: str):
        try:
            p = Path(str(py_path).strip().strip('"'))
            if p.name.lower() == "pythonw.exe":
                cli = p.with_name("python.exe")
                if cli.is_file():
                    p = cli
            if not is_project_isolated_python(str(p), proj, require_exists=True):
                return
            resolved = str(p.resolve())
            key = resolved.lower()
            if "windowsapps" in key:
                return
            if key not in seen:
                seen.add(key)
                candidates.append({"path": resolved, "source": source})
        except Exception:
            pass

    eng = normalize_engine_id(engine_id)
    if saved_train_py:
        _add(saved_train_py, "已保存独立环境 (train_python)")
    eng_venv = get_engine_venv_dir(eng, proj)
    _add(eng_venv / "Scripts" / "python.exe", f"项目引擎隔离 venv ({eng})")
    if eng == "kohaku":
        _add(proj / "runtime" / "engines" / "kohaku" / "venv" / "Scripts" / "python.exe", "项目引擎隔离 venv (kohaku)")
        _add(proj / "venv" / "Scripts" / "python.exe", "项目包内 ./venv")
        _add(proj / ".venv" / "Scripts" / "python.exe", "项目包内 .venv")
        _add(proj / "runtime" / "venv" / "Scripts" / "python.exe", "项目 runtime/venv")

    return candidates


_PROBE_SNIPPET = r"""
import importlib.metadata, importlib.util, json, os, pathlib, sys
info = {
    "version": f"{sys.version_info[0]}.{sys.version_info[1]}.{sys.version_info[2]}",
    "version_tuple": [sys.version_info[0], sys.version_info[1]],
    "is_64bit": sys.maxsize > 2**32,
    "has_tkinter": importlib.util.find_spec("tkinter") is not None,
    "has_torch": False,
    "torch_version": "",
    "torch_cuda": "",
    "transformers_version": "",
    "diffusers_version": "",
    "triton_version": "",
    "hqq_version": "",
    "cuda_available": False,
    "xpu_available": False,
    "gpu_name": "",
    "gpu_arch": "",
    "vram_gb": 0.0,
    "has_kohakumoss": False,
    "has_fizgig": False,
    "has_pip": importlib.util.find_spec("pip") is not None,
    "has_kaggle": importlib.util.find_spec("kaggle") is not None,
    "has_hf_hub": importlib.util.find_spec("huggingface_hub") is not None,
    "missing_deps": [],
}
try:
    import tkinter  # noqa: F401
    info["has_tkinter"] = True
except Exception:
    info["has_tkinter"] = False
try:
    import torch
    info["has_torch"] = True
    info["torch_version"] = str(getattr(torch, "__version__", ""))
    info["torch_cuda"] = str(getattr(torch.version, "cuda", "") or "")
    info["cuda_available"] = bool(torch.cuda.is_available())
    if info["cuda_available"]:
        props = torch.cuda.get_device_properties(0)
        info["gpu_name"] = str(props.name)
        info["gpu_arch"] = f"sm{props.major}{props.minor}"
        info["vram_gb"] = round(props.total_memory / (1024**3), 2)
    elif hasattr(torch, "xpu") and torch.xpu.is_available():
        info["xpu_available"] = True
        props = torch.xpu.get_device_properties(0)
        info["gpu_name"] = str(props.name)
        info["gpu_arch"] = "xpu"
        info["vram_gb"] = round(props.total_memory / (1024**3), 2)
except Exception as err:
    info["torch_error"] = str(err)[:160]

def _safe_ver(dist_names):
    for dn in dist_names:
        try:
            return str(importlib.metadata.version(dn))
        except Exception:
            continue
    return ""

info["transformers_version"] = _safe_ver(("transformers",))
info["diffusers_version"] = _safe_ver(("diffusers",))
info["triton_version"] = _safe_ver(("triton-windows", "triton"))
info["hqq_version"] = _safe_ver(("hqq",))
info["has_kohakumoss"] = importlib.util.find_spec("kohakumoss") is not None
info["has_fizgig"] = importlib.util.find_spec("fizgig") is not None
req_pkgs = json.loads(os.environ.get("KM_PROBE_REQS", "[]"))
for pkg in req_pkgs:
    try:
        importlib.metadata.distribution(pkg)
    except Exception:
        info["missing_deps"].append(pkg)
print(json.dumps(info, ensure_ascii=False))
"""


def get_overlay_site_dir(project_root: Path = PROJECT_ROOT, *, engine_id: str = "kohaku") -> Path:
    """
    返回隔离覆盖依赖目录：
    - kohaku 保持向后兼容路径 runtime/overlay_site；
    - 其他引擎返回独立槽位 runtime/engines/<engine_id>/overlay_site。
    """
    proj = Path(project_root)
    eng = normalize_engine_id(engine_id)
    if eng == "kohaku":
        return proj / "runtime" / "overlay_site"
    return get_engine_runtime_root(eng, proj) / "overlay_site"


def build_runtime_pythonpath(
    trainer_dir: Path = None,
    project_root: Path = PROJECT_ROOT,
    existing: str = "",
    *,
    engine_id: str = "kohaku",
) -> str:
    """构建非侵入式子进程 PYTHONPATH：优先加载引擎 src 与对应槽位的隔离 overlay_site。"""
    parts = []
    if trainer_dir is not None:
        src_dir = Path(trainer_dir) / "src"
        if src_dir.is_dir():
            parts.append(str(src_dir.resolve()))
    overlay_dir = get_overlay_site_dir(project_root, engine_id=engine_id)
    if overlay_dir.is_dir():
        parts.append(str(overlay_dir.resolve()))
    if existing:
        for seg in existing.split(os.pathsep):
            seg_c = seg.strip()
            if seg_c and seg_c not in parts:
                parts.append(seg_c)
    return os.pathsep.join(parts)


def _parse_ver_pair(v_str: str) -> tuple:
    """解析主版本号和次版本号为整数二元组，例如 '2.10.0+cu128' -> (2, 10)。"""
    m = re.match(r"^\s*v?(\d+)(?:\.(\d+))?", str(v_str or "").strip())
    if not m:
        return (0, 0)
    return (int(m.group(1)), int(m.group(2) or 0))


def probe_python_runtime(
    py_exe: str,
    *,
    source: str = "",
    trainer_dir: Path = None,
    check_deps: bool = True,
    timeout: int = 12,
    required_packages=None,
    engine_id: str = "kohaku",
) -> dict:
    """以短超时子进程真实校验解释器版本、Tkinter、GPU/CUDA/XPU 可用性与训练依赖完整度。"""
    eng = normalize_engine_id(engine_id)
    req_list = list(
        required_packages
        if required_packages is not None
        else ENGINE_RUNTIME_SPECS[eng]["required_packages"]
    )
    p = Path(str(py_exe).strip().strip('"'))
    base = {
        "path": str(p),
        "source": source,
        "engine_id": eng,
        "exists": p.is_file(),
        "version": "",
        "version_tuple": [0, 0],
        "is_64bit": False,
        "has_tkinter": False,
        "has_torch": False,
        "torch_version": "",
        "torch_cuda": "",
        "transformers_version": "",
        "diffusers_version": "",
        "triton_version": "",
        "hqq_version": "",
        "cuda_available": False,
        "xpu_available": False,
        "gpu_name": "",
        "gpu_arch": "",
        "vram_gb": 0.0,
        "is_embeded": ("python_embed" in str(p).lower()) or any(p.parent.glob("python*._pth")),
        "has_kohakumoss": False,
        "has_fizgig": False,
        "has_pip": False,
        "has_kaggle": False,
        "has_hf_hub": False,
        "missing_deps": list(req_list),
        "engine_compat_ok": True,
        "engine_compat_notes": [],
        "usable_for_train": False,
        "usable_for_gui": False,
        "score": 0,
        "label": f"❌ 不可用 ({p})",
    }
    if not p.is_file():
        return base

    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env["KM_PROBE_REQS"] = json.dumps(req_list if check_deps else [])
    overlay_dir = get_overlay_site_dir(PROJECT_ROOT, engine_id=eng)
    if trainer_dir is not None or overlay_dir.is_dir():
        env["PYTHONPATH"] = build_runtime_pythonpath(
            trainer_dir, PROJECT_ROOT, env.get("PYTHONPATH", ""), engine_id=eng
        )

    try:
        res = subprocess.run(
            [str(p), "-c", _PROBE_SNIPPET],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            env=env,
            creationflags=NO_WINDOW,
        )
        if res.returncode == 0 and res.stdout.strip():
            parsed = json.loads(res.stdout.strip().splitlines()[-1])
            base.update(parsed)
    except Exception as err:
        base["probe_error"] = str(err)[:160]
        return base

    vt = tuple(base.get("version_tuple") or (0, 0))
    py_ok = base.get("is_64bit", False) and vt >= (3, 10)
    gpu_ok = bool(base.get("cuda_available") or base.get("xpu_available"))

    compat_ok = True
    compat_notes = []
    compat_penalty = 0
    tf_ver = _parse_ver_pair(base.get("transformers_version", ""))
    torch_ver = _parse_ver_pair(base.get("torch_version", ""))
    triton_ver = _parse_ver_pair(base.get("triton_version", ""))

    if eng == "fizgig" and base.get("has_torch"):
        if (tf_ver != (0, 0) and tf_ver[0] >= 5) or (torch_ver != (0, 0) and torch_ver >= (2, 13)):
            compat_ok = False
            compat_penalty = 120
            compat_notes.append("与 Fizgig 不兼容（检测到 Kohaku/新版 Torch>=2.13 或 Transformers 5.x，请使用独立 Fizgig venv）")
        if triton_ver != (0, 0) and triton_ver >= (3, 7):
            compat_penalty += 20
            compat_notes.append("警告：triton>=3.7 可能导致 Krea 2 预览在 torch.compile 中挂死，建议锁定 triton-windows>=3.5.1,<3.7")
    elif eng == "kohaku" and base.get("has_torch"):
        if tf_ver != (0, 0) and tf_ver < (5, 0):
            compat_penalty = 10
            compat_notes.append("提示：检测到 Transformers 4.x（KohakuMossTrainer 推荐 Transformers>=5.3，可通过 overlay_site 补齐）")

    base["engine_compat_ok"] = compat_ok
    base["engine_compat_notes"] = compat_notes
    base["usable_for_train"] = bool(py_ok and gpu_ok and compat_ok)
    base["usable_for_gui"] = bool(py_ok and base.get("has_tkinter"))

    score = 0
    if py_ok:
        score += 20
    if gpu_ok:
        score += 100
    elif base.get("has_torch"):
        score += 10
    eng_venv = get_engine_venv_dir(eng, PROJECT_ROOT)
    if "项目" in source or (str(eng_venv).lower() in base["path"].lower()):
        score += 40
    if "已保存" in source:
        score += 15
    if eng == "kohaku" and base.get("has_kohakumoss"):
        score += 15
    elif eng == "fizgig" and base.get("has_fizgig"):
        score += 15
    score -= len(base.get("missing_deps") or []) * 2
    score -= compat_penalty
    base["score"] = score

    if not compat_ok:
        base["label"] = (
            f"❌ 与 Fizgig 不兼容 | Py{base.get('version') or '?'} | Torch {base.get('torch_version') or '?'} "
            f"| TF {base.get('transformers_version') or '?'}"
        )
    elif base["usable_for_train"]:
        miss_n = len(base.get("missing_deps") or [])
        if miss_n == 0:
            miss_txt = "依赖齐全"
        elif ENGINE_RUNTIME_SPECS[eng]["overlay_supported"]:
            miss_txt = f"缺 {miss_n} 项训练包(可零污染补齐)"
        else:
            miss_txt = f"缺 {miss_n} 项依赖（建议独立 venv 安装/补齐）"
        base["label"] = (
            f"✅ {source or 'GPU环境'} | Py{base['version']} | Torch {base['torch_version']} "
            f"[{base['gpu_arch'] or 'CUDA'}] | {miss_txt}"
        )
    elif py_ok and base.get("has_torch"):
        base["label"] = f"⚠️ {source or 'CPU Torch'} | Py{base['version']} | PyTorch 仅 CPU 可用"
    elif base["usable_for_gui"]:
        base["label"] = f"🧩 {source or '标准Python'} | Py{base['version']} | 可驱动界面/云端(无Torch)"
    else:
        base["label"] = f"❌ {source or '不兼容'} | Py{base.get('version') or '?'}"

    return base


def _quick_looks_like_torch_env(py_path: str) -> bool:
    p = Path(py_path)
    py_dir = p.parent
    return (
        (py_dir / "Lib" / "site-packages" / "torch").is_dir()
        or (py_dir.parent / "Lib" / "site-packages" / "torch").is_dir()
        or "venv" in str(p).lower()
        or "python_embed" in str(p).lower()
    )


def select_best_train_python(
    saved_train_py: str = "",
    saved_comfy_dir: str = "",
    *,
    trainer_dir: Path = None,
    include_drive_scan: bool = True,
    engine_id: str = "kohaku",
) -> dict:
    """
    自动择优选择训练 Python：
    优先复用指定引擎隔离 venv / 包内 venv / 已保存可用环境 / 其他整合包 GPU CUDA/XPU Python；
    若无任何 GPU Python 但系统有 GUI Python，清晰标记 mode='cloud_only' 或 'needs_install'。
    """
    eng = normalize_engine_id(engine_id)
    cands = discover_python_candidates(
        saved_train_py=saved_train_py,
        saved_comfy_dir=saved_comfy_dir,
        include_drive_scan=include_drive_scan,
        engine_id=eng,
    )
    probed = []
    for item in cands:
        if not _quick_looks_like_torch_env(item["path"]) and item["path"].lower() != str(Path(sys.executable).resolve()).lower():
            # 先快速探针，若前几轮已命中高分可用环境就免去大量多余探针开销
            pass
        info = probe_python_runtime(
            item["path"],
            source=item["source"],
            trainer_dir=trainer_dir,
            engine_id=eng,
        )
        probed.append(info)
        if info["usable_for_train"] and ("项目" in item["source"] or "已保存" in item["source"]):
            if len(info["missing_deps"]) == 0:
                return {"mode": "ready", "selected": info, "candidates": probed}

    usable_gpu = sorted((x for x in probed if x["usable_for_train"]), key=lambda d: d["score"], reverse=True)
    if usable_gpu:
        best = usable_gpu[0]
        if len(best["missing_deps"]) == 0:
            mode = "ready"
        elif ENGINE_RUNTIME_SPECS[eng]["overlay_supported"]:
            mode = "reuse_overlay"
        else:
            mode = "needs_install"
        return {"mode": mode, "selected": best, "candidates": probed}

    gpus = detect_local_gpus()
    has_gpu_hw = any(g.get("kind") in ("nvidia", "xpu") for g in gpus)
    usable_gui = [x for x in probed if x["usable_for_gui"]]
    fallback = usable_gui[0] if usable_gui else (probed[0] if probed else {})
    return {
        "mode": "needs_install" if has_gpu_hw else "cloud_only",
        "selected": fallback,
        "candidates": probed,
        "gpus": gpus,
    }


def recommend_cuda_wheel_tag(cuda_ver_tuple: tuple) -> str:
    """按照 KohakuMossTrainer scripts/install/install.ps1 官方规则匹配 cu130 / cu128 / cu126。"""
    major, minor = int(cuda_ver_tuple[0]), int(cuda_ver_tuple[1])
    code = major * 100 + minor
    if code >= 1300:
        return "cu130"
    if code >= 1208:
        return "cu128"
    if code >= 1206:
        return "cu126"
    return "driver_too_old"


def detect_local_gpus() -> list:
    """探测本机 NVIDIA 多显卡（含 SM 算力、驱动 CUDA 版本）与 Intel Arc XPU。"""
    gpus = []
    driver_cuda = ""
    wheel_tag = "cu128"
    try:
        raw_smi = subprocess.run(
            ["nvidia-smi"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=4,
            creationflags=NO_WINDOW,
        )
        if raw_smi.returncode == 0:
            m = re.search(r"CUDA\s+(?:UMD\s+)?Version:\s*(\d+)\.(\d+)", raw_smi.stdout)
            if m:
                driver_cuda = f"{m.group(1)}.{m.group(2)}"
                wheel_tag = recommend_cuda_wheel_tag((int(m.group(1)), int(m.group(2))))

        q_smi = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,name,memory.total,memory.free,compute_cap", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=4,
            creationflags=NO_WINDOW,
        )
        if q_smi.returncode == 0 and q_smi.stdout.strip():
            for line in q_smi.stdout.strip().splitlines():
                parts = [p.strip() for p in line.split(",")]
                if len(parts) < 5:
                    continue
                idx = int(parts[0])
                name = parts[1]
                tot_gb = round(float(parts[2]) / 1024.0, 2)
                free_gb = round(float(parts[3]) / 1024.0, 2)
                cap_parts = parts[4].split(".")
                major = int(cap_parts[0])
                minor = int(cap_parts[1]) if len(cap_parts) > 1 else 0
                sm = major * 10 + minor
                gpus.append({
                    "index": idx,
                    "kind": "nvidia",
                    "name": name,
                    "total_gb": tot_gb,
                    "free_gb": free_gb,
                    "sm": sm,
                    "arch": f"sm{sm}",
                    "bf16": sm >= 80,
                    "fp8": sm >= 89,
                    "supported": sm >= 70,
                    "driver_cuda": driver_cuda,
                    "recommended_wheel": wheel_tag,
                })
    except Exception:
        pass

    if not gpus and os.name == "nt":
        try:
            ps_res = subprocess.run(
                [
                    "powershell",
                    "-NoProfile",
                    "-Command",
                    "(Get-CimInstance Win32_VideoController).Name",
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=5,
                creationflags=NO_WINDOW,
            )
            if ps_res.returncode == 0:
                for line in ps_res.stdout.splitlines():
                    if "Intel(R) Arc" in line:
                        gpus.append({
                            "index": len(gpus),
                            "kind": "xpu",
                            "name": line.strip(),
                            "total_gb": 16.0,
                            "free_gb": 14.0,
                            "sm": 0,
                            "arch": "xpu",
                            "bf16": True,
                            "fp8": False,
                            "supported": True,
                            "driver_cuda": "",
                            "recommended_wheel": "xpu",
                        })
        except Exception:
            pass

    return gpus


def _is_pure_ascii_no_space(text: str) -> bool:
    return bool(text) and text.isascii() and (" " not in text)


def get_safe_ascii_cache_env(project_root: Path = PROJECT_ROOT, gpu_device: str = "auto") -> dict:
    """
    构造跨 PC 训练安全环境变量：
    1. 强制 CUDA_DEVICE_ORDER=PCI_BUS_ID（多卡序与 nvidia-smi 一致），按需设置 CUDA_VISIBLE_DEVICES；
    2. 当用户目录/项目路径含中文或空格时，将 Triton / TorchInductor 缓存重定向到纯 ASCII 路径，防 Windows 编译崩溃。
    """
    env_patch = {"CUDA_DEVICE_ORDER": "PCI_BUS_ID"}
    dev_clean = str(gpu_device or "auto").strip().lower()
    if dev_clean and dev_clean not in ("auto", "all"):
        env_patch["CUDA_VISIBLE_DEVICES"] = str(gpu_device).strip()

    ws_cache = (Path(project_root) / "workspace" / ".cache").resolve()
    user_home = str(Path.home())
    needs_redirect = (not _is_pure_ascii_no_space(user_home)) or (not _is_pure_ascii_no_space(str(ws_cache)))
    if needs_redirect:
        ascii_root = None
        for cand in (
            Path(os.environ.get("ProgramData", r"C:\ProgramData")) / "moss_trainer_cache",
            Path(tempfile.gettempdir()) / "moss_trainer_cache",
            Path(r"C:\moss_trainer_cache"),
        ):
            if _is_pure_ascii_no_space(str(cand)):
                try:
                    cand.mkdir(parents=True, exist_ok=True)
                    ascii_root = cand
                    break
                except Exception:
                    continue
        if ascii_root is None:
            ascii_root = ws_cache
            ascii_root.mkdir(parents=True, exist_ok=True)
    else:
        ascii_root = ws_cache
        ascii_root.mkdir(parents=True, exist_ok=True)

    triton_dir = ascii_root / "triton"
    inductor_dir = ascii_root / "torchinductor"
    triton_dir.mkdir(parents=True, exist_ok=True)
    inductor_dir.mkdir(parents=True, exist_ok=True)
    env_patch["TRITON_CACHE_DIR"] = str(triton_dir)
    env_patch["TORCHINDUCTOR_CACHE_DIR"] = str(inductor_dir)
    return env_patch


def ensure_kohakumoss_editable_metadata(
    train_python: str,
    trainer_dir: Path,
    project_root: Path = PROJECT_ROOT,
    *,
    on_log=None,
) -> bool:
    """
    确保独立 venv 中已注册 kohakumoss 的 editable .dist-info 元数据（不重装任何依赖），
    防止 kohakumoss.cli.doctor 调用 importlib.metadata.requires('kohakumoss') 触发 PackageNotFoundError。
    """
    py_exe = str(train_python or "").strip()
    tdir = Path(trainer_dir)
    if not py_exe or not Path(py_exe).is_file() or not (tdir / "pyproject.toml").is_file():
        return False

    check_code = "import importlib.metadata as m; m.distribution('kohakumoss')"
    try:
        chk = subprocess.run(
            [py_exe, "-c", check_code],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=10,
            creationflags=NO_WINDOW,
        )
        if chk.returncode == 0:
            return True
    except Exception:
        pass

    uv_bin = shutil.which("uv")
    local_uv = Path(project_root) / "runtime" / "uv.exe"
    if not uv_bin and local_uv.is_file():
        uv_bin = str(local_uv)

    if uv_bin:
        cmd = [str(uv_bin), "pip", "install", "--python", py_exe, "--no-deps", "-e", str(tdir)]
    else:
        cmd = [py_exe, "-m", "pip", "install", "--no-deps", "--no-build-isolation", "-e", str(tdir)]

    if on_log:
        on_log("[Kohaku环境] 正在注册 kohakumoss 包元数据 (--no-deps -e)...\n")

    try:
        inst = subprocess.run(
            cmd,
            cwd=str(project_root),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=60,
            creationflags=NO_WINDOW,
        )
        if inst.returncode != 0:
            return False
        rechk = subprocess.run(
            [py_exe, "-c", check_code],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=10,
            creationflags=NO_WINDOW,
        )
        return rechk.returncode == 0
    except Exception:
        return False


def run_kohakumoss_doctor(
    train_python: str,
    trainer_dir: Path,
    *,
    clear_failures: bool = False,
    timeout: int = 60,
) -> dict:
    """调用 KohakuMossTrainer 内置 kohakumoss.cli.doctor 生成结构化硬件与工具链体检报告。"""
    py_exe = str(train_python or sys.executable).strip()
    if not Path(py_exe).is_file():
        return {"ok": False, "error": f"未找到训练 Python 解释器：{py_exe}"}
    if not (Path(trainer_dir) / "src" / "kohakumoss" / "cli" / "doctor.py").is_file():
        return {"ok": False, "error": "KohakuMossTrainer 尚未安装完整，无法运行 doctor 诊断。"}

    ensure_kohakumoss_editable_metadata(py_exe, Path(trainer_dir), PROJECT_ROOT)
    try:
        import train_local

        train_local.patch_kohakumoss_toolchain_encoding(Path(trainer_dir))
    except Exception:
        pass

    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tf:
        rep_path = Path(tf.name)

    try:
        env = os.environ.copy()
        env["PYTHONUTF8"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"
        env["PYTHONPATH"] = build_runtime_pythonpath(trainer_dir, PROJECT_ROOT, env.get("PYTHONPATH", ""))
        env.update(get_safe_ascii_cache_env(PROJECT_ROOT))
        cmd = [py_exe, "-m", "kohakumoss.cli.doctor", "--json", str(rep_path)]
        if clear_failures:
            cmd.append("--clear-failures")
        res = subprocess.run(
            cmd,
            cwd=str(trainer_dir),
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            creationflags=NO_WINDOW,
        )
        if rep_path.is_file() and rep_path.stat().st_size > 0:
            report = json.loads(rep_path.read_text(encoding="utf-8", errors="ignore"))
            if isinstance(report, dict):
                report["venv_missing"] = not (
                    bool(str(train_python or "").strip())
                    and is_project_isolated_python(py_exe, PROJECT_ROOT, require_exists=True)
                )
                report["effective_python"] = py_exe
            return {"ok": True, "report": report, "stdout": res.stdout, "stderr": res.stderr}
        return {
            "ok": False,
            "error": (res.stderr or res.stdout or f"doctor exited with {res.returncode}")[:4000],
        }
    except Exception as err:
        return {"ok": False, "error": str(err)}
    finally:
        try:
            rep_path.unlink(missing_ok=True)
        except Exception:
            pass


_FIZGIG_DOCTOR_SNIPPET = r"""
import importlib.metadata, importlib.util, json, os, platform, sys
_fg_src = os.environ.get("FG_SRC_DIR", "")
if _fg_src and _fg_src not in sys.path:
    sys.path.insert(0, _fg_src)
rep = {
    "engine": "fizgig",
    "os": platform.system(),
    "os_release": platform.release(),
    "python": f"{sys.version_info[0]}.{sys.version_info[1]}.{sys.version_info[2]}",
    "torch_cuda": "",
    "devices": [],
    "packages": {},
    "families": {},
    "missing": [],
    "warnings": [],
}
try:
    import torch
    rep["torch_cuda"] = str(getattr(torch.version, "cuda", "") or "")
    rep["packages"]["torch"] = str(getattr(torch, "__version__", ""))
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(i)
            sm = props.major * 10 + props.minor
            rep["devices"].append({
                "index": i,
                "name": str(props.name),
                "arch": f"sm{sm}",
                "memory_gib": round(props.total_memory / (1024**3), 2),
                "bf16": sm >= 80,
                "fp8": sm >= 89,
            })
    else:
        rep["missing"].append({"what": "torch.cuda.is_available() == False", "fix": "请安装 cu128 PyTorch 或检查 NVIDIA 驱动"})
except Exception as err:
    rep["missing"].append({"what": f"torch 导入失败: {err}", "fix": "点击下方【⚡ 一键安装/修复独立环境】自动部署项目隔离 venv"})

for mod_name, dist_name in (
    ("torchvision", "torchvision"),
    ("transformers", "transformers"),
    ("tokenizers", "tokenizers"),
    ("diffusers", "diffusers"),
    ("accelerate", "accelerate"),
    ("safetensors", "safetensors"),
    ("bitsandbytes", "bitsandbytes"),
    ("hqq", "hqq"),
    ("comfy_kitchen", "comfy-kitchen"),
    ("voluptuous", "voluptuous"),
    ("sentencepiece", "sentencepiece"),
    ("cv2", "opencv-python"),
    ("einops", "einops"),
    ("numpy", "numpy"),
    ("triton", "triton-windows"),
    ("huggingface_hub", "huggingface-hub"),
    ("hf_xet", "hf_xet"),
    ("pillow", "pillow"),
    ("tqdm", "tqdm"),
    ("toml", "toml"),
    ("fastapi", "fastapi"),
    ("uvicorn", "uvicorn"),
):
    ver = ""
    for dn in (dist_name, mod_name):
        try:
            ver = str(importlib.metadata.version(dn))
            break
        except Exception:
            continue
    if not ver and importlib.util.find_spec(mod_name) is not None:
        ver = "installed"
    rep["packages"][dist_name] = ver

req_list = json.loads(os.environ.get("FG_DOCTOR_REQS", "[]"))
for req in req_list:
    if not rep["packages"].get(req):
        try:
            rep["packages"][req] = str(importlib.metadata.version(req))
        except Exception:
            pass
    if not rep["packages"].get(req):
        fix_hint = "pip install " + req
        if req == "hqq":
            fix_hint = "设置 DISABLE_CUDA=1 后安装 hqq==0.2.8.post1"
        rep["missing"].append({"what": f"缺少依赖包: {req}", "fix": fix_hint})

for fam_mod in ("fizgig.families.anima", "fizgig.families.krea2"):
    try:
        __import__(fam_mod)
        rep["families"][fam_mod] = "ok"
    except Exception as err:
        rep["families"][fam_mod] = f"error: {err}"
        rep["missing"].append({"what": f"导入 {fam_mod} 失败: {err}", "fix": "核对 Fizgig 源码完整性与独立 venv 依赖"})

tf_v = rep["packages"].get("transformers", "")
if tf_v.startswith("5."):
    rep["warnings"].append("transformers>=5.x 与 Fizgig 不兼容（官方锁死 transformers==4.57.6），请使用独立 Fizgig venv。")
tr_v = rep["packages"].get("triton-windows", "")
if tr_v:
    parts = tr_v.split(".")
    try:
        if (int(parts[0]), int(parts[1])) >= (3, 7):
            rep["warnings"].append(f"triton-windows={tr_v} >= 3.7：已知会导致 Krea 2 预览在 torch.compile 中挂死，请降级至 >=3.5.1,<3.7。")
    except Exception:
        pass
if not rep["packages"].get("fastapi") or not rep["packages"].get("uvicorn"):
    rep["warnings"].append("未安装 fastapi/uvicorn（不影响无头 CLI 训练，如需打开 Fizgig 原生 Web 工作台请补装）。")

print(json.dumps(rep, ensure_ascii=False))
"""


def run_fizgig_doctor(
    train_python: str,
    trainer_dir: Path,
    *,
    timeout: int = 25,
) -> dict:
    """运行 Fizgig 独立环境体检（严格跳过 Kohaku overlay_site，检查 Torch 2.10 / TF 4.57 / HQQ / Triton <3.7 与驱动导入）。"""
    py_exe = str(train_python or sys.executable).strip()
    if not Path(py_exe).is_file():
        return {"ok": False, "error": f"未找到 Fizgig 训练 Python 解释器：{py_exe}"}
    tdir = Path(trainer_dir)
    if not (tdir / "src" / "fizgig" / "families" / "train.py").is_file():
        return {"ok": False, "error": f"Fizgig 源码目录不完整：{tdir}"}

    src_dir = (tdir / "src").resolve()
    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env["FG_DOCTOR_REQS"] = json.dumps(list(FIZGIG_REQUIRED_PACKAGES))
    env["FG_SRC_DIR"] = str(src_dir)
    env["PYTHONPATH"] = str(src_dir)
    env.update(get_safe_ascii_cache_env(PROJECT_ROOT))

    try:
        res = subprocess.run(
            [py_exe, "-c", _FIZGIG_DOCTOR_SNIPPET],
            cwd=str(src_dir),
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            creationflags=NO_WINDOW,
        )
        if res.returncode == 0 and res.stdout.strip():
            report = json.loads(res.stdout.strip().splitlines()[-1])
            if isinstance(report, dict):
                report["venv_missing"] = not (
                    bool(str(train_python or "").strip())
                    and is_project_isolated_python(py_exe, PROJECT_ROOT, require_exists=True)
                )
                report["effective_python"] = py_exe
                if not report.get("devices"):
                    try:
                        report["host_gpus"] = detect_local_gpus()
                    except Exception:
                        report["host_gpus"] = []
            return {"ok": True, "report": report, "stdout": res.stdout, "stderr": res.stderr}
        return {
            "ok": False,
            "error": (res.stderr or res.stdout or f"fizgig doctor exited with {res.returncode}")[:600],
        }
    except Exception as err:
        return {"ok": False, "error": str(err)}


def run_engine_doctor(
    engine_id: str,
    train_python: str,
    trainer_dir: Path,
    *,
    clear_failures: bool = False,
    timeout: int = 30,
) -> dict:
    """按引擎 ID 分发至 KohakuMoss 或 Fizgig 硬件与工具链体检。"""
    eng = normalize_engine_id(engine_id)
    if eng == "fizgig":
        return run_fizgig_doctor(train_python, trainer_dir, timeout=timeout)
    return run_kohakumoss_doctor(train_python, trainer_dir, clear_failures=clear_failures, timeout=timeout)


def _detect_proxy_url_safe() -> str:
    try:
        from .kaggle_bridge import detect_system_proxy_url

        return detect_system_proxy_url()
    except Exception:
        return ""


def ensure_uv_binary(
    project_root: Path = PROJECT_ROOT,
    *,
    proxy_url: str = "",
    on_log=None,
    on_progress=None,
    cancel_event=None,
) -> Path:
    """定位系统已有 uv 或通过断点续传下载独立单文件 uv.exe 到包内 runtime/uv.exe。"""
    which_uv = shutil.which("uv")
    if which_uv and Path(which_uv).is_file():
        if on_progress:
            on_progress({"stage": "阶段 1/4 · 已定位包管理器 uv", "detail": which_uv, "downloaded": 0, "total": 0})
        return Path(which_uv)
    local_uv = Path(project_root) / "runtime" / "uv.exe"
    if local_uv.is_file() and local_uv.stat().st_size > 100000:
        if on_progress:
            on_progress({"stage": "阶段 1/4 · 已就绪本地 uv.exe", "detail": str(local_uv), "downloaded": 0, "total": 0})
        return local_uv

    local_uv.parent.mkdir(parents=True, exist_ok=True)
    proxy = proxy_url or _detect_proxy_url_safe()
    urls = [
        "https://github.com/astral-sh/uv/releases/latest/download/uv-x86_64-pc-windows-msvc.zip",
        "https://ghfast.top/https://github.com/astral-sh/uv/releases/latest/download/uv-x86_64-pc-windows-msvc.zip",
    ]
    tmp_zip = local_uv.parent / "uv_dl.zip"
    if on_log:
        on_log(f"[包内引导] 正在获取便携包管理器 uv ({urls[0]})...\n")
    res = download_file_resumable(
        urls,
        tmp_zip,
        proxy_url=proxy,
        on_progress=lambda got, tot, fn: _emit_stage_progress(
            on_progress,
            f"阶段 1/4 · 正在断点下载包管理器 uv ({format_bytes_human(tot) if tot > 0 else '未知大小'})",
            fn,
            got,
            tot,
            byte_label="已下载",
        ),
        on_log=on_log,
        cancel_event=cancel_event,
        timeout=60,
    )
    if res.get("cancelled"):
        raise RuntimeError(res.get("error") or "用户取消了环境配置操作。")
    if not res.get("ok"):
        raise RuntimeError(res.get("error") or "未能自动获取 uv.exe，请检查网络或代理后重试。")

    try:
        with zipfile.ZipFile(tmp_zip, "r") as zf:
            for member in zf.namelist():
                if member.lower().endswith("uv.exe"):
                    with zf.open(member) as src_f, open(local_uv, "wb") as dst_f:
                        shutil.copyfileobj(src_f, dst_f)
                    break
        if local_uv.is_file():
            tmp_zip.unlink(missing_ok=True)
            return local_uv
    except Exception as err:
        tmp_zip.unlink(missing_ok=True)
        raise RuntimeError(f"解压 uv.exe 失败: {err}") from err

    raise RuntimeError("下载归档中未包含 uv.exe，请检查网络或代理后重试。")


class _IO_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("ReadOperationCount", ctypes.c_uint64),
        ("WriteOperationCount", ctypes.c_uint64),
        ("OtherOperationCount", ctypes.c_uint64),
        ("ReadTransferCount", ctypes.c_uint64),
        ("WriteTransferCount", ctypes.c_uint64),
        ("OtherTransferCount", ctypes.c_uint64),
    ]


def _get_process_io_write_bytes(proc) -> int:
    """读取子进程累计写入字节数（Windows GetProcessIoCounters，失败时安全返回 0）。"""
    if os.name != "nt" or proc is None:
        return 0
    handle = getattr(proc, "_handle", None)
    if not handle:
        return 0
    try:
        counters = _IO_COUNTERS()
        ok = ctypes.windll.kernel32.GetProcessIoCounters(ctypes.c_void_p(int(handle)), ctypes.byref(counters))
        if ok:
            return int(counters.WriteTransferCount)
    except Exception:
        pass
    return 0


def _sum_dir_bytes(dirs: list) -> int:
    total = 0
    for d in dirs or ():
        try:
            p = Path(d)
            if p.is_dir():
                for f in p.rglob("*"):
                    if f.is_file():
                        total += f.stat().st_size
        except Exception:
            pass
    return total


def _run_stream_cmd(
    cmd: list,
    *,
    cwd: Path = None,
    env: dict = None,
    on_log=None,
    cancel_event=None,
    on_io_tick=None,
    watch_dirs: list = None,
) -> int:
    base_dir_bytes = _sum_dir_bytes(watch_dirs) if (on_io_tick is not None and watch_dirs) else 0
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd) if cwd else None,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        creationflags=NO_WINDOW,
    )
    stop_watch = threading.Event()
    last_log_tail = [""]

    def _watch():
        while not stop_watch.wait(0.6):
            if proc.poll() is not None:
                break
            if cancel_event is not None and cancel_event.is_set():
                try:
                    proc.kill()
                except Exception:
                    pass
                break
            if on_io_tick is not None:
                try:
                    wb = _get_process_io_write_bytes(proc)
                    if watch_dirs:
                        delta = max(0, _sum_dir_bytes(watch_dirs) - base_dir_bytes)
                        wb = max(wb, delta)
                    on_io_tick(wb, last_log_tail[0])
                except Exception:
                    pass

    watcher = None
    if cancel_event is not None or on_io_tick is not None:
        watcher = threading.Thread(target=_watch, daemon=True)
        watcher.start()

    try:
        for line in iter(proc.stdout.readline, ""):
            if cancel_event is not None and cancel_event.is_set():
                try:
                    proc.kill()
                except Exception:
                    pass
                raise RuntimeError("用户取消了环境配置操作。")
            s_line = line.strip()
            if s_line:
                last_log_tail[0] = s_line
            if line and on_log:
                on_log("  " + line)
    finally:
        stop_watch.set()
        try:
            proc.stdout.close()
        except Exception:
            pass
        if watcher is not None:
            watcher.join(timeout=1.5)

    rc = proc.wait()
    if cancel_event is not None and cancel_event.is_set():
        raise RuntimeError("用户取消了环境配置操作。")
    return rc


def _emit_stage_progress(on_progress, stage: str, detail: str = "", downloaded: int = 0, total: int = 0, byte_label: str = "已下载/写入"):
    if on_progress is None:
        return
    try:
        on_progress({
            "stage": stage,
            "detail": detail,
            "downloaded": max(0, int(downloaded or 0)),
            "total": max(0, int(total or 0)),
            "byte_label": byte_label,
        })
    except Exception:
        pass


def _install_specs_with_resumable_cache(
    *,
    uv_exe: Path,
    venv_py: Path,
    specs: list,
    proj: Path,
    env: dict,
    stage_dl_title: str,
    stage_inst_title: str,
    index_url: str = "",
    extra_uv_args: list = None,
    on_log=None,
    on_progress=None,
    cancel_event=None,
) -> int:
    """先经 HTTP Range 断点续传预缓存全部 wheel（实时显示精确总字节与进度），再由 uv 从本地缓存解压安装。"""
    cache_dir = (proj / "runtime" / "wheel_cache").resolve()
    proxy = env.get("HTTPS_PROXY", "") or env.get("HTTP_PROXY", "") or _detect_proxy_url_safe()
    pref_res = {"wheels": [], "cache_dir": cache_dir, "total_bytes": 0}
    try:
        pref_res = prefetch_wheels_resumable(
            specs,
            cache_dir=cache_dir,
            index_url=index_url,
            proxy_url=proxy,
            stage_title=stage_dl_title,
            on_log=on_log,
            on_progress=on_progress,
            cancel_event=cancel_event,
        )
    except RuntimeError:
        raise
    except Exception as err:
        if on_log:
            on_log(f"  ↳ 预解析索引失败 ({err})，回退至 uv 直接拉取...\n")

    cached_whls = [str(p) for p in (pref_res.get("wheels") or [])]
    if cached_whls and on_log:
        on_log(
            f"[缓存安装] 已就绪 {len(cached_whls)} 个本地 wheel"
            f"（总计 {format_bytes_human(pref_res.get('total_bytes', 0))}，已命中缓存 {pref_res.get('skipped_count', 0)} 个），正在写入环境...\n"
        )

    _emit_stage_progress(
        on_progress,
        stage_inst_title,
        "正在将本地已下载的 wheel 解压写入隔离 venv...",
        byte_label="写入",
    )
    uv_cmd = [str(uv_exe), "pip", "install", "--python", str(venv_py), "--find-links", str(cache_dir), *specs]
    if extra_uv_args:
        uv_cmd.extend(extra_uv_args)

    venv_root = venv_py.parent.parent
    return _run_stream_cmd(
        uv_cmd,
        cwd=proj,
        env=env,
        on_log=on_log,
        cancel_event=cancel_event,
        watch_dirs=[venv_root],
        on_io_tick=lambda wb, tail: _emit_stage_progress(
            on_progress,
            stage_inst_title,
            tail or "正在解压并写入 site-packages...",
            wb,
            byte_label="写入",
        ),
    )


def _ensure_isolated_python_venv(
    *,
    uv_exe: Path,
    venv_dir: Path,
    proj: Path,
    env: dict,
    stage_prefix: str = "阶段 2/4",
    eng_label: str = "引擎",
    on_log=None,
    on_progress=None,
    cancel_event=None,
) -> Path:
    """共享 Stage 2 助手：安装独立 Python 3.12 并创建项目隔离 venv（带磁盘字节增量心跳）。"""
    uv_py_root = proj / "runtime" / "python"
    uv_py_root.mkdir(parents=True, exist_ok=True)
    env["UV_PYTHON_INSTALL_DIR"] = str(uv_py_root)
    env["UV_CACHE_DIR"] = str(proj / "runtime" / "uv_cache")
    venv_dir.parent.mkdir(parents=True, exist_ok=True)
    venv_py = venv_dir / "Scripts" / "python.exe"
    if not venv_py.is_file():
        if on_log:
            on_log(f"[{eng_label}环境] 正在通过 uv 部署独立 Python 3.12 隔离环境: {venv_dir}...\n")
        _emit_stage_progress(on_progress, f"{stage_prefix} · 正在部署 {eng_label} 独立 Python 3.12", str(venv_dir))
        rc_py = _run_stream_cmd(
            [str(uv_exe), "python", "install", "3.12"],
            cwd=proj,
            env=env,
            on_log=on_log,
            cancel_event=cancel_event,
            watch_dirs=[uv_py_root],
            on_io_tick=lambda wb, tail: _emit_stage_progress(
                on_progress,
                f"{stage_prefix} · 正在下载独立 Python 3.12",
                tail or "uv python install 3.12",
                wb,
            ),
        )
        if rc_py != 0:
            raise RuntimeError("uv 拉取 Python 3.12 失败")
        _emit_stage_progress(on_progress, f"{stage_prefix} · 正在创建 {eng_label} 独立 venv", str(venv_dir))
        rc_venv = _run_stream_cmd(
            [str(uv_exe), "venv", "--python", "3.12", str(venv_dir)],
            cwd=proj,
            env=env,
            on_log=on_log,
            cancel_event=cancel_event,
        )
        if rc_venv != 0:
            raise RuntimeError(f"创建 {eng_label} 独立 venv 失败: {venv_dir}")
    return venv_py


def _bootstrap_fizgig_isolated_runtime(
    *,
    proj: Path,
    env: dict,
    on_log=None,
    on_progress=None,
    cancel_event=None,
) -> dict:
    """在 runtime/engines/fizgig/venv 内构建完全隔离的 Fizgig 训练环境（支持 wheel_cache 精确进度与断点续传）。"""
    gpus = detect_local_gpus()
    nv_gpus = [g for g in gpus if g.get("kind") == "nvidia"]
    if not nv_gpus:
        raise RuntimeError("Fizgig 本地独立环境需要 NVIDIA CUDA 显卡；若本机仅核显，请选择纯云端轻量模式。")
    w = nv_gpus[0].get("recommended_wheel", "cu128")
    drv_cuda = nv_gpus[0].get("driver_cuda", "")
    if w == "driver_too_old" or (drv_cuda and _parse_ver_pair(drv_cuda) < (12, 8)):
        raise RuntimeError(
            f"当前 NVIDIA 驱动 CUDA {drv_cuda or '?'} 低于 Fizgig 官方推荐 cu128 所需的 12.8，请先更新显卡驱动后再执行安装。"
        )

    uv_exe = ensure_uv_binary(proj, proxy_url=env.get("HTTPS_PROXY", ""), on_log=on_log, on_progress=on_progress, cancel_event=cancel_event)
    venv_py = _ensure_isolated_python_venv(
        uv_exe=uv_exe,
        venv_dir=get_engine_venv_dir("fizgig", proj),
        proj=proj,
        env=env,
        stage_prefix="阶段 2/4",
        eng_label="Fizgig",
        on_log=on_log,
        on_progress=on_progress,
        cancel_event=cancel_event,
    )

    index_url = "https://download.pytorch.org/whl/cu128"
    if on_log:
        on_log(f"[Fizgig环境] 正在断点下载并安装 torch==2.10.0 & torchvision==0.25.0 ({index_url})...\n")
    rc_torch = _install_specs_with_resumable_cache(
        uv_exe=uv_exe,
        venv_py=venv_py,
        specs=["torch==2.10.0", "torchvision==0.25.0"],
        proj=proj,
        env=env,
        index_url=index_url,
        extra_uv_args=["--index-url", index_url],
        stage_dl_title="阶段 3/4 · 断点下载 PyTorch 2.10.0 (cu128)",
        stage_inst_title="阶段 3/4 · 正在从本地缓存解压安装 PyTorch 2.10.0",
        on_log=on_log,
        on_progress=on_progress,
        cancel_event=cancel_event,
    )
    if rc_torch != 0:
        raise RuntimeError(f"Fizgig PyTorch 2.10.0+cu128 安装失败（index={index_url}）")

    # 强制注入 DISABLE_CUDA=1，避免 hqq==0.2.8.post1 在 setup.py/egg_info 阶段尝试编译 CUDA kernel 失败
    fiz_env = dict(env)
    fiz_env["DISABLE_CUDA"] = "1"
    fiz_pkgs = [
        "transformers==4.57.6",
        "tokenizers==0.22.2",
        "diffusers==0.32.1",
        "accelerate==1.6.0",
        "safetensors==0.5.3",
        "bitsandbytes==0.48.2",
        "hqq==0.2.8.post1",
        "comfy-kitchen==0.2.31",
        "triton-windows>=3.5.1,<3.7",
        "voluptuous==0.15.2",
        "sentencepiece==0.2.1",
        "opencv-python==4.10.0.84",
        "numpy>=1.26.4,<3",
        "einops==0.7.0",
        "tensorboard==2.20.0",
        "nvidia-ml-py>=12.0",
        "huggingface-hub==0.34.3",
        "hf_xet>=1.0",
        "pillow>=10.0",
        "tqdm",
        "toml==0.10.2",
        "scipy",
        "pyyaml",
        "psutil>=5.9",
        "packaging",
        "fastapi",
        "uvicorn",
        "jinja2",
        "python-multipart",
        "kaggle",
    ]
    if on_log:
        on_log("[Fizgig环境] 正在断点预下载并安装锁版完整依赖矩阵 (DISABLE_CUDA=1, voluptuous/sentencepiece/opencv/triton<3.7/fastapi)...\n")
    rc_pkgs = _install_specs_with_resumable_cache(
        uv_exe=uv_exe,
        venv_py=venv_py,
        specs=fiz_pkgs,
        proj=proj,
        env=fiz_env,
        extra_uv_args=["torch==2.10.0", "--extra-index-url", index_url, "--index-strategy", "unsafe-best-match"],
        stage_dl_title="阶段 4/4 · 断点下载 Fizgig 核心依赖矩阵",
        stage_inst_title="阶段 4/4 · 正在从本地缓存安装 Fizgig 依赖矩阵",
        on_log=on_log,
        on_progress=on_progress,
        cancel_event=cancel_event,
    )
    if rc_pkgs != 0:
        raise RuntimeError("Fizgig 独立环境依赖安装失败")

    cleanup_runtime_install_caches(proj, on_log=on_log)
    return {"ok": True, "mode": "install_isolated", "engine_id": "fizgig", "train_python": str(venv_py), "wheel_tag": "cu128"}


def cleanup_runtime_install_caches(project_root: Path = PROJECT_ROOT, on_log=None) -> int:
    """独立环境全部安装成功后自动回收 runtime/wheel_cache 重复 .whl 包与 uv 临时残余（保留 uv hardlink archive）。"""
    proj = Path(project_root).resolve() if project_root else PROJECT_ROOT.resolve()
    freed_bytes = 0
    wheel_dir = proj / "runtime" / "wheel_cache"
    if wheel_dir.is_dir():
        for item in list(wheel_dir.iterdir()):
            try:
                if item.is_file():
                    freed_bytes += item.stat().st_size
                    item.unlink(missing_ok=True)
                elif item.is_dir():
                    shutil.rmtree(item, ignore_errors=True)
            except OSError:
                pass
        try:
            wheel_dir.rmdir()
        except OSError:
            pass

    uv_dir = proj / "runtime" / "uv_cache"
    if uv_dir.is_dir():
        for tmp_item in list(uv_dir.glob(".tmp*")):
            try:
                if tmp_item.is_dir():
                    for f in tmp_item.rglob("*"):
                        if f.is_file():
                            freed_bytes += f.stat().st_size
                    shutil.rmtree(tmp_item, ignore_errors=True)
                elif tmp_item.is_file():
                    freed_bytes += tmp_item.stat().st_size
                    tmp_item.unlink(missing_ok=True)
            except OSError:
                pass

    if freed_bytes > 0 and on_log:
        on_log(f"[空间回收] 已自动清理安装期临时 wheel 缓存，释放磁盘空间 {format_bytes_human(freed_bytes)}。\n")
    return freed_bytes


def _bootstrap_cloud_lightweight_venv(
    *,
    eng: str,
    target_python: str,
    proj: Path,
    overlay_dir: Path,
    env: dict,
    proxy: str,
    on_log=None,
    on_progress=None,
    cancel_event=None,
) -> dict:
    """云端轻量模式优先落在项目内专属隔离 venv（无需下载 3GB PyTorch，不回退污染宿主 Python）。"""
    uv_exe = ensure_uv_binary(proj, proxy_url=proxy, on_log=on_log, on_progress=on_progress, cancel_event=cancel_event)
    uv_py_root = proj / "runtime" / "python"
    uv_py_root.mkdir(parents=True, exist_ok=True)
    env["UV_PYTHON_INSTALL_DIR"] = str(uv_py_root)
    env["UV_CACHE_DIR"] = str(proj / "runtime" / "uv_cache")

    py = str(target_python or "").strip()
    if not is_project_isolated_python(py, proj, require_exists=True):
        venv_py = _ensure_isolated_python_venv(
            uv_exe=uv_exe,
            venv_dir=get_engine_venv_dir(eng, proj),
            proj=proj,
            env=env,
            stage_prefix="阶段 2/3",
            eng_label=f"轻量({eng})",
            on_log=on_log,
            on_progress=on_progress,
            cancel_event=cancel_event,
        )
        py = str(venv_py)

    if on_log:
        on_log("[轻量环境] 正在断点下载并补齐云端遥控最小依赖 (Pillow / kaggle / huggingface_hub)...\n")
    rc = _install_specs_with_resumable_cache(
        uv_exe=uv_exe,
        venv_py=Path(py),
        specs=["pillow>=9.4", "kaggle", "huggingface_hub>=0.23.0"],
        proj=proj,
        env=env,
        stage_dl_title="阶段 3/3 · 断点下载云端轻量依赖",
        stage_inst_title="阶段 3/3 · 正在从本地缓存安装云端轻量依赖",
        on_log=on_log,
        on_progress=on_progress,
        cancel_event=cancel_event,
    )
    if rc != 0:
        raise RuntimeError(f"轻量云端依赖安装失败（退出码 {rc}）")
    return {"ok": True, "mode": "cloud_lightweight", "engine_id": eng, "train_python": py, "overlay_dir": str(overlay_dir)}


def install_fizgig_web_deps(
    train_python: str,
    project_root: Path = PROJECT_ROOT,
    *,
    on_log=None,
    on_progress=None,
    cancel_event=None,
) -> dict:
    """为现有 Fizgig 独立环境一键断点下载并补装 Web 工作台所需依赖。"""
    proj = Path(project_root)
    py = str(train_python or "").strip()
    if not py or not Path(py).is_file():
        raise RuntimeError(f"未找到 Fizgig Python 解释器：{py}")
    proxy = _detect_proxy_url_safe()
    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    if proxy:
        env.setdefault("HTTP_PROXY", proxy)
        env.setdefault("HTTPS_PROXY", proxy)
    uv_exe = ensure_uv_binary(proj, proxy_url=proxy, on_log=on_log, on_progress=on_progress, cancel_event=cancel_event)
    pkgs = ["fastapi", "uvicorn", "jinja2", "python-multipart"]
    rc = _install_specs_with_resumable_cache(
        uv_exe=uv_exe,
        venv_py=Path(py),
        specs=pkgs,
        proj=proj,
        env=env,
        stage_dl_title="断点下载 Fizgig Web 工作台组件",
        stage_inst_title="正在安装 Fizgig Web 工作台组件",
        on_log=on_log,
        on_progress=on_progress,
        cancel_event=cancel_event,
    )
    if rc != 0:
        raise RuntimeError(f"Fizgig Web 依赖安装失败（退出码 {rc}）")
    return {"ok": True, "train_python": py}


def bootstrap_local_runtime(
    *,
    mode: str = "auto",
    target_python: str = "",
    trainer_dir: Path = None,
    project_root: Path = PROJECT_ROOT,
    engine_id: str = "kohaku",
    on_log=None,
    on_progress=None,
    cancel_event=None,
) -> dict:
    """
    分引擎运行环境自举器（全引擎统一独立隔离 venv，彻底停用外部整合包 overlay 叠包）：
    - kohaku 落盘于历史 ./venv 或 runtime/engines/kohaku/venv
    - fizgig 落盘于 runtime/engines/fizgig/venv
    """
    eng = normalize_engine_id(engine_id)
    proj = Path(project_root)
    overlay_dir = get_overlay_site_dir(proj, engine_id=eng)
    proxy = _detect_proxy_url_safe()
    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    if proxy:
        env.setdefault("HTTP_PROXY", proxy)
        env.setdefault("HTTPS_PROXY", proxy)

    if mode == "reuse_overlay":
        raise RuntimeError("所有训练引擎均已统一采用物理独立隔离 venv，已停用 overlay 叠包模式，请使用【一键安装独立环境】。")

    if eng == "fizgig":
        if mode == "cloud_lightweight":
            return _bootstrap_cloud_lightweight_venv(
                eng=eng,
                target_python=target_python,
                proj=proj,
                overlay_dir=overlay_dir,
                env=env,
                proxy=proxy,
                on_log=on_log,
                on_progress=on_progress,
                cancel_event=cancel_event,
            )
        return _bootstrap_fizgig_isolated_runtime(proj=proj, env=env, on_log=on_log, on_progress=on_progress, cancel_event=cancel_event)

    if mode == "cloud_lightweight":
        return _bootstrap_cloud_lightweight_venv(
            eng=eng,
            target_python=target_python,
            proj=proj,
            overlay_dir=overlay_dir,
            env=env,
            proxy=proxy,
            on_log=on_log,
            on_progress=on_progress,
            cancel_event=cancel_event,
        )

    # install_isolated：Kohaku 引擎专属独立 venv（./venv 历史兼容或 runtime/engines/kohaku/venv）
    uv_exe = ensure_uv_binary(proj, proxy_url=proxy, on_log=on_log, on_progress=on_progress, cancel_event=cancel_event)
    venv_py = _ensure_isolated_python_venv(
        uv_exe=uv_exe,
        venv_dir=get_engine_venv_dir("kohaku", proj),
        proj=proj,
        env=env,
        stage_prefix="阶段 2/4",
        eng_label="Kohaku",
        on_log=on_log,
        on_progress=on_progress,
        cancel_event=cancel_event,
    )

    gpus = detect_local_gpus()
    nv_gpus = [g for g in gpus if g.get("kind") == "nvidia"]
    xpu_gpus = [g for g in gpus if g.get("kind") == "xpu"]
    wheel_tag = "cpu"
    torch_spec = "torch>=2.13,<2.15"
    if nv_gpus:
        w = nv_gpus[0].get("recommended_wheel", "cu128")
        if w == "driver_too_old":
            raise RuntimeError(
                f"当前 NVIDIA 驱动支持 CUDA {nv_gpus[0].get('driver_cuda')} < 12.6，请先更新显卡驱动后再执行安装。"
            )
        wheel_tag = w
    elif xpu_gpus:
        wheel_tag = "xpu"
    else:
        return bootstrap_local_runtime(
            mode="cloud_lightweight",
            target_python=str(venv_py),
            trainer_dir=trainer_dir,
            project_root=proj,
            engine_id=eng,
            on_log=on_log,
            on_progress=on_progress,
            cancel_event=cancel_event,
        )

    index_url = f"https://download.pytorch.org/whl/{wheel_tag}"
    if on_log:
        on_log(f"[Kohaku环境] 已匹配加速轮子源: {index_url}，正在断点下载并安装 PyTorch 与引擎依赖...\n")
    rc_torch = _install_specs_with_resumable_cache(
        uv_exe=uv_exe,
        venv_py=venv_py,
        specs=[torch_spec, "torchvision"],
        proj=proj,
        env=env,
        index_url=index_url,
        extra_uv_args=["--index-url", index_url],
        stage_dl_title=f"阶段 3/4 · 断点下载 PyTorch ({wheel_tag})",
        stage_inst_title=f"阶段 3/4 · 正在从本地缓存解压安装 PyTorch ({wheel_tag})",
        on_log=on_log,
        on_progress=on_progress,
        cancel_event=cancel_event,
    )
    if rc_torch != 0:
        raise RuntimeError(f"PyTorch 安装失败（index={index_url}）")

    extra_pkgs = list(TRAINER_REQUIRED_PACKAGES)
    extra_pkgs[extra_pkgs.index("kohakuvault")] = "kohakuvault>=1.1"
    extra_pkgs[extra_pkgs.index("lycoris-lora")] = "lycoris-lora>=4.1.3"
    extra_pkgs[extra_pkgs.index("diffusers")] = "diffusers>=0.38"
    extra_pkgs[extra_pkgs.index("transformers")] = "transformers>=5.3"
    extra_pkgs[extra_pkgs.index("pillow")] = "pillow>=9.4"
    if nv_gpus:
        extra_pkgs.extend(["tilelang>=0.1.15", "triton-windows>=3.7,<3.9", "bitsandbytes"])
    extra_pkgs.extend(["kaggle", "huggingface_hub>=0.23.0"])

    rc_pkgs = _install_specs_with_resumable_cache(
        uv_exe=uv_exe,
        venv_py=venv_py,
        specs=extra_pkgs,
        proj=proj,
        env=env,
        extra_uv_args=[torch_spec, "--extra-index-url", index_url, "--index-strategy", "unsafe-best-match"],
        stage_dl_title="阶段 4/4 · 断点下载 Kohaku 核心训练依赖与算子",
        stage_inst_title="阶段 4/4 · 正在从本地缓存安装 Kohaku 核心依赖与算子",
        on_log=on_log,
        on_progress=on_progress,
        cancel_event=cancel_event,
    )
    if rc_pkgs != 0:
        raise RuntimeError("Kohaku 独立环境训练依赖安装失败")

    if trainer_dir is not None and (Path(trainer_dir) / "pyproject.toml").is_file():
        ensure_kohakumoss_editable_metadata(str(venv_py), Path(trainer_dir), proj, on_log=on_log)

    cleanup_runtime_install_caches(proj, on_log=on_log)
    return {"ok": True, "mode": "install_isolated", "engine_id": "kohaku", "train_python": str(venv_py), "wheel_tag": wheel_tag}


def detect_missing_engine_runtime(
    report: dict,
    train_python: str = "",
    engine_id: str = "kohaku",
    project_root: Path = PROJECT_ROOT,
) -> dict:
    """判断指定引擎是否缺失项目内独立 Python venv 或 Python 依赖包（区分系统级 MSVC/CUDA 工具链）。"""
    rep = report if isinstance(report, dict) else {}
    eng = normalize_engine_id(engine_id)
    proj = Path(project_root).resolve() if project_root else PROJECT_ROOT.resolve()
    venv_missing = bool(rep.get("venv_missing")) or (
        not is_project_isolated_python(str(train_python or "").strip(), proj, require_exists=True)
    )

    sys_only_markers = ("msvc", "windows sdk", "nvcc", "cuda toolkit", "compile@cpu")
    py_markers = ("torch", "缺少依赖包", "importerror", "no module", "导入", "tilelang", "triton", "transformers")
    missing_py_deps = []
    for item in rep.get("missing") or []:
        if not isinstance(item, dict):
            continue
        what = str(item.get("what", "")).strip()
        low = what.lower()
        if any(m in low for m in sys_only_markers) and not any(pm in low for pm in ("tilelang", "triton")):
            continue
        if any(pm in low for pm in py_markers) or "install" in str(item.get("fix", "")).lower():
            if not any(m in low for m in ("msvc", "windows sdk", "nvcc", "cuda toolkit")):
                missing_py_deps.append(what)

    return {
        "needs_runtime_install": bool(venv_missing or missing_py_deps),
        "venv_missing": bool(venv_missing),
        "missing_py_deps": missing_py_deps,
        "engine_id": eng,
    }


def probe_host_system_toolchains(torch_cuda: str = "") -> dict:
    """快速纯文件系统/PATH 探测宿主机 MSVC C++ / Windows 11 SDK / CUDA Toolkit（零子进程阻塞，兼容独立安装弹窗）。"""
    if os.name != "nt":
        return {
            "needs_any": False,
            "needs_msvc": False,
            "needs_win_sdk": False,
            "needs_cuda_toolkit": False,
            "has_msvc": True,
            "has_win_sdk": True,
            "has_cuda_toolkit": True,
            "torch_cuda": str(torch_cuda or "").strip(),
        }

    # 1. MSVC cl.exe（PATH 或常见 VS 2019/2022 安装目录）
    has_msvc = bool(shutil.which("cl") or shutil.which("cl.exe"))
    if not has_msvc:
        pf_candidates = [os.environ.get("ProgramFiles", r"C:\Program Files"), os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")]
        for pf in pf_candidates:
            if not pf:
                continue
            for yr in ("2022", "2019", "18"):
                for ed in ("BuildTools", "Community", "Professional", "Enterprise"):
                    msvc_base = Path(pf) / "Microsoft Visual Studio" / yr / ed / "VC" / "Tools" / "MSVC"
                    if msvc_base.is_dir():
                        try:
                            if any((sub / "bin" / "Hostx64" / "x64" / "cl.exe").is_file() for sub in msvc_base.iterdir() if sub.is_dir()):
                                has_msvc = True
                                break
                        except OSError:
                            pass
                if has_msvc:
                    break
            if has_msvc:
                break

    # 2. Windows 10/11 SDK ucrt 头文件
    has_sdk = False
    pf86 = os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")
    kits_inc = Path(pf86) / "Windows Kits" / "10" / "Include"
    if kits_inc.is_dir():
        try:
            has_sdk = any((sub / "ucrt").is_dir() for sub in kits_inc.iterdir() if sub.is_dir())
        except OSError:
            has_sdk = False

    # 3. NVIDIA CUDA Toolkit nvcc.exe
    has_cuda = bool(shutil.which("nvcc") or shutil.which("nvcc.exe"))
    if not has_cuda:
        cuda_env = str(os.environ.get("CUDA_PATH") or "").strip()
        if cuda_env and (Path(cuda_env) / "bin" / "nvcc.exe").is_file():
            has_cuda = True
    if not has_cuda:
        cuda_root = Path(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA")
        if cuda_root.is_dir():
            try:
                has_cuda = any((sub / "bin" / "nvcc.exe").is_file() for sub in cuda_root.iterdir() if sub.is_dir())
            except OSError:
                has_cuda = False

    needs_msvc = not has_msvc
    needs_sdk = not has_sdk
    needs_cuda = not has_cuda
    return {
        "needs_any": bool(needs_msvc or needs_sdk or needs_cuda),
        "needs_msvc": bool(needs_msvc),
        "needs_win_sdk": bool(needs_sdk),
        "needs_cuda_toolkit": bool(needs_cuda),
        "has_msvc": bool(has_msvc),
        "has_win_sdk": bool(has_sdk),
        "has_cuda_toolkit": bool(has_cuda),
        "torch_cuda": str(torch_cuda or "").strip(),
    }


def detect_missing_system_toolchains(report: dict) -> dict:
    """分析硬件诊断报告，判断是否缺失需要系统管理员补装的 MSVC / Windows 11 SDK / CUDA Toolkit。"""
    rep = report if isinstance(report, dict) else {}
    miss_items = rep.get("missing") or []
    blob = "\n".join(str(item.get("what", "")).lower() for item in miss_items if isinstance(item, dict))

    msvc_info = rep.get("msvc") if isinstance(rep.get("msvc"), dict) else {}
    needs_msvc = ("msvc" in blob) or ("compile@cpu" in blob) or (msvc_info.get("needed") is True and not msvc_info.get("cl_on_path") and not msvc_info.get("vswhere_sees_vs"))
    needs_win_sdk = "windows sdk" in blob
    needs_cuda = ("nvcc" in blob) or ("cuda toolkit" in blob)
    torch_cuda = str(rep.get("torch_cuda") or "").strip()
    return {
        "needs_any": bool(needs_msvc or needs_win_sdk or needs_cuda),
        "needs_msvc": bool(needs_msvc),
        "needs_win_sdk": bool(needs_win_sdk),
        "needs_cuda_toolkit": bool(needs_cuda),
        "torch_cuda": torch_cuda,
    }


def generate_toolchain_install_script(
    missing_info: dict,
    project_root: Path = PROJECT_ROOT,
) -> Path:
    """生成三段独立闭环的提权补装脚本（MSVC / 独立 Windows 11 SDK / CUDA Toolkit），一次装齐绝不跳过组件。"""
    proj = Path(project_root).resolve() if project_root else PROJECT_ROOT.resolve()
    ws_dir = proj / "workspace"
    ws_dir.mkdir(parents=True, exist_ok=True)
    script_path = ws_dir / "_install_system_toolchains.ps1"

    info = missing_info if isinstance(missing_info, dict) else {}
    need_msvc = bool(info.get("needs_msvc"))
    need_sdk = bool(info.get("needs_win_sdk") or info.get("needs_msvc"))
    need_cuda = bool(info.get("needs_cuda_toolkit"))
    torch_cuda = str(info.get("torch_cuda") or "").strip()

    lines = [
        "$ErrorActionPreference = 'Continue'",
        "[Console]::OutputEncoding = [System.Text.Encoding]::UTF8",
        "Write-Host '================================================================' -ForegroundColor Cyan",
        "Write-Host 'Lohnaz Trainer - System Compiler Toolchain Auto Installer' -ForegroundColor Cyan",
        "Write-Host '================================================================' -ForegroundColor Cyan",
        "if (-not (Get-Command winget -ErrorAction SilentlyContinue)) {",
        "  Write-Host '[ERROR] winget not found. Please install App Installer from Microsoft Store.' -ForegroundColor Red",
        "  Read-Host 'Press Enter to close'",
        "  exit 1",
        "}",
    ]
    if need_msvc:
        lines.extend([
            "Write-Host ''",
            "Write-Host '[Step 1] Installing Visual Studio 2022 Build Tools (MSVC C++ VCTools)...' -ForegroundColor Yellow",
            "$vsSetup = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\\Installer\\setup.exe'",
            "$vsWhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\\Installer\\vswhere.exe'",
            "$vsPath = ''",
            "if (Test-Path $vsWhere) {",
            "  $vsPath = (& $vsWhere -latest -products * -property installationPath 2>$null | Select-Object -First 1)",
            "  if ($vsPath) { $vsPath = $vsPath.Trim() }",
            "}",
            "if ($vsPath -and (Test-Path $vsSetup)) {",
            "  Write-Host \"Detected existing VS installation: $vsPath (modifying to ensure VCTools)...\" -ForegroundColor Green",
            "  & $vsSetup modify --installPath \"$vsPath\" --passive --wait --norestart --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended",
            "  if ($LASTEXITCODE -ne 0 -and $LASTEXITCODE -ne 3010) { Write-Host \"[WARN] VS Installer modify exited with code $LASTEXITCODE\" -ForegroundColor Yellow }",
            "} else {",
            "  & winget install --id Microsoft.VisualStudio.2022.BuildTools --source winget --accept-package-agreements --accept-source-agreements --override \"--passive --wait --norestart --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended\"",
            "  if ($LASTEXITCODE -ne 0) { Write-Host \"[WARN] VS Build Tools exited with code $LASTEXITCODE\" -ForegroundColor Yellow }",
            "}",
        ])
    if need_sdk:
        lines.extend([
            "Write-Host ''",
            "Write-Host '[Step 2] Installing standalone Windows 11 SDK (Microsoft.WindowsSDK.10.0.22621)...' -ForegroundColor Yellow",
            "$sdkIncDir = Join-Path ${env:ProgramFiles(x86)} 'Windows Kits\\10\\Include'",
            "$hasSdkHeaders = (Test-Path $sdkIncDir) -and (@(Get-ChildItem $sdkIncDir -Directory -ErrorAction SilentlyContinue).Count -gt 0)",
            "if ($hasSdkHeaders) {",
            "  Write-Host '[OK] Windows SDK Include directory already exists, skipping.' -ForegroundColor Green",
            "} else {",
            "  & winget install --id Microsoft.WindowsSDK.10.0.22621 --source winget --accept-package-agreements --accept-source-agreements",
            "  if ($LASTEXITCODE -ne 0 -and $LASTEXITCODE -ne 3010) { Write-Host \"[WARN] Windows SDK exited with code $LASTEXITCODE\" -ForegroundColor Yellow }",
            "}",
        ])
    if need_cuda:
        lines.extend([
            "Write-Host ''",
            f"Write-Host '[Step 3] Installing NVIDIA CUDA Toolkit (target: {torch_cuda or 'latest'})...' -ForegroundColor Yellow",
        ])
        if torch_cuda:
            lines.extend([
                "$cudaOk = $false",
                "$verOut = (& winget show --id Nvidia.CUDA --source winget --versions 2>$null | Out-String)",
                f"$matched = ($verOut -split \"`r?`n\" | ForEach-Object {{ $_.Trim() }} | Where-Object {{ $_ -like '{torch_cuda}*' }} | Select-Object -First 1)",
                "if ($matched) {",
                "  Write-Host \"Matched CUDA version: $matched\" -ForegroundColor Green",
                "  & winget install --id Nvidia.CUDA --source winget --version $matched --accept-package-agreements --accept-source-agreements",
                "  if ($LASTEXITCODE -eq 0) { $cudaOk = $true }",
                "}",
                "if (-not $cudaOk) {",
                "  Write-Host 'Fallback: installing Nvidia.CUDA latest release...' -ForegroundColor Yellow",
                "  & winget install --id Nvidia.CUDA --source winget --accept-package-agreements --accept-source-agreements",
                "}",
            ])
        else:
            lines.append("& winget install --id Nvidia.CUDA --source winget --accept-package-agreements --accept-source-agreements")

    lines.extend([
        "Write-Host ''",
        "Write-Host '[Check] Verifying system compiler components...' -ForegroundColor Cyan",
        "$chkVsWhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\\Installer\\vswhere.exe'",
        "if (Test-Path $chkVsWhere) { $p = (& $chkVsWhere -latest -products * -property installationPath 2>$null | Select-Object -First 1); if ($p) { Write-Host \"  [OK] VS Build Tools: $p\" -ForegroundColor Green } }",
        "$chkSdkInc = Join-Path ${env:ProgramFiles(x86)} 'Windows Kits\\10\\Include'",
        "$sdkVers = @(Get-ChildItem $chkSdkInc -Directory -ErrorAction SilentlyContinue | Select-Object -ExpandProperty Name)",
        "if ($sdkVers.Count -gt 0) { Write-Host (\"  [OK] Windows SDK Include: \" + ($sdkVers -join ', ')) -ForegroundColor Green } else { Write-Host '  [WARN] Windows Kits Include still missing!' -ForegroundColor Yellow }",
        "if (Get-Command nvcc -ErrorAction SilentlyContinue) { nvcc --version } else {",
        "  $nvccExe = Get-ChildItem 'C:\\Program Files\\NVIDIA GPU Computing Toolkit\\CUDA\\*\\bin\\nvcc.exe' -ErrorAction SilentlyContinue | Select-Object -First 1",
        "  if ($nvccExe) { Write-Host \"  [OK] CUDA nvcc: $($nvccExe.FullName)\" -ForegroundColor Green }",
        "}",
        "Write-Host ''",
        "Write-Host 'Done! Please restart Lohnaz Trainer and re-run Hardware Doctor to verify.' -ForegroundColor Green",
        "Read-Host 'Press Enter to close this window'",
    ])
    script_path.write_text("\r\n".join(lines) + "\r\n", encoding="utf-8-sig")
    return script_path


def launch_elevated_toolchain_installer(
    missing_info: dict,
    project_root: Path = PROJECT_ROOT,
) -> dict:
    """生成系统编译工具链补装脚本并触发 Windows UAC 提权执行。"""
    if os.name != "nt":
        return {"ok": False, "error": "一键提权安装仅支持 Windows；Linux/macOS 请使用系统包管理器安装 gcc/cuda-toolkit。"}
    script_path = generate_toolchain_install_script(missing_info, project_root=project_root)
    params = f'-NoProfile -ExecutionPolicy Bypass -File "{script_path}"'
    try:
        rc = ctypes.windll.shell32.ShellExecuteW(None, "runas", "powershell.exe", params, str(project_root), 1)
        if int(rc) <= 32:
            return {"ok": False, "error": f"未能拉起管理员安装窗口（ShellExecuteW 返回 {rc}，可能取消了 UAC 授权）。", "script_path": str(script_path)}
        return {"ok": True, "script_path": str(script_path)}
    except Exception as err:
        return {"ok": False, "error": str(err), "script_path": str(script_path)}
