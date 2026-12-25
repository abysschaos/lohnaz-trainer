"""Self-contained single-file Kaggle cloud runner for Fizgig (Anima 2B & Krea 2 12.9B).

Supports dual-T4 Training Share & parallel caching, single-GPU fallback,
4-source dataset retrieval (Kaggle / HF / R2 / external ZIP), hot/cold storage
separation under /tmp/fizgig_cloud, and disk-aware Krea 2 staged fetching.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile

# GUI injection anchor (must remain exactly this literal for core/kaggle_bridge.py)
CLOUD_GUI_CONFIG_JSON = None

FIZGIG_REPO = "shootthesound/Fizgig"
FIZGIG_DEFAULT_REF = "v8.9.6"

ANIMA_HELPER_REPO = "circlestone-labs/Anima-Base-v1.0-Diffusers"
ANIMA_HELPER_FILES = (
    "t5_tokenizer/tokenizer.json",
    "t5_tokenizer/tokenizer_config.json",
    "tokenizer/chat_template.jinja",
    "tokenizer/tokenizer.json",
    "tokenizer/tokenizer_config.json",
)
_ANIMA_PATCH_MARKER = "# LOHNaz_ANIMA_HELPER_FALLBACK_PATCH_V1"

MODEL_SPECS = {
    "anima": {
        "dit": ("circlestone-labs/Anima", "split_files/diffusion_models/anima-base-v1.0.safetensors", "anima-base-v1.0.safetensors"),
        "te": ("circlestone-labs/Anima", "split_files/text_encoders/qwen_3_06b_base.safetensors", "qwen_3_06b_base.safetensors"),
        "vae": ("Comfy-Org/Krea-2", "vae/qwen_image_vae.safetensors", "qwen_image_vae.safetensors"),
    },
    "krea2": {
        "dit": ("Comfy-Org/Krea-2", "diffusion_models/krea2_raw_bf16.safetensors", "krea2_raw_bf16.safetensors"),
        "te": ("Comfy-Org/Krea-2", "text_encoders/qwen3vl_4b_fp8_scaled.safetensors", "qwen3vl_4b_fp8_scaled.safetensors"),
        "vae": ("Comfy-Org/Krea-2", "vae/qwen_image_vae.safetensors", "qwen_image_vae.safetensors"),
    },
}

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


def _load_app_version() -> str:
    try:
        vf = Path(__file__).resolve().parent / "VERSION"
        if vf.is_file():
            val = vf.read_text(encoding="utf-8", errors="ignore").strip()
            if val:
                return val
    except Exception:
        pass
    return "2.0.0"


APP_VERSION = _load_app_version()


def print_banner(title: str) -> None:
    print("=" * 78, flush=True)
    print(f">>> {title}", flush=True)
    print("=" * 78, flush=True)


def safe_slug(name: str, fallback: str = "fizgig_lora") -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_-]", "_", str(name or "").strip()).strip("_")
    return cleaned or fallback


def filter_safe_urls(raw_url: str) -> list:
    parts = [p.strip() for p in str(raw_url or "").split("|") if p.strip()]
    return [u for u in parts if not re.match(r"^https?://(?:www\.)?x0\.at(?:/|$)", u, re.IGNORECASE)]


def load_injected_config() -> dict:
    if CLOUD_GUI_CONFIG_JSON is None:
        return {}
    if isinstance(CLOUD_GUI_CONFIG_JSON, dict):
        return dict(CLOUD_GUI_CONFIG_JSON)
    if isinstance(CLOUD_GUI_CONFIG_JSON, str) and CLOUD_GUI_CONFIG_JSON.strip():
        data = json.loads(CLOUD_GUI_CONFIG_JSON)
        return dict(data) if isinstance(data, dict) else {}
    return {}


def _default_hot_root() -> Path:
    if Path("/tmp").is_dir() and os.name != "nt":
        return Path("/tmp/fizgig_cloud")
    return Path.cwd() / "workspace" / "fizgig_cloud_tmp"


def _default_cold_root() -> Path:
    if Path("/kaggle/working").is_dir() and os.name != "nt":
        return Path("/kaggle/working/output")
    return Path.cwd() / "workspace" / "fizgig_cloud_out"


def _get_hf_token(cfg: dict) -> str:
    tok = str(cfg.get("hf_token") or os.environ.get("HF_TOKEN") or "").strip()
    if tok:
        return tok
    try:
        from kaggle_secrets import UserSecretsClient
        val = UserSecretsClient().get_secret("HF_TOKEN")
        if val:
            return str(val).strip()
    except Exception:
        pass
    return ""


def _free_space_gib(path: Path) -> float:
    target = Path(path)
    while not target.exists() and target.parent != target:
        target = target.parent
    try:
        usage = shutil.disk_usage(str(target))
        return float(usage.free) / (1024.0 ** 3)
    except OSError:
        return 0.0


def apply_fizgig_compatibility_patches(trainer_dir: Path) -> dict:
    """Embedded idempotent patch fixing FIZGIG_ANIMA_HELPER_DIR KeyError in anima/driver.py."""
    tdir = Path(trainer_dir).resolve()
    patched = []
    skipped = []
    anima_driver = tdir / "src" / "fizgig" / "anima" / "driver.py"
    if anima_driver.is_file():
        src = anima_driver.read_text(encoding="utf-8", errors="ignore")
        if _ANIMA_PATCH_MARKER in src:
            skipped.append("anima/driver.py")
        elif 'os.environ["FIZGIG_ANIMA_HELPER_DIR"]' in src:
            helper_block = (
                f"{_ANIMA_PATCH_MARKER}\n"
                "def _resolve_anima_helper_dir():\n"
                "    env_dir = os.environ.get('FIZGIG_ANIMA_HELPER_DIR', '').strip()\n"
                "    if env_dir and os.path.isdir(env_dir):\n"
                "        return env_dir\n"
                "    local_root = os.environ.get('FIZGIG_LOCAL_HELPERS', '').strip()\n"
                "    if local_root:\n"
                "        cand = os.path.join(local_root, 'anima_diffusers')\n"
                "        if os.path.isdir(os.path.join(cand, 'tokenizer')) and os.path.isfile(os.path.join(cand, 't5_tokenizer', 'tokenizer.json')):\n"
                "            return cand\n"
                "    try:\n"
                "        from huggingface_hub import snapshot_download\n"
                "        return snapshot_download(HELPER, allow_patterns=['tokenizer/*', 't5_tokenizer/*'])\n"
                "    except Exception as _exc:\n"
                "        raise RuntimeError(f'Missing FIZGIG_ANIMA_HELPER_DIR and failed to fetch {HELPER}: {_exc}') from _exc\n"
                "\n\n"
            )
            anchor = "class _TextEncoder:"
            if anchor in src:
                updated = src.replace(anchor, helper_block + anchor, 1)
                updated = updated.replace(
                    'os.environ["FIZGIG_ANIMA_HELPER_DIR"], subfolder="tokenizer", local_files_only=True',
                    '_resolve_anima_helper_dir(), subfolder="tokenizer", local_files_only=True',
                )
                updated = updated.replace(
                    'os.path.join(os.environ["FIZGIG_ANIMA_HELPER_DIR"], "t5_tokenizer", "tokenizer.json")',
                    'os.path.join(_resolve_anima_helper_dir(), "t5_tokenizer", "tokenizer.json")',
                )
                if updated != src:
                    anima_driver.write_text(updated, encoding="utf-8")
                    patched.append("anima/driver.py")
            else:
                skipped.append("anima/driver.py")
        else:
            skipped.append("anima/driver.py")
    return {"ok": True, "patched": patched, "skipped": skipped}


def _download_http_file(url: str, dest: Path, headers: dict = None, timeout: int = 60, chunk_size: int = 1024 * 1024) -> Path:
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    req_hdrs = {"User-Agent": f"Lohnaz-Trainer-Cloud/{APP_VERSION}", "Accept-Encoding": "identity"}
    if headers:
        req_hdrs.update(headers)
    existing = part.stat().st_size if part.is_file() else 0
    if existing > 0:
        req_hdrs["Range"] = f"bytes={existing}-"
    req = urllib.request.Request(url, headers=req_hdrs)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        status = getattr(resp, "status", 200)
        mode = "ab" if (status == 206 and existing > 0) else "wb"
        with open(part, mode) as out_f:
            while True:
                buf = resp.read(chunk_size)
                if not buf:
                    break
                out_f.write(buf)
    os.replace(str(part), str(dest))
    return dest


def _hf_download_with_xet_fallback(repo_id: str, filename: str, local_dir: Path, *, repo_type: str = "model", token: str = "") -> Path:
    """Download from HF Hub using Xet acceleration when healthy, auto-falling back to HF_HUB_DISABLE_XET=1 on 429/CAS errors."""
    local_dir = Path(local_dir)
    local_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
    from huggingface_hub import hf_hub_download

    last_err = None
    for disable_xet in (False, True):
        if disable_xet:
            os.environ["HF_HUB_DISABLE_XET"] = "1"
            print(f"[HF] Switching to HTTP fallback (HF_HUB_DISABLE_XET=1) for {repo_id}/{filename}...", flush=True)
        try:
            got = hf_hub_download(
                repo_id=repo_id,
                filename=filename,
                repo_type=repo_type,
                local_dir=str(local_dir),
                token=token or None,
            )
            return Path(got)
        except Exception as exc:
            last_err = exc
            msg = str(exc).lower()
            if not disable_xet and any(k in msg for k in ("429", "cas", "xet", "rate limit", "too many requests")):
                continue
            if not disable_xet:
                continue
            break
    raise RuntimeError(f"HF download failed ({repo_id}/{filename}): {last_err}")


def fetch_fizgig_repo(trainer_dir: Path, ref: str = FIZGIG_DEFAULT_REF) -> Path:
    tdir = Path(trainer_dir)
    if (tdir / "src" / "fizgig" / "families" / "train.py").is_file():
        apply_fizgig_compatibility_patches(tdir)
        return tdir
    tdir.parent.mkdir(parents=True, exist_ok=True)
    if tdir.exists():
        shutil.rmtree(tdir, ignore_errors=True)

    zip_path = tdir.parent / f"fizgig-{ref}.zip"
    zip_url = f"https://github.com/{FIZGIG_REPO}/archive/refs/tags/{ref}.zip"
    try:
        print(f"[Fizgig] Fetching tag archive {zip_url}...", flush=True)
        _download_http_file(zip_url, zip_path, timeout=90)
        ext_tmp = tdir.parent / "_fizgig_ext"
        shutil.rmtree(ext_tmp, ignore_errors=True)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(ext_tmp)
        roots = [p for p in ext_tmp.iterdir() if p.is_dir()]
        picked = roots[0] if len(roots) == 1 else ext_tmp
        shutil.move(str(picked), str(tdir))
        shutil.rmtree(ext_tmp, ignore_errors=True)
        zip_path.unlink(missing_ok=True)
    except Exception as exc:
        print(f"[Fizgig] Tag ZIP failed ({exc}), falling back to git clone...", flush=True)
        rc = subprocess.run(
            ["git", "clone", "--depth", "1", "--branch", ref, f"https://github.com/{FIZGIG_REPO}.git", str(tdir)],
            check=False,
        ).returncode
        if rc != 0:
            raise RuntimeError(f"Failed to fetch Fizgig ({ref}) via ZIP and git clone.")

    if not (tdir / "src" / "fizgig" / "families" / "train.py").is_file():
        raise RuntimeError(f"Fizgig archive extracted but train.py missing under {tdir}")
    apply_fizgig_compatibility_patches(tdir)
    return tdir


def install_cloud_dependencies(trainer_dir: Path) -> None:
    """Install Fizgig runtime dependencies while pinning and preserving Kaggle container PyTorch."""
    print_banner("Step 1 · Bootstrap Fizgig Cloud Dependencies (Preserving Container PyTorch)")
    constraint_lines = []
    try:
        import torch as _t
        t_ver = str(_t.__version__ or "").split("+")[0].strip()
        if t_ver:
            constraint_lines.append(f"torch=={t_ver}")
        print(f"[Deps] Detected container PyTorch {_t.__version__} (cuda={_t.cuda.is_available()}, device_count={_t.cuda.device_count()})", flush=True)
    except Exception as exc:
        print(f"[Deps] WARN: failed to inspect container torch: {exc}", flush=True)

    c_file = Path(trainer_dir).parent / "_torch_constraints.txt"
    c_file.parent.mkdir(parents=True, exist_ok=True)
    c_args = []
    if constraint_lines:
        c_file.write_text("\n".join(constraint_lines) + "\n", encoding="utf-8")
        c_args = ["-c", str(c_file)]

    pkgs = [
        "toml",
        "voluptuous>=0.15",
        "accelerate>=1.0",
        "safetensors>=0.5.0",
        "transformers>=4.57.6,<5.0",
        "tokenizers>=0.22.0,<0.23",
        "diffusers>=0.32.1",
        "einops",
        "huggingface-hub>=0.34.0,<1.0",
        "hf_xet",
        "pillow",
        "tqdm",
        "bitsandbytes>=0.46.0",
        "opencv-python-headless",
        "psutil>=5.9",
        "pyyaml",
        "packaging",
        "sentencepiece",
        "ftfy",
        "regex",
        "scipy",
        "comfy-kitchen",
    ]
    rc = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-input"] + c_args + pkgs, check=False).returncode
    if rc != 0:
        print(f"[Deps] WARN: primary pip install exited with rc={rc}; retrying core essentials...", flush=True)
        core_pkgs = [
            "toml", "voluptuous>=0.15", "accelerate>=1.0", "safetensors>=0.5.0",
            "transformers>=4.57.6,<5.0", "diffusers>=0.32.1", "einops",
            "huggingface-hub>=0.34.0,<1.0", "bitsandbytes>=0.46.0",
            "opencv-python-headless", "psutil>=5.9", "sentencepiece",
        ]
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-input"] + c_args + core_pkgs, check=False)

    # hqq==0.2.8.post1 with DISABLE_CUDA=1 avoids compiling CUDA extensions on mismatched container toolchains
    env_hqq = os.environ.copy()
    env_hqq["DISABLE_CUDA"] = "1"
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "--no-input", "--no-build-isolation", "--no-deps", "hqq==0.2.8.post1"],
        env=env_hqq,
        check=False,
    )
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-input", "termcolor"], check=False)

    # Fail-fast verification of critical runtime modules
    missing = []
    versions = {}
    for mod in ("torch", "transformers", "safetensors", "voluptuous", "toml", "cv2", "psutil", "bitsandbytes"):
        try:
            m = __import__(mod)
            versions[mod] = str(getattr(m, "__version__", "ok"))
        except Exception as err:
            missing.append(f"{mod} ({err})")
    if missing:
        raise RuntimeError(f"Critical Fizgig cloud dependencies missing after bootstrap: {', '.join(missing)}")
    ram_txt = ""
    try:
        import psutil
        vm = psutil.virtual_memory()
        ram_txt = f" | RAM free={vm.available / (1024**3):.1f}/{vm.total / (1024**3):.1f} GiB"
    except Exception:
        pass
    print(f"[Deps] Verified: {json.dumps(versions)}{ram_txt}", flush=True)


def plan_cloud_vram_safeguards(cfg: dict, gpus: list) -> tuple:
    """Apply T4 (sm75) and VRAM-aware safeguards for Fizgig cloud training."""
    out = dict(cfg or {})
    env_patch = {}
    notes = []
    vram_vals = [float(g.get("total_gb", 0) or 0) for g in (gpus or []) if float(g.get("total_gb", 0) or 0) > 0]
    sm_vals = [int(g.get("sm", 0) or 0) for g in (gpus or []) if int(g.get("sm", 0) or 0) > 0]
    min_vram = min(vram_vals) if vram_vals else 0.0
    min_sm = min(sm_vals) if sm_vals else 0

    if 0 < min_sm < 80 and out.get("compile_mode", "auto") == "auto":
        out["compile_mode"] = "off"
        notes.append(f"Detected sm{min_sm} (< sm80): compile_mode forced to off.")
    if 0 < min_vram < 20.0:
        env_patch["FIZGIG_PREVIEW_LOWMEM"] = "1"
        notes.append(f"VRAM {min_vram:.1f} GB < 20 GB: enabled FIZGIG_PREVIEW_LOWMEM=1.")
    if 0 < min_vram <= 8.5 and int(out.get("sample_every", 0) or 0) > 0:
        out["sample_every"] = 0
        notes.append("VRAM <= 8.5 GB: disabled periodic sampling.")

    if out.get("family") == "krea2" and min_vram > 0:
        prec = str(out.get("precision", "nf4") or "nf4").lower()
        res = int(out.get("resolution", 896) or 896)
        if min_vram <= 16.5:
            if res <= 768 and prec == "bf16":
                out["precision"] = "nf4"
                notes.append(f"Krea 2 on {min_vram:.1f} GB ({res}px): downgraded bf16 -> nf4.")
            elif res > 768 and prec in ("bf16", "nf4"):
                out["precision"] = "int8"
                out["blocks_swap"] = -1
                out["optimizer"] = "adamw8bit"
                notes.append(f"Krea 2 on {min_vram:.1f} GB ({res}px): switched {prec} -> int8 + blocks_to_swap=-1 + adamw8bit.")
            elif prec == "int8" and int(out.get("blocks_swap", 0) or 0) == 0:
                out["blocks_swap"] = -1
                notes.append(f"Krea 2 on {min_vram:.1f} GB: enabled blocks_to_swap=-1 for int8.")
    return out, env_patch, notes


def detect_cloud_gpus() -> list:
    gpus = []
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,name,memory.total,compute_cap", "--format=csv,noheader,nounits"],
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=10,
        )
        for line in out.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 4:
                continue
            major_s, minor_s = (parts[3].split(".") + ["0"])[:2]
            gpus.append({
                "index": int(parts[0]),
                "name": parts[1],
                "total_gb": round(float(parts[2]) / 1024.0, 2),
                "sm": int(major_s) * 10 + int(minor_s),
            })
    except Exception:
        pass
    return gpus


def normalize_cloud_config(raw: dict) -> dict:
    family = str(raw.get("model_family") or raw.get("family") or "anima").strip().lower()
    if family not in ("anima", "krea2"):
        raise ValueError(f"Unsupported Fizgig cloud family: {family}")

    prec = str(raw.get("precision") or ("bf16" if family == "anima" else "nf4")).strip().lower()
    if prec == "fp8":
        prec = "bf16" if family == "anima" else "nf4"
    if prec not in ("bf16", "int8", "nf4", "auto"):
        prec = "bf16" if family == "anima" else "nf4"

    algo = str(raw.get("algo") or "lora").strip().lower()
    if algo not in ("lora", "lokr"):
        algo = "lora"

    epochs = max(1, int(raw.get("epochs", 12) or 12))
    save_every = min(epochs, max(1, int(raw.get("save_every", 2) or 2)))

    ema_raw = str(raw.get("ema", "0.98") or "0.98").strip().lower()
    if ema_raw in ("0", "0.0", "off", "none", ""):
        ema = "0"
    elif ema_raw == "power":
        ema = "0.98"
    elif ema_raw.startswith("short"):
        ema = "short"
    else:
        ema = ema_raw

    opt = str(raw.get("optimizer", "adamw") or "adamw").strip().lower()
    if opt == "adamw8bit_kernel":
        opt = "adamw8bit"
    elif opt not in ("adamw", "adamw8bit", "automagic3"):
        opt = "adamw"

    comp = str(raw.get("compile_mode", "off") or "off").strip().lower()
    if comp == "block":
        comp = "on"
    if comp not in ("auto", "on", "off", "outside"):
        comp = "off"

    res_val = max(256, int(raw.get("resolution", 1024 if family == "anima" else 896) or 1024) // 16 * 16)
    gpus_mode = str(raw.get("gpus", "auto") or "auto").strip().lower()
    active_gpus = 2 if gpus_mode in ("auto", "2", "all") else max(1, int(raw.get("active_gpus", 1) or 1))

    return {
        "engine": "fizgig",
        "family": family,
        "lora_name": str(raw.get("lora_name") or f"my_{family}_lora").strip(),
        "trigger_word": str(raw.get("trigger_word") or "").strip(),
        "repeats": max(1, int(raw.get("repeats", 1) or 1)),
        "epochs": epochs,
        "save_every": save_every,
        "rank": max(1, int(raw.get("rank", 16) or 16)),
        "alpha": float(raw.get("alpha", raw.get("rank", 16)) or 16.0),
        "algo": algo,
        "lokr_factor": max(1, int(raw.get("lokr_factor", 8) or 8)),
        "lr": str(raw.get("lr", "1e-4" if family == "anima" else "8e-5") or "1e-4").strip(),
        "optimizer": opt,
        "lr_scheduler": str(raw.get("lr_scheduler", "constant") or "constant").strip().lower(),
        "warmup_steps": max(0, int(raw.get("warmup_steps", 0) or 0)),
        "grad_acc": max(1, int(raw.get("grad_acc", 1) or 1)),
        "ema": ema,
        "precision": prec,
        "resolution": res_val,
        "seed": int(raw.get("seed", 42) or 42),
        "compile_mode": comp,
        "blocks_swap": int(raw.get("blocks_swap", -1) if raw.get("blocks_swap") is not None else -1),
        "sample_every": max(0, int(raw.get("sample_every", 0) or 0)),
        "sample_prompt": str(raw.get("sample_prompt") or "").strip(),
        "max_run_minutes": max(0, int(raw.get("max_run_minutes", 540) or 0)),
        "keep_cloud_resume": bool(raw.get("keep_cloud_resume", False)),
        "active_gpus": active_gpus,
        "fizgig_ref": str(raw.get("fizgig_ref") or FIZGIG_DEFAULT_REF).strip() or FIZGIG_DEFAULT_REF,
        "dataset_source": str(raw.get("dataset_source") or "").strip().lower(),
        "hf_dataset_repo": str(raw.get("hf_dataset_repo") or "").strip(),
        "hf_dataset_subdir": str(raw.get("hf_dataset_subdir") or "").strip().strip("/"),
        "hf_dataset_revision": str(raw.get("hf_dataset_revision") or "main").strip() or "main",
        "hf_token": _get_hf_token(raw),
        "dataset_url": str(raw.get("dataset_url") or "").strip(),
        "subsets": raw.get("subsets") if isinstance(raw.get("subsets"), list) else [],
    }


def _extract_caption_from_jsonl_row(row: dict) -> str:
    tags = row.get("tags")
    if isinstance(tags, list):
        joined = ", ".join(str(x).strip() for x in tags if str(x).strip())
        if joined:
            return joined
    elif isinstance(tags, str) and tags.strip():
        return tags.strip()
    for key in ("caption", "short", "text", "prompt"):
        val = row.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return ""


def _load_jsonl_caption_map(folder: Path) -> dict:
    jsonl_path = Path(folder) / "train.jsonl"
    mapping = {}
    if not jsonl_path.is_file():
        return mapping
    for line in jsonl_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        raw = line.strip()
        if not raw:
            continue
        try:
            row = json.loads(raw)
        except Exception:
            continue
        if not isinstance(row, dict):
            continue
        img_ref = ""
        for k in ("image", "file_name", "file", "path", "img"):
            val = str(row.get(k, "") or "").strip()
            if val:
                img_ref = val
                break
        if not img_ref:
            continue
        cap = _extract_caption_from_jsonl_row(row)
        base = Path(img_ref.replace("\\", "/")).name.lower()
        stem = Path(base).stem.lower()
        mapping[base] = cap
        mapping.setdefault(stem, cap)
    return mapping


def _discover_image_dirs(root: Path) -> list:
    found = []
    if not root.is_dir():
        return found
    for cur, dirs, files in os.walk(str(root)):
        dirs[:] = [d for d in dirs if not d.startswith(".")]
        has_img = any(Path(f).suffix.lower() in IMAGE_EXTS for f in files)
        if has_img:
            found.append(Path(cur))
    return sorted(found, key=lambda p: str(p).lower())


def fetch_and_stage_dataset(cfg: dict, hot_root: Path) -> list:
    """Resolve dataset from HF / R2 / external ZIP URL / Kaggle /kaggle/input and stage to Fizgig TOML dirs."""
    ds_raw = hot_root / "dataset_raw"
    stage_root = hot_root / "dataset_stage"
    cache_root = hot_root / "cache"
    shutil.rmtree(ds_raw, ignore_errors=True)
    shutil.rmtree(stage_root, ignore_errors=True)
    ds_raw.mkdir(parents=True, exist_ok=True)
    stage_root.mkdir(parents=True, exist_ok=True)
    cache_root.mkdir(parents=True, exist_ok=True)

    source_dir = None
    hf_repo = cfg.get("hf_dataset_repo", "")
    ext_url = cfg.get("dataset_url", "")

    if hf_repo:
        print(f"[Dataset] Fetching HF repo: {hf_repo}...", flush=True)
        os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
        from huggingface_hub import snapshot_download
        allow = [f"{cfg['hf_dataset_subdir']}/**"] if cfg.get("hf_dataset_subdir") else None
        last_err = None
        for disable_xet in (False, True):
            if disable_xet:
                os.environ["HF_HUB_DISABLE_XET"] = "1"
            try:
                dl = snapshot_download(
                    repo_id=hf_repo,
                    repo_type="dataset",
                    revision=cfg.get("hf_dataset_revision") or "main",
                    local_dir=str(ds_raw),
                    allow_patterns=allow,
                    token=cfg.get("hf_token") or None,
                )
                source_dir = Path(dl)
                if cfg.get("hf_dataset_subdir"):
                    sub = source_dir / cfg["hf_dataset_subdir"]
                    if sub.is_dir():
                        source_dir = sub
                break
            except Exception as exc:
                last_err = exc
        if source_dir is None:
            raise RuntimeError(f"HF dataset download failed: {last_err}")
    elif ext_url:
        urls = filter_safe_urls(ext_url)
        if not urls:
            raise RuntimeError("No valid external dataset URLs remain after filtering blocked hosts.")
        zip_dst = ds_raw / "dataset.zip"
        last_err = None
        for u in urls:
            try:
                print(f"[Dataset] Downloading archive from {u[:80]}...", flush=True)
                _download_http_file(u, zip_dst, timeout=120)
                with zipfile.ZipFile(zip_dst, "r") as zf:
                    zf.extractall(ds_raw / "unpacked")
                source_dir = ds_raw / "unpacked"
                zip_dst.unlink(missing_ok=True)
                break
            except Exception as exc:
                last_err = exc
        if source_dir is None:
            raise RuntimeError(f"External dataset download failed: {last_err}")
    else:
        kaggle_in = Path("/kaggle/input")
        if kaggle_in.is_dir():
            source_dir = kaggle_in
        else:
            raise RuntimeError("No dataset source configured (hf_dataset_repo / dataset_url / /kaggle/input).")

    img_dirs = _discover_image_dirs(source_dir)
    if not img_dirs:
        raise RuntimeError(f"No supported images found under {source_dir}")

    tw = cfg.get("trigger_word", "").strip()
    tw_re = re.compile(rf"(?<![A-Za-z0-9_]){re.escape(tw)}(?![A-Za-z0-9_])", re.IGNORECASE) if tw else None
    staged = []
    for idx, src_d in enumerate(img_dirs, start=1):
        dst_d = stage_root / f"subset_{idx:02d}"
        dst_d.mkdir(parents=True, exist_ok=True)
        imgs = sorted(p for p in src_d.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
        jsonl_map = _load_jsonl_caption_map(src_d)
        for img in imgs:
            dst_img = dst_d / img.name
            try:
                os.link(img, dst_img)
            except OSError:
                shutil.copy2(img, dst_img)
            cap = ""
            for ext in (".txt", ".caption"):
                cand = img.with_suffix(ext)
                if cand.is_file():
                    cap = cand.read_text(encoding="utf-8", errors="ignore").strip()
                    if cap:
                        break
            if not cap:
                cap = jsonl_map.get(img.name.lower()) or jsonl_map.get(img.stem.lower()) or ""
            if tw:
                if not cap:
                    cap = tw
                elif not tw_re.search(cap):
                    cap = f"{tw}, {cap}"
            dst_img.with_suffix(".txt").write_text(cap, encoding="utf-8")

        digest = hashlib.sha1(str(dst_d).lower().encode("utf-8")).hexdigest()[:8]
        cdir = cache_root / f"{dst_d.name}-{digest}"
        cdir.mkdir(parents=True, exist_ok=True)
        staged.append({
            "image_dir": dst_d,
            "cache_dir": cdir,
            "repeats": max(1, int(cfg.get("repeats", 1) or 1)),
            "image_count": len(imgs),
        })
    return staged


def compile_dataset_toml(staged: list, resolution: int) -> str:
    side = max(256, int(resolution) // 16 * 16)
    lines = [
        "[general]",
        f"resolution = [{side}, {side}]",
        'caption_extension = ".txt"',
        "batch_size = 1",
        "num_repeats = 1",
        "enable_bucket = true",
        "bucket_no_upscale = true",
    ]
    for sub in staged:
        lines.extend([
            "",
            "[[datasets]]",
            f'image_directory = "{Path(sub["image_dir"]).resolve().as_posix()}"',
            f'cache_directory = "{Path(sub["cache_dir"]).resolve().as_posix()}"',
            f'num_repeats = {int(sub["repeats"])}',
        ])
    return "\n".join(lines) + "\n"


def fetch_model_asset(family: str, slot: str, models_dir: Path, token: str = "") -> Path:
    repo_id, remote_path, _fname = MODEL_SPECS[family][slot]
    print(f"[Models] Fetching {family}/{slot}: {repo_id}/{remote_path}...", flush=True)
    return _hf_download_with_xet_fallback(repo_id, remote_path, models_dir, repo_type="model", token=token)


def fetch_anima_helpers(helpers_root: Path, token: str = "") -> Path:
    target = Path(helpers_root) / "anima_diffusers"
    target.mkdir(parents=True, exist_ok=True)
    for rel in ANIMA_HELPER_FILES:
        dst = target / rel
        if dst.is_file() and dst.stat().st_size > 0:
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        got = _hf_download_with_xet_fallback(ANIMA_HELPER_REPO, rel, target, repo_type="model", token=token)
        if got.resolve() != dst.resolve():
            shutil.copy2(got, dst)
    return target


def build_cache_cmds(py_exe: str, trainer_dir: Path, family: str, toml_path: Path, vae_path: Path, te_path: Path) -> dict:
    cs = str((Path(trainer_dir) / "src" / "fizgig" / "families" / "cache.py").resolve())
    return {
        "latents": [py_exe, "-u", cs, "--family", family, "--stage", "latents", "--dataset_config", str(toml_path), "--model", str(vae_path), "--skip_existing"],
        "text": [py_exe, "-u", cs, "--family", family, "--stage", "text", "--dataset_config", str(toml_path), "--model", str(te_path)],
    }


def build_train_cmd(
    py_exe: str,
    trainer_dir: Path,
    cfg: dict,
    toml_path: Path,
    out_dir: Path,
    dit_path: Path,
    *,
    vae_path: Path = None,
    te_path: Path = None,
    share_worker_dir: Path = None,
    force_grad_ckpt: bool = False,
    sample_prompts_file: Path = None,
) -> list:
    ts = str((Path(trainer_dir) / "src" / "fizgig" / "families" / "train.py").resolve())
    cmd = [
        py_exe, "-u", ts,
        "--family", cfg["family"],
        "--dit", str(dit_path),
        "--dataset_config", str(toml_path),
        "--output_dir", str(out_dir),
        "--output_name", cfg["lora_name"],
        "--precision", cfg["precision"],
        "--network_type", cfg["algo"],
        "--network_dim", str(cfg["rank"]),
        "--network_alpha", f"{cfg['alpha']:g}",
        "--learning_rate", str(cfg["lr"]),
        "--max_train_epochs", str(cfg["epochs"]),
        "--save_every_n_epochs", str(cfg["save_every"]),
        "--save_state",
        "--save_state_on_train_end",
        "--keep_last_n_states", "1" if not cfg.get("keep_cloud_resume") else "2",
        "--seed", str(cfg["seed"]),
        "--optimizer_type", cfg["optimizer"],
        "--lr_scheduler", cfg["lr_scheduler"],
        "--compile_blocks", cfg["compile_mode"],
    ]
    if cfg["algo"] == "lokr":
        cmd.extend(["--lokr_factor", str(cfg["lokr_factor"])])
    if cfg["ema"] not in ("0", "0.0", "off", ""):
        cmd.extend(["--ema_decay", str(cfg["ema"])])
    if cfg["grad_acc"] > 1:
        cmd.extend(["--gradient_accumulation_steps", str(cfg["grad_acc"])])
    if cfg["warmup_steps"] > 0:
        cmd.extend(["--lr_warmup_steps", str(cfg["warmup_steps"])])
    if cfg["blocks_swap"] != 0:
        cmd.extend(["--blocks_to_swap", str(cfg["blocks_swap"])])
    if cfg["trigger_word"]:
        cmd.extend(["--trigger_word", cfg["trigger_word"], "--metadata_trigger_phrase", cfg["trigger_word"]])
    if force_grad_ckpt:
        cmd.extend(["--gradient_checkpointing", "on"])
    if share_worker_dir is not None:
        cmd.extend(["--share_worker", str(share_worker_dir)])
    if cfg.get("sample_every", 0) > 0 and sample_prompts_file and vae_path and te_path:
        cmd.extend([
            "--sample_prompts", str(sample_prompts_file),
            "--sample_every_n_epochs", str(cfg["sample_every"]),
            "--vae", str(vae_path),
            "--text_encoder", str(te_path),
            "--sample_width", str(cfg["resolution"]),
            "--sample_height", str(cfg["resolution"]),
        ])
    return cmd


class CloudStepLogBridge:
    def __init__(self, fizgig_log: Path, metrics_jsonl: Path):
        self.fizgig_log = Path(fizgig_log)
        self.metrics_jsonl = Path(metrics_jsonl)
        self.metrics_jsonl.parent.mkdir(parents=True, exist_ok=True)
        self._offset = 0
        self._seen = set()
        self._stop = threading.Event()
        self._thread = None

    def start(self) -> None:
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2.0)
        self.flush_once()

    def _loop(self) -> None:
        while not self._stop.is_set():
            self.flush_once()
            self._stop.wait(1.0)

    def _emit(self, step: int, epoch: int, loss: float, lr=None) -> None:
        if step in self._seen:
            return
        self._seen.add(step)
        rec = {"step": int(step), "epoch": int(epoch), "loss": round(float(loss), 6)}
        if lr is not None:
            rec["lr"] = float(lr)
        with open(self.metrics_jsonl, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    def flush_once(self) -> None:
        if not self.fizgig_log.is_file():
            return
        sz = self.fizgig_log.stat().st_size
        if sz < self._offset:
            self._offset = 0
        if sz == self._offset:
            return
        with open(self.fizgig_log, "rb") as f:
            f.seek(self._offset)
            chunk = f.read()
            self._offset = f.tell()
        for raw in chunk.decode("utf-8", errors="ignore").splitlines():
            try:
                d = json.loads(raw)
                self._emit(int(d["s"]), int(d.get("e", 1)), float(d["l"]), d.get("lr"))
            except Exception:
                continue

    def feed_line(self, line: str) -> None:
        m = re.search(
            r"epoch\s+(\d+)/(\d+).*?avr_loss=([0-9]+(?:\.[0-9]+)?).*?step=(\d+)(?:.*?lr=([0-9]+(?:\.[0-9]+)?(?:[eE][+-]?\d+)?))?",
            line,
            re.IGNORECASE,
        )
        if m:
            self._emit(int(m.group(4)), int(m.group(1)), float(m.group(3)), float(m.group(5)) if m.group(5) else None)


class CloudTrainingShareCoordinator:
    def __init__(self, fizgig_out_dir: Path, worker_dir: Path, lora_name: str, helper_name: str = "T4-1", frac: float = 0.5):
        self.fizgig_out_dir = Path(fizgig_out_dir)
        self.worker_dir = Path(worker_dir)
        self.lora_name = str(lora_name)
        self.helper_name = str(helper_name)
        self.frac = float(frac)
        self._dispatched = set()
        self._stop = threading.Event()
        self._thread = None

    def start(self) -> None:
        self.worker_dir.mkdir(parents=True, exist_ok=True)
        (self.worker_dir / "stop").unlink(missing_ok=True)
        self.step_once()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2.0)
        (self.fizgig_out_dir / ".helper_share.json").unlink(missing_ok=True)
        try:
            self.worker_dir.mkdir(parents=True, exist_ok=True)
            (self.worker_dir / "stop").write_text("stop", encoding="utf-8")
        except OSError:
            pass

    @staticmethod
    def _atomic_json(path: Path, data: dict) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, path)

    def step_once(self) -> int:
        self.fizgig_out_dir.mkdir(parents=True, exist_ok=True)
        self._atomic_json(
            self.fizgig_out_dir / ".helper_share.json",
            {"on": True, "at": time.time(), "frac": self.frac, "run": self.lora_name, "every": 1, "name": self.helper_name},
        )
        share_root = self.fizgig_out_dir / ".helper_share"
        if not share_root.is_dir():
            return 0
        sent = 0
        for ep_dir in sorted(share_root.iterdir()):
            if not ep_dir.is_dir() or ep_dir.name in self._dispatched:
                continue
            job_src = ep_dir / "job.json"
            start_sf = ep_dir / "start.safetensors"
            if not job_src.is_file() or not start_sf.is_file():
                continue
            try:
                job = json.loads(job_src.read_text(encoding="utf-8"))
            except Exception:
                continue
            job["start"] = str(start_sf.resolve())
            job["out"] = str((ep_dir / "theirs.safetensors").resolve())
            self._atomic_json(self.worker_dir / f"{ep_dir.name}.job.json", job)
            self._dispatched.add(ep_dir.name)
            sent += 1
        return sent

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                self.step_once()
            except Exception:
                pass
            self._stop.wait(1.0)


def _stream_cmd(cmd: list, env: dict, cwd: Path, prefix: str = "", bridge: CloudStepLogBridge = None) -> int:
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
        env=env,
    )
    assert proc.stdout is not None
    for raw in iter(proc.stdout.readline, ""):
        if not raw:
            continue
        print(f"{prefix}{raw}" if prefix else raw, end="", flush=True)
        if bridge:
            bridge.feed_line(raw)
    proc.stdout.close()
    return proc.wait()


def package_cloud_outputs(fizgig_out_dir: Path, cold_out_dir: Path, metrics_jsonl: Path, cfg: dict, rc: int) -> Path:
    lora_name = cfg["lora_name"]
    cold_out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = cold_out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    exported = []
    if fizgig_out_dir.is_dir():
        for sf in sorted(fizgig_out_dir.glob(f"{lora_name}*.safetensors")):
            if not sf.is_file() or sf.stat().st_size <= 0:
                continue
            m_ep = re.search(r"-(\d{6})\.safetensors$", sf.name)
            if m_ep:
                ep_num = int(m_ep.group(1))
                dst_ck = ckpt_dir / f"{lora_name}-epoch{ep_num:04d}-comfy.safetensors"
                if sf.resolve() != dst_ck.resolve():
                    shutil.copy2(sf, dst_ck)
                exported.append(dst_ck)
            elif sf.name == f"{lora_name}.safetensors":
                dst_main = cold_out_dir / f"{lora_name}-comfy.safetensors"
                if sf.resolve() != dst_main.resolve():
                    shutil.copy2(sf, dst_main)
                exported.append(dst_main)

    if metrics_jsonl.is_file():
        dst_m = cold_out_dir / "metrics.jsonl"
        if metrics_jsonl.resolve() != dst_m.resolve():
            shutil.copy2(metrics_jsonl, dst_m)
        exported.append(dst_m)

    if cfg.get("keep_cloud_resume"):
        snap_root = fizgig_out_dir / "snapshots"
        states = []
        for sr in [fizgig_out_dir] + ([p for p in snap_root.iterdir() if p.is_dir()] if snap_root.is_dir() else []):
            for item in sr.glob("*-state"):
                if item.is_dir() and (item / "training_state.json").is_file():
                    states.append(item)
        if states:
            states.sort(key=lambda p: p.stat().st_mtime)
            res_dst = cold_out_dir / "resume_latest"
            shutil.rmtree(res_dst, ignore_errors=True)
            shutil.copytree(states[-1], res_dst)

    summary = {
        "engine": "fizgig",
        "model_family": cfg["family"],
        "lora_name": lora_name,
        "version": APP_VERSION,
        "exit_code": int(rc),
        "epochs": cfg["epochs"],
        "precision": cfg["precision"],
        "resolution": cfg["resolution"],
        "exported_count": len(exported),
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    sum_path = cold_out_dir / "training_summary.json"
    sum_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    exported.append(sum_path)

    zip_root = cold_out_dir.parent if cold_out_dir.name == "output" else cold_out_dir
    zip_path = zip_root / f"{lora_name}_lora_results.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fp in exported:
            if fp.is_file():
                zf.write(fp, fp.relative_to(cold_out_dir).as_posix())
    print(f"[Archive] Packaged {len(exported)} files -> {zip_path}", flush=True)
    return zip_path


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Lohnaz Trainer · Fizgig Kaggle Cloud Runner")
    parser.add_argument("--version", action="version", version=f"train_fizgig_cloud.py {APP_VERSION}")
    parser.add_argument("--dry_config_check", action="store_true")
    parser.add_argument("--family", default="")
    parser.add_argument("--output_dir", default="")
    args = parser.parse_args(argv)

    raw_cfg = load_injected_config()
    if args.family:
        raw_cfg["model_family"] = args.family
        raw_cfg["family"] = args.family

    cfg = normalize_cloud_config(raw_cfg)
    hot_root = _default_hot_root()
    cold_root = Path(args.output_dir).resolve() if args.output_dir else _default_cold_root()

    if args.dry_config_check:
        dummy_trainer = Path("./Fizgig")
        dummy_toml = hot_root / "dataset.toml"
        dummy_out = hot_root / "output"
        dummy_dit = hot_root / "models" / MODEL_SPECS[cfg["family"]]["dit"][2]
        dummy_te = hot_root / "models" / MODEL_SPECS[cfg["family"]]["te"][2]
        dummy_vae = hot_root / "models" / MODEL_SPECS[cfg["family"]]["vae"][2]
        sim_t4 = [{"index": 0, "name": "Tesla T4", "total_gb": 15.0, "sm": 75}, {"index": 1, "name": "Tesla T4", "total_gb": 15.0, "sm": 75}]
        cfg_checked, env_patch, guard_notes = plan_cloud_vram_safeguards(cfg, sim_t4)
        out = {
            "ok": True,
            "version": APP_VERSION,
            "engine": "fizgig",
            "family": cfg_checked["family"],
            "hot_root": str(hot_root),
            "cold_root": str(cold_root),
            "precision": cfg_checked["precision"],
            "compile_mode": cfg_checked["compile_mode"],
            "env_patch": env_patch,
            "guard_notes": guard_notes,
            "cache_commands": build_cache_cmds(sys.executable, dummy_trainer, cfg_checked["family"], dummy_toml, dummy_vae, dummy_te),
            "train_lead_command": build_train_cmd(sys.executable, dummy_trainer, cfg_checked, dummy_toml, dummy_out, dummy_dit, force_grad_ckpt=True),
        }
        print(json.dumps(out, indent=2, ensure_ascii=False), flush=True)
        return 0

    start_ts = time.monotonic()
    hot_root.mkdir(parents=True, exist_ok=True)
    cold_root.mkdir(parents=True, exist_ok=True)
    trainer_dir = hot_root / "Fizgig"
    models_dir = hot_root / "models"
    helpers_root = hot_root / "helpers"
    fizgig_out_dir = hot_root / "output"
    worker_dir = hot_root / "share_worker"
    toml_path = hot_root / "dataset.toml"
    metrics_jsonl = cold_root / "metrics.jsonl"

    install_cloud_dependencies(trainer_dir)
    fetch_fizgig_repo(trainer_dir, ref=cfg["fizgig_ref"])

    gpus = detect_cloud_gpus()
    cfg, env_patch, guard_notes = plan_cloud_vram_safeguards(cfg, gpus)
    for note in guard_notes:
        print(f"[Safeguard] {note}", flush=True)

    gpu_ids = [str(g["index"]) for g in gpus[: cfg["active_gpus"]]] if gpus else ["0"]
    multi_gpu = len(gpu_ids) >= 2

    staged = fetch_and_stage_dataset(cfg, hot_root)
    toml_path.write_text(compile_dataset_toml(staged, cfg["resolution"]), encoding="utf-8")

    base_env = os.environ.copy()
    base_env["PYTHONUNBUFFERED"] = "1"
    base_env["PYTHONUTF8"] = "1"
    base_env["PYTHONPATH"] = str((trainer_dir / "src").resolve())
    base_env.update(env_patch)

    free_tmp = _free_space_gib(hot_root)
    tight_krea2 = (cfg["family"] == "krea2" and free_tmp > 0 and free_tmp < 34.0 and cfg["sample_every"] == 0)
    print(f"[Storage] /tmp free: {free_tmp:.1f} GiB | tight_krea2_staged={tight_krea2}", flush=True)

    if cfg["family"] == "anima":
        helper_dir = fetch_anima_helpers(helpers_root, token=cfg["hf_token"])
        base_env["FIZGIG_ANIMA_HELPER_DIR"] = str(helper_dir)
        base_env["FIZGIG_LOCAL_HELPERS"] = str(helpers_root)

    vae_path = fetch_model_asset(cfg["family"], "vae", models_dir, token=cfg["hf_token"])
    te_path = fetch_model_asset(cfg["family"], "te", models_dir, token=cfg["hf_token"])
    dit_path = None if tight_krea2 else fetch_model_asset(cfg["family"], "dit", models_dir, token=cfg["hf_token"])

    print_banner("Step 2 · Offline Feature Caching (Latents + Text)")
    cache_cmds = build_cache_cmds(sys.executable, trainer_dir, cfg["family"], toml_path, vae_path, te_path)
    if multi_gpu:
        res_map = {}

        def _cache_job(stg: str, gid: str) -> None:
            env_c = dict(base_env)
            env_c["CUDA_VISIBLE_DEVICES"] = gid
            res_map[stg] = _stream_cmd(cache_cmds[stg], env_c, trainer_dir, prefix=f"[Cache:{stg}@GPU{gid}] ")

        t0 = threading.Thread(target=_cache_job, args=("latents", gpu_ids[0]), daemon=True)
        t1 = threading.Thread(target=_cache_job, args=("text", gpu_ids[1]), daemon=True)
        t0.start()
        t1.start()
        t0.join()
        t1.join()
        for stg in ("latents", "text"):
            if res_map.get(stg, 1) != 0:
                raise RuntimeError(f"Cache stage '{stg}' failed with rc={res_map.get(stg)}")
    else:
        env_c = dict(base_env)
        env_c["CUDA_VISIBLE_DEVICES"] = gpu_ids[0]
        for stg in ("latents", "text"):
            rc = _stream_cmd(cache_cmds[stg], env_c, trainer_dir, prefix=f"[Cache:{stg}] ")
            if rc != 0:
                raise RuntimeError(f"Cache stage '{stg}' failed with rc={rc}")

    if tight_krea2:
        print("[Storage] Freeing TE/VAE weights before fetching Krea 2 RAW DiT (25.9 GB)...", flush=True)
        for p in (te_path, vae_path):
            try:
                Path(p).unlink(missing_ok=True)
            except OSError:
                pass
        dit_path = fetch_model_asset(cfg["family"], "dit", models_dir, token=cfg["hf_token"])

    sample_file = None
    if cfg["sample_every"] > 0 and cfg["sample_prompt"] and not tight_krea2:
        sample_file = hot_root / "sample_prompts.txt"
        sample_file.write_text(cfg["sample_prompt"] + "\n", encoding="utf-8")

    lead_cmd = build_train_cmd(
        sys.executable, trainer_dir, cfg, toml_path, fizgig_out_dir, dit_path,
        vae_path=vae_path, te_path=te_path, force_grad_ckpt=True, sample_prompts_file=sample_file,
    )
    worker_cmd = (
        build_train_cmd(
            sys.executable, trainer_dir, cfg, toml_path, fizgig_out_dir, dit_path,
            share_worker_dir=worker_dir, force_grad_ckpt=True,
        )
        if multi_gpu
        else None
    )

    step_log = fizgig_out_dir / f".fizgig_loss_{cfg['lora_name']}.jsonl"
    bridge = CloudStepLogBridge(step_log, metrics_jsonl)
    coord = CloudTrainingShareCoordinator(fizgig_out_dir, worker_dir, cfg["lora_name"]) if multi_gpu else None
    stop_guard = threading.Event()

    def _timeout_watcher() -> None:
        limit_min = int(cfg.get("max_run_minutes", 0) or 0)
        if limit_min <= 0:
            return
        deadline = start_ts + max(60, (limit_min - 5) * 60)
        while not stop_guard.is_set():
            if time.monotonic() >= deadline:
                (fizgig_out_dir / ".pause_requested").write_text("pause", encoding="utf-8")
                print(f"[TimeoutGuard] Approaching {limit_min}m limit; requested graceful pause.", flush=True)
                return
            stop_guard.wait(5.0)

    bridge.start()
    if coord:
        coord.start()
    t_guard = threading.Thread(target=_timeout_watcher, daemon=True)
    t_guard.start()

    worker_thread = None
    rc_lead = 1
    try:
        print_banner(f"Step 3 · Fizgig Training ({cfg['family']} | {'Dual-T4 Share' if multi_gpu else 'Single GPU'})")
        if multi_gpu and worker_cmd is not None:
            env_w = dict(base_env)
            env_w["CUDA_VISIBLE_DEVICES"] = gpu_ids[1]
            worker_thread = threading.Thread(
                target=lambda: _stream_cmd(worker_cmd, env_w, trainer_dir, prefix=f"[Worker@GPU{gpu_ids[1]}] "),
                daemon=True,
            )
            worker_thread.start()
        env_l = dict(base_env)
        env_l["CUDA_VISIBLE_DEVICES"] = gpu_ids[0]
        rc_lead = _stream_cmd(lead_cmd, env_l, trainer_dir, bridge=bridge)
    finally:
        stop_guard.set()
        if coord:
            coord.stop()
        if worker_thread:
            worker_thread.join(timeout=20.0)
        bridge.stop()

    package_cloud_outputs(fizgig_out_dir, cold_root, metrics_jsonl, cfg, rc_lead)
    return int(rc_lead)


if __name__ == "__main__":
    raise SystemExit(main())
