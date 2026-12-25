"""Local single-GPU and dual-GPU Training Share runner for Fizgig (Anima 2B & Krea 2)."""

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Optional

from core.config_store import (
    PROJECT_ROOT,
    SUPPORTED_IMAGE_EXTS,
    load_app_version,
)
from core.diagnostics_logger import log_app_event
from core.env_manager import (
    build_runtime_pythonpath,
    detect_local_gpus,
    get_safe_ascii_cache_env,
)
from core.updater import is_fizgig_ready

_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
APP_VERSION = load_app_version()

ANIMA_HELPER_REPO = "circlestone-labs/Anima-Base-v1.0-Diffusers"
ANIMA_HELPER_FILES = (
    "t5_tokenizer/tokenizer.json",
    "t5_tokenizer/tokenizer_config.json",
    "tokenizer/chat_template.jinja",
    "tokenizer/tokenizer.json",
    "tokenizer/tokenizer_config.json",
)
_ANIMA_PATCH_MARKER = "# LOHNaz_ANIMA_HELPER_FALLBACK_PATCH_V1"


def apply_fizgig_compatibility_patches(trainer_dir: Path) -> dict:
    """幂等修补 Fizgig 上游驱动兼容问题（当前重点：消除 anima/driver.py 缺失 FIZGIG_ANIMA_HELPER_DIR 的 KeyError）。"""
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
    return {"ok": True, "patched": patched, "skipped": skipped, "trainer_dir": str(tdir)}


def ensure_anima_helper_files(
    helper_dir: Path = None,
    *,
    mirror_mode: str = "auto",
    proxy_url: str = "",
    on_log=None,
    on_progress=None,
    cancel_event=None,
) -> Path:
    """使用断点续传检查并补齐 Anima 必需的 5 个分词器辅助文件（不拉取底模权重）。"""
    from core.model_downloader import build_hf_download_urls
    from core.wheel_cache import download_file_resumable

    target_dir = Path(helper_dir).resolve() if helper_dir else (PROJECT_ROOT / "models" / "helpers" / "anima_diffusers").resolve()
    target_dir.mkdir(parents=True, exist_ok=True)
    missing = [rel for rel in ANIMA_HELPER_FILES if not (target_dir / rel).is_file() or (target_dir / rel).stat().st_size == 0]
    if not missing:
        return target_dir

    if not str(proxy_url or "").strip():
        try:
            from core.kaggle_bridge import detect_system_proxy_url
            proxy_url = detect_system_proxy_url()
        except Exception:
            proxy_url = ""

    for rel in missing:
        dest = target_dir / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        urls = build_hf_download_urls(ANIMA_HELPER_REPO, rel, mirror_mode=mirror_mode, proxy_url=proxy_url)
        msg = f"[Anima 分词器] 正在拉取缺失辅助文件: {rel}..."
        if on_log:
            on_log(msg + "\n")
        else:
            print(msg, flush=True)
        res = download_file_resumable(
            urls,
            dest,
            proxy_url=proxy_url,
            on_progress=on_progress,
            on_log=on_log,
            cancel_event=cancel_event,
            chunk_size=128 * 1024,
            max_retries=2,
            timeout=30,
        )
        if not res.get("ok"):
            raise RuntimeError(f"拉取 Anima 分词器文件失败 ({rel}): {res.get('error')}")
    return target_dir

# Windows 下控制台 stdout/stderr 强制 UTF-8（避免中文路径/Emoji 触发 GBK 崩溃）
for _stream_name in ("stdout", "stderr"):
    _stream = getattr(sys, _stream_name, None)
    if _stream is not None and hasattr(_stream, "reconfigure"):
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

# 在主进程及子进程导入 Torch/Triton 前预置纯 ASCII 缓存路径
_ASCII_ENV_BOOTSTRAP = get_safe_ascii_cache_env(PROJECT_ROOT, "auto")
for _k, _v in _ASCII_ENV_BOOTSTRAP.items():
    if _k != "CUDA_VISIBLE_DEVICES":
        os.environ.setdefault(_k, _v)


def print_banner(msg: str) -> None:
    width = 78
    print("=" * width, flush=True)
    print(f">>> {msg}", flush=True)
    print("=" * width, flush=True)


def safe_run_slug(lora_name: str) -> str:
    """将 LoRA 名称清洗为安全的目录与文件名标识。"""
    cleaned = re.sub(r"[^a-zA-Z0-9_-]", "_", str(lora_name or "").strip()).strip("_")
    return cleaned or "my_anima_lora"


def _toml_quote(text: str) -> str:
    escaped = str(text or "").replace("\\", "/").replace('"', '\\"')
    return f'"{escaped}"'


def parse_subsets_input(data_dir: str, repeats: int, subsets_manifest: str = "") -> list:
    """解析多子集 manifest JSON 或单目录参数，返回启用的子集配置列表。"""
    manifest_p = Path(str(subsets_manifest or "").strip()) if str(subsets_manifest or "").strip() else None
    rep_default = max(1, int(repeats or 1))
    subsets = []
    if manifest_p is not None and manifest_p.is_file():
        raw = json.loads(manifest_p.read_text(encoding="utf-8"))
        if not isinstance(raw, list):
            raise ValueError(f"subsets_manifest 格式错误（应为列表）：{manifest_p}")
        for idx, item in enumerate(raw):
            if not isinstance(item, dict) or not item.get("enabled", True):
                continue
            p_str = str(item.get("path", "")).strip()
            if not p_str:
                continue
            try:
                rep_val = max(1, int(item.get("repeats", rep_default) or rep_default))
            except (TypeError, ValueError):
                rep_val = rep_default
            subsets.append({
                "name": str(item.get("name", "")).strip() or f"subset_{idx + 1}",
                "path": str(Path(p_str)),
                "repeats": rep_val,
            })
    if not subsets and str(data_dir or "").strip():
        subsets.append({
            "name": Path(str(data_dir).strip()).name or "subset_1",
            "path": str(Path(str(data_dir).strip())),
            "repeats": rep_default,
        })
    return subsets


def _load_jsonl_caption_map(folder: Path) -> dict:
    """从目录内的 train.jsonl 提取按文件名/stem 索引的标注映射。"""
    jsonl_path = folder / "train.jsonl"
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


def _resolve_caption_for_image(img_path: Path, jsonl_map: dict) -> tuple:
    """按 .txt -> .caption -> train.jsonl 顺序解析单张图片的文本标注，返回 (caption, had_source)。"""
    for ext in (".txt", ".caption"):
        cand = img_path.with_suffix(ext)
        if cand.is_file():
            txt = cand.read_text(encoding="utf-8", errors="ignore").strip()
            return txt, bool(txt)
    name_key = img_path.name.lower()
    stem_key = img_path.stem.lower()
    if name_key in jsonl_map and jsonl_map[name_key]:
        return jsonl_map[name_key], True
    if stem_key in jsonl_map and jsonl_map[stem_key]:
        return jsonl_map[stem_key], True
    return "", False


def _inject_trigger_word(caption: str, trigger_word: str) -> str:
    """若标注未包含触发词（按词边界匹配），自动前置触发词而不破坏原图集。"""
    cap = str(caption or "").strip()
    tw = str(trigger_word or "").strip()
    if not tw:
        return cap
    if not cap:
        return tw
    pattern = re.compile(rf"(?<![A-Za-z0-9_]){re.escape(tw)}(?![A-Za-z0-9_])", re.IGNORECASE)
    if pattern.search(cap):
        return cap
    return f"{tw}, {cap}"


def _link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def cache_dir_for(cache_root: Path, image_dir: Path) -> Path:
    """与 Fizgig launch.py 一致的确定性分目录缓存路径：`<cache_root>/<name>-<sha1_8>`。"""
    norm = str(image_dir).lower().replace("\\", "/").rstrip("/")
    digest = hashlib.sha1(norm.encode("utf-8")).hexdigest()[:8]
    nm = "".join(c if (c.isalnum() or c in "-_") else "_" for c in image_dir.name) or "dataset"
    return Path(cache_root) / f"{nm}-{digest}"


def stage_fizgig_dataset(
    subsets: list,
    stage_root: Path,
    cache_root: Path,
    trigger_word: str = "",
) -> list:
    """
    将用户图集无损投射到 workspace 隔离暂存目录（优先硬链接，只写 .txt 副本），
    支持 train.jsonl 转写与触发词前置，绝不修改原始数据集目录。
    """
    stage_root = Path(stage_root).resolve()
    cache_root = Path(cache_root).resolve()
    if stage_root.exists():
        shutil.rmtree(stage_root, ignore_errors=True)
    stage_root.mkdir(parents=True, exist_ok=True)
    cache_root.mkdir(parents=True, exist_ok=True)

    staged = []
    exts = {e.lower() for e in SUPPORTED_IMAGE_EXTS}
    for idx, sub in enumerate(subsets, start=1):
        src_dir = Path(str(sub["path"]).strip()).resolve()
        if not src_dir.is_dir():
            raise FileNotFoundError(f"图集目录不存在：{src_dir}")
        dst_dir = stage_root / f"subset_{idx:02d}"
        dst_dir.mkdir(parents=True, exist_ok=True)
        jsonl_map = _load_jsonl_caption_map(src_dir)

        images = sorted(
            (p for p in src_dir.rglob("*") if p.is_file() and p.suffix.lower() in exts),
            key=lambda p: str(p).lower(),
        )
        if not images:
            raise ValueError(f"图集目录 {src_dir} 中未找到受支持的图片文件（{', '.join(sorted(exts))}）")

        missing_cap = 0
        used_names = set()
        for img in images:
            rel_safe = "__".join(img.relative_to(src_dir).parts)
            cand_name = rel_safe if len(rel_safe) <= 120 else f"{img.stem[:80]}_{hashlib.md5(str(img).encode()).hexdigest()[:6]}{img.suffix}"
            while cand_name.lower() in used_names:
                stem_c, suf_c = os.path.splitext(cand_name)
                cand_name = f"{stem_c}_1{suf_c}"
            used_names.add(cand_name.lower())

            dst_img = dst_dir / cand_name
            _link_or_copy(img, dst_img)

            cap_text, had_cap = _resolve_caption_for_image(img, jsonl_map)
            if not had_cap:
                missing_cap += 1
            final_cap = _inject_trigger_word(cap_text, trigger_word)
            dst_img.with_suffix(".txt").write_text(final_cap, encoding="utf-8")

        cdir = cache_dir_for(cache_root, dst_dir)
        cdir.mkdir(parents=True, exist_ok=True)
        staged.append({
            "name": str(sub.get("name") or src_dir.name),
            "source_dir": src_dir,
            "image_dir": dst_dir,
            "cache_dir": cdir,
            "repeats": max(1, int(sub.get("repeats", 1) or 1)),
            "image_count": len(images),
            "missing_captions": missing_cap,
        })
    return staged


def audit_fizgig_dataset(staged_subsets: list, family: str = "anima") -> dict:
    """对已暂存图集执行分家族口径体检（Anima：空格 tag 规范；Krea 2：自然语言长句、肯定式约束与词数上限）。"""
    fam = str(family or "anima").strip().lower()
    total_images = 0
    missing_captions = 0
    underscore_heavy = 0
    overlong_captions = 0
    tag_heavy_captions = 0
    negation_captions = 0
    seen_md5 = {}
    duplicate_images = 0
    exts = {e.lower() for e in SUPPORTED_IMAGE_EXTS}
    neg_re = re.compile(r"\b(?:no|not|without|never)\b", re.IGNORECASE)
    quoted_re = re.compile(r'"[^"]*"')

    for sub in staged_subsets:
        img_dir = Path(sub["image_dir"])
        missing_captions += int(sub.get("missing_captions", 0))
        for p in sorted(img_dir.iterdir()):
            if not p.is_file() or p.suffix.lower() not in exts:
                continue
            total_images += 1
            h = hashlib.md5(p.read_bytes()).hexdigest()
            if h in seen_md5:
                duplicate_images += 1
            else:
                seen_md5[h] = p.name

            txt_p = p.with_suffix(".txt")
            if txt_p.is_file():
                cap = txt_p.read_text(encoding="utf-8", errors="ignore").strip()
                word_cnt = len(cap.split())
                if fam == "krea2":
                    segs = [s.strip() for s in cap.split(",") if s.strip()]
                    if len(segs) >= 6:
                        avg_words = sum(len(s.split()) for s in segs) / max(1, len(segs))
                        if avg_words < 3.2:
                            tag_heavy_captions += 1
                    unquoted = quoted_re.sub(" ", cap)
                    if neg_re.search(unquoted):
                        negation_captions += 1
                    if word_cnt > 450:
                        overlong_captions += 1
                else:
                    if len(re.findall(r"[a-z0-9]+_[a-z0-9]+", cap.lower())) >= 3:
                        underscore_heavy += 1
                    if word_cnt > 350:
                        overlong_captions += 1

    warnings = []
    if missing_captions > 0:
        warnings.append(f"发现 {missing_captions} 张图片缺少原始标注文件（已写入空标注或仅触发词，建议补全）。")
    if duplicate_images > 0:
        warnings.append(f"检测到 {duplicate_images} 张 MD5 完全重复的图片，可能造成局部过拟合。")
    if fam == "krea2":
        if tag_heavy_captions > 0:
            warnings.append(f"{tag_heavy_captions} 条标注疑似 Danbooru 标签堆砌（Krea 2 基于 Qwen3-VL，建议改用“媒介首置 + 自然语言长句”描述）。")
        if negation_captions > 0:
            warnings.append(f"{negation_captions} 条标注含否定词（no/not/without/never，不含双引号排版文字），易触发反向泄露，建议改为肯定式描述。")
        if overlong_captions > 0:
            warnings.append(f"{overlong_captions} 条标注超过 450 词，建议精简冗余修饰以防注意力稀释。")
    else:
        if underscore_heavy > 0:
            warnings.append(f"{underscore_heavy} 条标注含较多下划线标签（Anima 更适配纯小写空格分词 tag，如 blue eyes）。")
        if overlong_captions > 0:
            warnings.append(f"{overlong_captions} 条标注超过 350 词，可能接近 Qwen3-0.6B 上下文上限。")

    return {
        "family": fam,
        "total_images": total_images,
        "missing_captions": missing_captions,
        "duplicate_images": duplicate_images,
        "underscore_heavy_captions": underscore_heavy,
        "tag_heavy_captions": tag_heavy_captions,
        "negation_captions": negation_captions,
        "overlong_captions": overlong_captions,
        "warnings": warnings,
    }


def audit_anima_dataset(staged_subsets: list) -> dict:
    """向后兼容别名：执行 Anima 口径图集体检。"""
    return audit_fizgig_dataset(staged_subsets, family="anima")


def compile_fizgig_dataset_toml(
    staged_subsets: list,
    resolution: int = 1024,
    enable_bucket: bool = True,
    bucket_no_upscale: bool = True,
) -> str:
    """生成严格通过 Fizgig voluptuous ConfigSanitizer 校验的 dataset.toml（仅允许已知键）。"""
    side = max(256, int(resolution or 1024) // 16 * 16)
    lines = [
        "[general]",
        f"resolution = [{side}, {side}]",
        'caption_extension = ".txt"',
        "batch_size = 1",
        "num_repeats = 1",
        f"enable_bucket = {'true' if enable_bucket else 'false'}",
        f"bucket_no_upscale = {'true' if bucket_no_upscale else 'false'}",
    ]
    for sub in staged_subsets:
        lines.extend([
            "",
            "[[datasets]]",
            f"image_directory = {_toml_quote(Path(sub['image_dir']).resolve().as_posix())}",
            f"cache_directory = {_toml_quote(Path(sub['cache_dir']).resolve().as_posix())}",
            f"num_repeats = {max(1, int(sub.get('repeats', 1) or 1))}",
        ])
    return "\n".join(lines) + "\n"


def normalize_fizgig_options(args) -> tuple:
    """将通用/Kohaku 共享参数安全规范化为 Fizgig 原生可接受选项，并返回 (cfg, warnings)。"""
    warnings = []
    family = str(getattr(args, "family", "anima") or "anima").strip().lower()
    if family not in ("anima", "krea2"):
        raise ValueError(f"当前 Fizgig 本地运行器暂不支持模型家族：{family}")

    te_path_raw = str(getattr(args, "text_encoder_path", "") or "").strip()
    if family == "krea2" and te_path_raw and "int8_convrot" in Path(te_path_raw).name.lower():
        raise ValueError(
            "Krea 2 文本编码器 loader 不兼容 int8_convrot 格式的 Qwen3-VL-4B！"
            "请换用 qwen3vl_4b_fp8_scaled.safetensors 或 qwen3vl_4b_bf16.safetensors。"
        )

    prec = str(getattr(args, "precision", "bf16") or "bf16").strip().lower()
    if prec == "fp8":
        raise ValueError(f"{family} 严禁使用 fp8 精度训练，请改为 bf16 / int8 / nf4 / auto。")
    if prec not in ("bf16", "int8", "nf4", "auto"):
        raise ValueError(f"不支持的精度模式：{prec}（可选：bf16 / int8 / nf4 / auto）")

    algo = str(getattr(args, "algo", "lora") or "lora").strip().lower()
    if algo not in ("lora", "lokr"):
        raise ValueError(f"Fizgig 仅支持 lora 或 lokr 算法，不支持：{algo}")

    rank = max(1, int(getattr(args, "rank", 16) or 16))
    alpha = float(getattr(args, "alpha", 16.0) or 16.0)
    lokr_factor = max(1, int(getattr(args, "lokr_factor", 8) or 8))
    lr_str = str(getattr(args, "lr", "1e-4") or "1e-4").strip()
    lr_val = float(lr_str)
    if lr_val <= 0:
        raise ValueError("学习率 LR 必须大于 0")

    epochs = max(1, int(getattr(args, "epochs", 12) or 12))
    raw_save_every = max(1, int(getattr(args, "save_every", 2) or 2))
    save_every = min(epochs, raw_save_every)
    if raw_save_every > epochs:
        warnings.append(
            f"检测到 Kohaku 步级存盘间隔 save_every={raw_save_every} 大于总轮数 epochs={epochs}；"
            f"Fizgig 按 Epoch 存盘，已自动收口为每 {save_every} Epoch 存盘一次。"
        )

    opt_raw = str(getattr(args, "optimizer", "adamw") or "adamw").strip().lower()
    if opt_raw in ("adamw", "adamw8bit", "automagic3"):
        opt = opt_raw
    elif opt_raw == "adamw8bit_kernel":
        opt = "adamw8bit"
        warnings.append("优化器 adamw8bit_kernel 已自动映射为 Fizgig 原生 adamw8bit。")
    else:
        opt = "adamw"
        if opt_raw:
            warnings.append(f"Fizgig 未内置优化器 '{opt_raw}'，已自动回退为 adamw。")

    ema_raw = str(getattr(args, "ema", "0.98") or "0.98").strip().lower()
    if ema_raw in ("0", "0.0", "off", "none", ""):
        ema = "0"
    elif ema_raw == "power":
        ema = "0.98"
        warnings.append("EMA 模式 'power' 已自动映射为 Fizgig 推荐固定衰减 EMA=0.98。")
    elif ema_raw.startswith("short"):
        ema = "short"
    else:
        ema_val = float(ema_raw)
        if not (0.0 <= ema_val < 1.0):
            raise ValueError("EMA 衰减率必须在 [0.0, 1.0) 或为 'short'")
        ema = f"{ema_val:g}"

    sched_raw = str(getattr(args, "lr_scheduler", "constant") or "constant").strip().lower()
    allowed_scheds = ("constant", "constant_with_warmup", "cosine", "cosine_with_restarts", "linear", "polynomial")
    if sched_raw not in allowed_scheds:
        warnings.append(f"调度器 '{sched_raw}' 已映射为 constant。")
        sched_raw = "constant"

    comp_raw = str(getattr(args, "compile_mode", "auto") or "auto").strip().lower()
    if comp_raw == "block":
        comp_raw = "on"
    if comp_raw not in ("auto", "on", "off", "outside"):
        comp_raw = "auto"

    res_val = max(256, int(getattr(args, "resolution", 1024) or 1024) // 16 * 16)
    blocks_swap = int(getattr(args, "blocks_swap", -1) if getattr(args, "blocks_swap", None) is not None else -1)

    cfg = {
        "family": family,
        "mode": str(getattr(args, "mode", "fresh") or "fresh").strip().lower(),
        "lora_name": str(getattr(args, "lora_name", "my_anima_lora") or "my_anima_lora").strip(),
        "trigger_word": str(getattr(args, "trigger_word", "") or "").strip(),
        "repeats": max(1, int(getattr(args, "repeats", 1) or 1)),
        "epochs": epochs,
        "save_every": save_every,
        "rank": rank,
        "alpha": alpha,
        "algo": algo,
        "lokr_factor": lokr_factor,
        "lr": lr_str,
        "optimizer": opt,
        "lr_scheduler": sched_raw,
        "warmup_steps": max(0, int(getattr(args, "warmup_steps", 0) or 0)),
        "grad_acc": max(1, int(getattr(args, "grad_acc", 1) or 1)),
        "ema": ema,
        "precision": prec,
        "resolution": res_val,
        "seed": int(getattr(args, "seed", 42) or 42),
        "compile_mode": comp_raw,
        "blocks_swap": blocks_swap,
        "transformer_path": str(getattr(args, "transformer_path", "") or "").strip(),
        "text_encoder_path": str(getattr(args, "text_encoder_path", "") or "").strip(),
        "vae_path": str(getattr(args, "vae_path", "") or "").strip(),
        "speed_lora_path": str(getattr(args, "speed_lora_path", "") or "").strip(),
        "output_dir": str(getattr(args, "output_dir", "") or "").strip(),
        "comfy_models_dir": str(getattr(args, "comfy_models_dir", "") or "").strip(),
        "copy_to_comfy_loras": bool(getattr(args, "copy_to_comfy_loras", False)),
        "resume_from": str(getattr(args, "resume_from", "") or "").strip(),
        "init_from": str(getattr(args, "init_from", "") or "").strip(),
        "active_gpus": max(1, int(getattr(args, "active_gpus", 1) or 1)),
        "skip_cache": bool(getattr(args, "skip_cache", False)),
        "sample_every": max(0, int(getattr(args, "sample_every", 0) or 0)),
        "sample_prompt": str(getattr(args, "sample_prompt", "") or "").strip(),
    }
    return cfg, warnings


def _parse_sm_number(gpu_info: dict) -> int:
    sm = gpu_info.get("sm")
    if isinstance(sm, (int, float)) and sm > 0:
        return int(sm)
    arch = str(gpu_info.get("arch") or "").strip().lower()
    m = re.search(r"sm(\d+)", arch)
    if m:
        return int(m.group(1))
    return 0


def plan_fizgig_vram_safeguards(cfg: dict, detected_gpus: list = None, gpu_ids: list = None) -> tuple:
    """
    依据目标 GPU 显存与 SM 架构自动下发 Fizgig 显存护盾（重点覆盖 Krea 2 12.9B 在 8G/12G/16G/T4 上的防 OOM 档位）。
    返回 (new_cfg, env_patch, notes)。
    """
    new_cfg = dict(cfg or {})
    env_patch = {}
    notes = []

    gpus = list(detected_gpus or [])
    if gpu_ids:
        want = {str(x).strip() for x in gpu_ids}
        selected = [g for g in gpus if isinstance(g, dict) and str(g.get("index", "")).strip() in want]
        if not selected:
            selected = [g for g in gpus if isinstance(g, dict)]
    else:
        selected = [g for g in gpus if isinstance(g, dict)]

    vram_vals = [float(g["total_gb"]) for g in selected if isinstance(g.get("total_gb"), (int, float)) and float(g["total_gb"]) > 0]
    sm_vals = [s for s in (_parse_sm_number(g) for g in selected) if s > 0]
    min_vram_gb = min(vram_vals) if vram_vals else 0.0
    min_sm = min(sm_vals) if sm_vals else 0

    if 0 < min_sm < 80 and new_cfg.get("compile_mode", "auto") == "auto":
        new_cfg["compile_mode"] = "off"
        notes.append(f"检测到 sm{min_sm} 架构（< sm80），已将 compile_mode 从 auto 调整为 off。")

    if 0 < min_vram_gb < 20.0:
        env_patch["FIZGIG_PREVIEW_LOWMEM"] = "1"
        notes.append(f"显存 {min_vram_gb:.1f} GB < 20 GB，已注入 FIZGIG_PREVIEW_LOWMEM=1。")

    if 0 < min_vram_gb <= 8.5 and int(new_cfg.get("sample_every", 0) or 0) > 0:
        new_cfg["sample_every"] = 0
        notes.append(f"显存 {min_vram_gb:.1f} GB <= 8.5 GB，已自动关闭训练中采样预览 (sample_every=0) 防止 OOM。")

    if new_cfg.get("family") == "krea2" and min_vram_gb > 0:
        prec = str(new_cfg.get("precision", "int8") or "int8").strip().lower()
        res_px = int(new_cfg.get("resolution", 1024) or 1024)
        if min_vram_gb <= 10.5:
            if prec in ("bf16", "nf4"):
                new_cfg["precision"] = "int8"
                new_cfg["blocks_swap"] = -1
                new_cfg["compile_mode"] = "off"
                new_cfg["optimizer"] = "adamw8bit"
                notes.append(
                    f"Krea 2 在 {min_vram_gb:.1f} GB 显存下严禁使用 {prec}（nf4 无法 block-swap），"
                    "已自动切换为 int8 + blocks_to_swap=-1 + compile_mode=off + adamw8bit。"
                )
        elif min_vram_gb <= 14.5:
            if prec == "bf16" or (prec == "nf4" and res_px > 896):
                new_cfg["precision"] = "int8"
                new_cfg["blocks_swap"] = -1
                notes.append(
                    f"Krea 2 在 {min_vram_gb:.1f} GB 显存（分辨率 {res_px}px）下自动切换为 int8 + blocks_to_swap=-1 防 OOM。"
                )
        elif min_vram_gb <= 18.5:
            if prec == "bf16":
                if res_px <= 896:
                    new_cfg["precision"] = "nf4"
                    notes.append(f"Krea 2 在 {min_vram_gb:.1f} GB 显存（{res_px}px）下已将 bf16 降档为 nf4。")
                else:
                    new_cfg["precision"] = "int8"
                    new_cfg["blocks_swap"] = -1
                    notes.append(f"Krea 2 在 {min_vram_gb:.1f} GB 显存（{res_px}px）下已将 bf16 降档为 int8 + blocks_to_swap=-1。")

    return new_cfg, env_patch, notes


def resolve_gpu_ids(gpu_device: str, active_gpus: int = 1, detected_gpus: list = None) -> list:
    """解析目标 GPU 序号列表；支持 '0,1' 显式双卡或 'auto' 自动多卡探测。"""
    raw = str(gpu_device or "auto").strip()
    if raw and raw.lower() not in ("auto", "all"):
        ids = [tok.strip() for tok in raw.split(",") if tok.strip()]
        if ids:
            return ids[: max(1, len(ids))]
    want = max(1, int(active_gpus or 1))
    gpus = detected_gpus if detected_gpus is not None else detect_local_gpus()
    nvidia_ids = [str(g["index"]) for g in (gpus or []) if g.get("kind") == "nvidia" and "index" in g]
    if len(nvidia_ids) >= want:
        return nvidia_ids[:want]
    if nvidia_ids:
        return nvidia_ids
    return [str(i) for i in range(want)] if want > 1 else ["0"]


def build_cache_commands(
    py_exe: str,
    trainer_dir: Path,
    family: str,
    toml_path: Path,
    vae_path: str,
    te_path: str,
) -> dict:
    """构建 Fizgig 两阶段离线特征缓存命令（Stage 1 VAE Latents / Stage 2 Text Encoder）。"""
    cache_script = str((Path(trainer_dir) / "src" / "fizgig" / "families" / "cache.py").resolve())
    return {
        "latents": [
            str(py_exe), "-u", cache_script,
            "--family", family,
            "--stage", "latents",
            "--dataset_config", str(toml_path),
            "--model", str(vae_path),
            "--skip_existing",
        ],
        "text": [
            str(py_exe), "-u", cache_script,
            "--family", family,
            "--stage", "text",
            "--dataset_config", str(toml_path),
            "--model", str(te_path),
        ],
    }


def build_fizgig_train_command(
    py_exe: str,
    trainer_dir: Path,
    cfg: dict,
    toml_path: Path,
    fizgig_out_dir: Path,
    *,
    share_worker_dir: Path = None,
    force_grad_ckpt: bool = False,
    resume_state_dir: Path = None,
    sample_prompts_file: Path = None,
) -> list:
    """按 Fizgig `setup_parser()` 精确契约构建单卡或 Training Share 主/从训练命令。"""
    train_script = str((Path(trainer_dir) / "src" / "fizgig" / "families" / "train.py").resolve())
    cmd = [
        str(py_exe), "-u", train_script,
        "--family", cfg["family"],
        "--dit", cfg["transformer_path"],
        "--dataset_config", str(toml_path),
        "--output_dir", str(fizgig_out_dir),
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
        "--keep_last_n_states", "2",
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
    if resume_state_dir is not None and share_worker_dir is None:
        cmd.extend(["--resume", str(resume_state_dir)])
    if share_worker_dir is not None:
        cmd.extend(["--share_worker", str(share_worker_dir)])

    if cfg.get("sample_every", 0) > 0 and sample_prompts_file is not None and Path(sample_prompts_file).is_file():
        cmd.extend([
            "--sample_prompts", str(sample_prompts_file),
            "--sample_every_n_epochs", str(cfg["sample_every"]),
            "--vae", cfg["vae_path"],
            "--text_encoder", cfg["text_encoder_path"],
            "--sample_width", str(cfg["resolution"]),
            "--sample_height", str(cfg["resolution"]),
        ])
        sp = cfg.get("speed_lora_path", "")
        if sp and Path(sp).is_file():
            cmd.extend(["--speed_lora", sp])
    return cmd


def parse_fizgig_stdout_line(line: str) -> Optional[dict]:
    """解析 Fizgig 控制台日志中的 step / loss / lr / step_time 指标。"""
    txt = str(line or "").strip()
    if not txt:
        return None
    m_ep = re.search(
        r"epoch\s+(\d+)/(\d+).*?avr_loss=([0-9]+(?:\.[0-9]+)?).*?step=(\d+)(?:.*?([0-9]+(?:\.[0-9]+)?)s/step)?(?:.*?lr=([0-9]+(?:\.[0-9]+)?(?:[eE][+-]?\d+)?))?",
        txt,
        re.IGNORECASE,
    )
    if m_ep:
        out = {
            "epoch": int(m_ep.group(1)),
            "total_epochs": int(m_ep.group(2)),
            "loss": float(m_ep.group(3)),
            "step": int(m_ep.group(4)),
        }
        if m_ep.group(5):
            out["step_time"] = float(m_ep.group(5))
        if m_ep.group(6):
            out["lr"] = float(m_ep.group(6))
        return out

    m_step = re.search(r"step\s*[=:]?\s*(\d+)(?:\s*/\s*(\d+))?", txt, re.IGNORECASE)
    m_loss = re.search(r"(?:avr_)?loss\s*[=:]\s*([0-9]+(?:\.[0-9]+)?(?:[eE][+-]?\d+)?)", txt, re.IGNORECASE)
    if m_step and m_loss:
        out = {"step": int(m_step.group(1)), "loss": float(m_loss.group(1))}
        if m_step.group(2):
            out["total_steps"] = int(m_step.group(2))
        m_lr = re.search(r"\blr\s*[=:]\s*([0-9]+(?:\.[0-9]+)?(?:[eE][+-]?\d+)?)", txt, re.IGNORECASE)
        if m_lr:
            out["lr"] = float(m_lr.group(1))
        return out
    return None


class FizgigStepLogBridge:
    """将 Fizgig `.fizgig_loss_<name>.jsonl` 与 stdout 指标实时汇总到标准 `metrics.jsonl`。"""

    def __init__(self, fizgig_step_log: Path, metrics_jsonl: Path):
        self.fizgig_step_log = Path(fizgig_step_log)
        self.metrics_jsonl = Path(metrics_jsonl)
        self.metrics_jsonl.parent.mkdir(parents=True, exist_ok=True)
        self._offset = 0
        self._emitted_steps = set()
        self._last_ts = None
        self._last_step = None
        self._lock = threading.Lock()
        self._stop_evt = threading.Event()
        self._thread = None

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run_loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_evt.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        self.flush_once()

    def _run_loop(self) -> None:
        while not self._stop_evt.is_set():
            self.flush_once()
            self._stop_evt.wait(0.8)

    def _append_row(self, step: int, epoch: int, loss: float, lr: Optional[float], step_time: Optional[float]) -> None:
        with self._lock:
            if step in self._emitted_steps:
                return
            now = time.time()
            computed_dt = step_time
            if computed_dt is None and self._last_ts is not None and self._last_step is not None and step > self._last_step:
                dt = max(0.01, now - self._last_ts)
                computed_dt = round(dt / max(1, step - self._last_step), 3)
            self._last_ts = now
            self._last_step = step
            self._emitted_steps.add(step)

            rec = {"step": int(step), "epoch": int(epoch), "loss": round(float(loss), 6)}
            if lr is not None:
                rec["lr"] = float(lr)
            if computed_dt is not None:
                rec["step_time"] = round(float(computed_dt), 3)
            with open(self.metrics_jsonl, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    def flush_once(self) -> int:
        if not self.fizgig_step_log.is_file():
            return 0
        size = self.fizgig_step_log.stat().st_size
        if size < self._offset:
            self._offset = 0
        if size == self._offset:
            return 0
        with open(self.fizgig_step_log, "rb") as f:
            f.seek(self._offset)
            chunk = f.read()
            self._offset = f.tell()
        count = 0
        for raw in chunk.decode("utf-8", errors="ignore").splitlines():
            line = raw.strip()
            if not line:
                continue
            try:
                d = json.loads(line)
                step = int(d["s"])
                epoch = int(d.get("e", 1))
                loss = float(d["l"])
                lr = float(d["lr"]) if d.get("lr") is not None else None
            except Exception:
                continue
            self._append_row(step, epoch, loss, lr, None)
            count += 1
        return count

    def feed_stdout_line(self, line: str) -> None:
        parsed = parse_fizgig_stdout_line(line)
        if not parsed or "step" not in parsed or "loss" not in parsed:
            return
        self._append_row(
            int(parsed["step"]),
            int(parsed.get("epoch", 1)),
            float(parsed["loss"]),
            parsed.get("lr"),
            parsed.get("step_time"),
        )


class PauseFlagBridge:
    """将 GUI 的 `workspace/.pause_request` 转发为 Fizgig 原生 `<fizgig_out>/.pause_requested`。"""

    def __init__(self, gui_pause_file: Path, fizgig_pause_file: Path):
        self.gui_pause_file = Path(gui_pause_file)
        self.fizgig_pause_file = Path(fizgig_pause_file)
        self._stop_evt = threading.Event()
        self._thread = None

    def start(self) -> None:
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_evt.set()
        if self._thread is not None:
            self._thread.join(timeout=1.5)

    def poll_once(self) -> bool:
        if self.gui_pause_file.is_file() and not self.fizgig_pause_file.exists():
            self.fizgig_pause_file.parent.mkdir(parents=True, exist_ok=True)
            self.fizgig_pause_file.write_text("pause", encoding="utf-8")
            print("[PauseBridge] 已转发安全暂停请求到 Fizgig 引擎，等待当前 Epoch 存盘收口...", flush=True)
            return True
        return False

    def _loop(self) -> None:
        while not self._stop_evt.is_set():
            try:
                self.poll_once()
            except Exception:
                pass
            self._stop_evt.wait(0.8)


class LocalTrainingShareCoordinator:
    """在双卡本地/云端环境中充当 Lead 与 Worker 之间的 Training Share 中继协调器。"""

    def __init__(self, fizgig_out_dir: Path, worker_dir: Path, lora_name: str, helper_name: str = "GPU 1", frac: float = 0.5):
        self.fizgig_out_dir = Path(fizgig_out_dir)
        self.worker_dir = Path(worker_dir)
        self.lora_name = str(lora_name)
        self.helper_name = str(helper_name)
        self.frac = float(frac)
        self._dispatched = set()
        self._stop_evt = threading.Event()
        self._thread = None

    def start(self) -> None:
        self.worker_dir.mkdir(parents=True, exist_ok=True)
        stop_file = self.worker_dir / "stop"
        if stop_file.exists():
            stop_file.unlink()
        self.step_once()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_evt.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        try:
            helper_file = self.fizgig_out_dir / ".helper_share.json"
            if helper_file.exists():
                helper_file.unlink()
        except OSError:
            pass
        try:
            self.worker_dir.mkdir(parents=True, exist_ok=True)
            (self.worker_dir / "stop").write_text("stop", encoding="utf-8")
        except OSError:
            pass

    @staticmethod
    def _atomic_write_json(path: Path, data: dict) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, path)

    def step_once(self) -> int:
        """刷新 `.helper_share.json` 心跳并把新的 `.helper_share/<epoch>/job.json` 投递给 worker。"""
        self.fizgig_out_dir.mkdir(parents=True, exist_ok=True)
        self._atomic_write_json(
            self.fizgig_out_dir / ".helper_share.json",
            {
                "on": True,
                "at": time.time(),
                "frac": self.frac,
                "run": self.lora_name,
                "every": 1,
                "name": self.helper_name,
            },
        )
        dispatched_now = 0
        share_root = self.fizgig_out_dir / ".helper_share"
        if not share_root.is_dir():
            return 0
        for epoch_dir in sorted(share_root.iterdir()):
            if not epoch_dir.is_dir() or epoch_dir.name in self._dispatched:
                continue
            job_src = epoch_dir / "job.json"
            start_sf = epoch_dir / "start.safetensors"
            if not job_src.is_file() or not start_sf.is_file():
                continue
            try:
                job_data = json.loads(job_src.read_text(encoding="utf-8"))
            except Exception:
                continue
            worker_job = dict(job_data)
            worker_job["start"] = str(start_sf.resolve())
            worker_job["out"] = str((epoch_dir / "theirs.safetensors").resolve())
            self._atomic_write_json(self.worker_dir / f"{epoch_dir.name}.job.json", worker_job)
            self._dispatched.add(epoch_dir.name)
            dispatched_now += 1
        return dispatched_now

    def _loop(self) -> None:
        while not self._stop_evt.is_set():
            try:
                self.step_once()
            except Exception:
                pass
            self._stop_evt.wait(1.0)


def list_fizgig_states(run_dir: Path, lora_name: str = "", manual_path: str = "") -> list:
    """检索 Fizgig 断点状态目录（包含 training_state.json 或 legacy model.safetensors），按 Epoch 升序返回 [(epoch, Path)]。"""
    candidates = []
    seen = set()

    def _check_dir(d: Path) -> None:
        try:
            rd = d.resolve()
        except OSError:
            return
        key = str(rd).lower()
        if key in seen or not rd.is_dir():
            return
        ts = rd / "training_state.json"
        legacy = rd / "model.safetensors"
        ep = None
        if ts.is_file():
            try:
                ep = int(json.loads(ts.read_text(encoding="utf-8")).get("epoch", 0))
            except Exception:
                ep = 0
        elif legacy.is_file():
            m = re.search(r"-(\d{6})-state$", rd.name)
            if m:
                ep = int(m.group(1))
        if ep is not None:
            seen.add(key)
            candidates.append((ep, rd))

    mp = str(manual_path or "").strip()
    if mp and Path(mp).is_dir():
        _check_dir(Path(mp))
        for sub in Path(mp).glob("*-state"):
            _check_dir(sub)

    out_dir = Path(run_dir) / "output"
    snap_root = out_dir / "snapshots"
    search_roots = [out_dir]
    if snap_root.is_dir():
        search_roots.extend(p for p in snap_root.iterdir() if p.is_dir())
    for sr in search_roots:
        if not sr.is_dir():
            continue
        for item in sr.glob("*-state"):
            if lora_name and not item.name.startswith(lora_name):
                continue
            _check_dir(item)

    candidates.sort(key=lambda x: (x[0], x[1].stat().st_mtime))
    return candidates


def prepare_init_state_dir(init_from_path: Path, run_dir: Path, slug: str) -> Optional[Path]:
    """当 --mode init_from 指向 .safetensors 时，将其投射为 Fizgig 原生 legacy 000000-state 供加载初始权重与全新优化器。"""
    src = Path(str(init_from_path or "").strip())
    if not src.exists():
        return None
    if src.is_dir() and ((src / "training_state.json").is_file() or (src / "model.safetensors").is_file()):
        return src
    if src.is_file() and src.suffix.lower() == ".safetensors":
        state_dir = Path(run_dir) / "init_state" / f"{slug}-000000-state"
        if state_dir.exists():
            shutil.rmtree(state_dir, ignore_errors=True)
        state_dir.mkdir(parents=True, exist_ok=True)
        _link_or_copy(src, state_dir / "model.safetensors")
        return state_dir
    return None


def _extract_epoch_from_sf(path: Path) -> int:
    m = re.search(r"-(\d{6})\.safetensors$", path.name)
    return int(m.group(1)) if m else 0


def archive_fizgig_outputs(
    fizgig_out_dir: Path,
    run_dir: Path,
    dest_dir: Path,
    lora_name: str,
    comfy_models_dir: str = "",
    copy_to_comfy: bool = False,
    quiet: bool = False,
) -> tuple:
    """将 Fizgig 输出的 LoRA .safetensors、metrics.jsonl 与 dataset.toml 归档到用户专属输出目录并按需同步至 ComfyUI。"""
    fiz_dir = Path(fizgig_out_dir)
    run_p = Path(run_dir)
    dest = Path(dest_dir)
    dest.mkdir(parents=True, exist_ok=True)

    copied = []
    latest_epoch = 0
    final_candidate = None
    epoch_candidates = []

    if fiz_dir.is_dir():
        for sf in sorted(fiz_dir.glob(f"{lora_name}*.safetensors")):
            if not sf.is_file() or sf.stat().st_size <= 0:
                continue
            target = dest / sf.name
            if sf.resolve() != target.resolve():
                shutil.copy2(sf, target)
            copied.append(target)
            ep = _extract_epoch_from_sf(sf)
            if ep > latest_epoch:
                latest_epoch = ep
            if sf.name == f"{lora_name}.safetensors":
                final_candidate = target
            else:
                epoch_candidates.append((ep, target))

    for aux_name in ("metrics.jsonl", "dataset.toml"):
        aux_src = run_p / aux_name
        if aux_src.is_file():
            aux_dst = dest / aux_name
            if aux_src.resolve() != aux_dst.resolve():
                shutil.copy2(aux_src, aux_dst)
            copied.append(aux_dst)

    if copy_to_comfy and comfy_models_dir and Path(comfy_models_dir).is_dir():
        loras_dir = Path(comfy_models_dir) / "loras"
        loras_dir.mkdir(parents=True, exist_ok=True)
        chosen = final_candidate
        if chosen is None and epoch_candidates:
            epoch_candidates.sort(key=lambda x: x[0])
            chosen = epoch_candidates[-1][1]
        if chosen is not None and chosen.is_file():
            comfy_dst = loras_dir / f"{lora_name}.safetensors"
            shutil.copy2(chosen, comfy_dst)
            copied.append(comfy_dst)
            if not quiet:
                print(f"[ComfyUI 同步] 已推送最新 LoRA 至：{comfy_dst}", flush=True)

    if not quiet and copied:
        print(f"[成品归档] 已导出 {len(copied)} 个文件至：{dest}", flush=True)
    return copied, latest_epoch


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Lohnaz Trainer · Fizgig (Anima / Krea 2) 本地单卡与双卡训练编排器")
    parser.add_argument("--version", action="version", version=f"train_fizgig_local.py {APP_VERSION}")
    parser.add_argument("--dry_config_check", action="store_true", help="仅验证图集暂存、TOML 契约与生成命令后退出")
    parser.add_argument("--family", default="anima", choices=("anima", "krea2"))
    parser.add_argument("--mode", default="fresh", choices=("fresh", "resume", "init_from"))
    parser.add_argument("--data_dir", default="")
    parser.add_argument("--subsets_manifest", default="")
    parser.add_argument("--output_dir", default="./output")
    parser.add_argument("--lora_name", default="my_anima_lora")
    parser.add_argument("--trigger_word", default="")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--steps", type=int, default=0)
    parser.add_argument("--save_every", type=int, default=2)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--alpha", type=float, default=16.0)
    parser.add_argument("--algo", default="lora", choices=("lora", "lokr"))
    parser.add_argument("--lokr_factor", type=int, default=8)
    parser.add_argument("--lr", default="1e-4")
    parser.add_argument("--optimizer", default="adamw")
    parser.add_argument("--lr_scheduler", default="constant")
    parser.add_argument("--warmup_steps", type=int, default=0)
    parser.add_argument("--grad_acc", type=int, default=1)
    parser.add_argument("--ema", default="0.98")
    parser.add_argument("--precision", default="bf16")
    parser.add_argument("--resolution", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--compile_mode", default="auto")
    parser.add_argument("--blocks_swap", type=int, default=-1)
    parser.add_argument("--transformer_path", default="")
    parser.add_argument("--text_encoder_path", default="")
    parser.add_argument("--vae_path", default="")
    parser.add_argument("--speed_lora_path", default="")
    parser.add_argument("--comfy_models_dir", default="")
    parser.add_argument("--copy_to_comfy_loras", action="store_true")
    parser.add_argument("--resume_from", default="")
    parser.add_argument("--init_from", default="")
    parser.add_argument("--gpu_device", default="auto")
    parser.add_argument("--active_gpus", type=int, default=1)
    parser.add_argument("--skip_cache", action="store_true")
    parser.add_argument("--trainer_dir", default="")
    parser.add_argument("--sample_every", type=int, default=0)
    parser.add_argument("--sample_prompt", default="")
    parser.add_argument("--simulate_vram_gb", type=float, default=0.0, help="仅测试/预检用：模拟目标 GPU 显存上限（GB）")
    parser.add_argument("--simulate_gpu_arch", default="", help="仅测试/预检用：模拟目标 GPU 架构（如 sm75 / sm89）")
    return parser


def _stream_subprocess(cmd: list, env: dict, cwd: Path, prefix: str = "", bridge: FizgigStepLogBridge = None) -> int:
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
        creationflags=_NO_WINDOW,
    )
    assert proc.stdout is not None
    for raw in iter(proc.stdout.readline, ""):
        if not raw:
            continue
        out_line = f"{prefix}{raw}" if prefix else raw
        print(out_line, end="", flush=True)
        if bridge is not None:
            bridge.feed_stdout_line(raw)
    proc.stdout.close()
    return proc.wait()


def _validate_toml_with_fizgig_sanitizer(toml_text: str, trainer_dir: Path) -> Optional[str]:
    """当环境中已安装 voluptuous 时，直接调用 Fizgig 上游 ConfigSanitizer 执行结构验真。"""
    src_dir = str((Path(trainer_dir) / "src").resolve())
    inserted = False
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)
        inserted = True
    try:
        import tomllib
        from fizgig.dataset.config import ConfigSanitizer
    except ImportError:
        return None
    finally:
        if inserted and src_dir in sys.path:
            try:
                sys.path.remove(src_dir)
            except ValueError:
                pass
    data = tomllib.loads(toml_text)
    sanitizer = ConfigSanitizer()
    sanitizer.sanitize_user_config(data)
    return "ConfigSanitizer OK"


def main(argv=None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    try:
        cfg, norm_warnings = normalize_fizgig_options(args)
        subsets = parse_subsets_input(args.data_dir, cfg["repeats"], args.subsets_manifest)
        if not subsets:
            raise ValueError("未指定有效图集目录（--data_dir 或 --subsets_manifest）")
    except Exception as exc:
        print(f"[错误] 参数校验失败：{exc}", flush=True)
        log_app_event("ERROR", f"[train_fizgig_local] 参数校验失败: {exc}")
        return 2

    trainer_dir = Path(args.trainer_dir).resolve() if str(args.trainer_dir or "").strip() else (PROJECT_ROOT / "Fizgig").resolve()
    if trainer_dir.is_dir():
        try:
            patch_res = apply_fizgig_compatibility_patches(trainer_dir)
            if patch_res.get("patched"):
                print(f"[兼容补丁] 已自动修补 Fizgig 模块: {', '.join(patch_res['patched'])}", flush=True)
        except Exception as exc:
            print(f"[警告] Fizgig 兼容补丁注入异常（已忽略并继续）: {exc}", flush=True)
    slug = safe_run_slug(cfg["lora_name"])
    run_dir = (PROJECT_ROOT / "workspace" / "fizgig_runs" / slug).resolve()
    stage_root = run_dir / "dataset_stage"
    cache_root = run_dir / "cache"
    fizgig_out_dir = run_dir / "output"
    worker_dir = run_dir / "share_worker"
    toml_path = run_dir / "dataset.toml"
    metrics_jsonl = run_dir / "metrics.jsonl"
    run_dir.mkdir(parents=True, exist_ok=True)
    fizgig_out_dir.mkdir(parents=True, exist_ok=True)

    for w in norm_warnings:
        print(f"[参数适配] {w}", flush=True)

    try:
        staged = stage_fizgig_dataset(subsets, stage_root, cache_root, trigger_word=cfg["trigger_word"])
        audit = audit_fizgig_dataset(staged, family=cfg["family"])
        toml_text = compile_fizgig_dataset_toml(staged, resolution=cfg["resolution"])
        toml_path.write_text(toml_text, encoding="utf-8")
    except Exception as exc:
        print(f"[错误] 图集暂存或 TOML 编译失败：{exc}", flush=True)
        log_app_event("ERROR", f"[train_fizgig_local] 图集暂存失败: {exc}")
        return 2

    print_banner(f"Fizgig ({cfg['family']}) 训练准备 · {cfg['lora_name']}")
    print(f"子集数量: {len(staged)} | 总图片数: {audit['total_images']} | 缺失标注: {audit['missing_captions']} | MD5重复: {audit['duplicate_images']}", flush=True)
    for w in audit["warnings"]:
        print(f"[图集体检] ⚠️ {w}", flush=True)

    gpu_ids = resolve_gpu_ids(args.gpu_device, cfg["active_gpus"])
    multi_gpu = len(gpu_ids) >= 2
    py_exe = sys.executable

    sim_vram = float(getattr(args, "simulate_vram_gb", 0.0) or 0.0)
    sim_arch = str(getattr(args, "simulate_gpu_arch", "") or "").strip()
    safeguard_env_patch = {}
    min_vram_gb = 0.0
    if not args.dry_config_check or sim_vram > 0:
        if sim_vram > 0:
            sim_gpus = [
                {"index": int(gid) if str(gid).isdigit() else idx, "kind": "nvidia", "total_gb": sim_vram, "arch": sim_arch or "sm89"}
                for idx, gid in enumerate(gpu_ids)
            ]
            cfg, safeguard_env_patch, guard_notes = plan_fizgig_vram_safeguards(cfg, detected_gpus=sim_gpus, gpu_ids=gpu_ids)
            safeguard_env_patch["FIZGIG_SIM_VRAM_GB"] = f"{sim_vram:g}"
            min_vram_gb = sim_vram
        else:
            det_gpus = detect_local_gpus()
            cfg, safeguard_env_patch, guard_notes = plan_fizgig_vram_safeguards(cfg, detected_gpus=det_gpus, gpu_ids=gpu_ids)
            sel_vals = [float(g["total_gb"]) for g in det_gpus if str(g.get("index", "")) in set(gpu_ids) and float(g.get("total_gb", 0) or 0) > 0]
            min_vram_gb = min(sel_vals) if sel_vals else (min((float(g["total_gb"]) for g in det_gpus if float(g.get("total_gb", 0) or 0) > 0), default=0.0))
        for gn in guard_notes:
            print(f"[显存护盾] {gn}", flush=True)

    force_gc = multi_gpu or (0 < min_vram_gb <= 16.0)

    resume_state_dir = None
    if cfg["mode"] == "resume":
        found = list_fizgig_states(run_dir, cfg["lora_name"], cfg["resume_from"])
        if found:
            resume_state_dir = found[-1][1]
    elif cfg["mode"] == "init_from" and cfg["init_from"]:
        resume_state_dir = prepare_init_state_dir(Path(cfg["init_from"]), run_dir, slug)

    sample_prompts_file = None
    if cfg["sample_every"] > 0 and cfg["sample_prompt"]:
        sample_prompts_file = run_dir / "sample_prompts.txt"
        sample_prompts_file.write_text(cfg["sample_prompt"] + "\n", encoding="utf-8")

    cache_cmds = build_cache_commands(py_exe, trainer_dir, cfg["family"], toml_path, cfg["vae_path"], cfg["text_encoder_path"])
    lead_cmd = build_fizgig_train_command(
        py_exe,
        trainer_dir,
        cfg,
        toml_path,
        fizgig_out_dir,
        force_grad_ckpt=force_gc,
        resume_state_dir=resume_state_dir,
        sample_prompts_file=sample_prompts_file,
    )
    worker_cmd = (
        build_fizgig_train_command(
            py_exe,
            trainer_dir,
            cfg,
            toml_path,
            fizgig_out_dir,
            share_worker_dir=worker_dir,
            force_grad_ckpt=True,
            sample_prompts_file=None,
        )
        if multi_gpu
        else None
    )

    if args.dry_config_check:
        try:
            verdict = _validate_toml_with_fizgig_sanitizer(toml_text, trainer_dir)
            if verdict:
                print(f"[TOML 校验] ✅ {verdict}", flush=True)
        except Exception as exc:
            print(f"[TOML 校验] ❌ 失败：{exc}", flush=True)
            return 2
        print(f"[Dry-Check] 目标 GPU: {gpu_ids} | 模式: {'双卡 Training Share' if multi_gpu else '单卡'}", flush=True)
        print(f"[Dry-Check] dataset.toml -> {toml_path}", flush=True)
        print(f"[Dry-Check] Stage 1 Cache: {' '.join(cache_cmds['latents'])}", flush=True)
        print(f"[Dry-Check] Stage 2 Cache: {' '.join(cache_cmds['text'])}", flush=True)
        print(f"[Dry-Check] Train Lead   : {' '.join(lead_cmd)}", flush=True)
        if worker_cmd:
            print(f"[Dry-Check] Train Worker : {' '.join(worker_cmd)}", flush=True)
        return 0

    if not is_fizgig_ready(trainer_dir):
        print(f"[错误] 未检测到完整 Fizgig 引擎目录：{trainer_dir}（缺少 src/fizgig/families/train.py）", flush=True)
        return 3

    missing_models = [
        (label, p)
        for label, p in (
            ("DiT 底模 (--transformer_path)", cfg["transformer_path"]),
            ("Text Encoder (--text_encoder_path)", cfg["text_encoder_path"]),
            ("VAE (--vae_path)", cfg["vae_path"]),
        )
        if not p or not Path(p).is_file()
    ]
    if missing_models:
        detail = "; ".join(f"{lbl}: {p or '未设置'}" for lbl, p in missing_models)
        print(f"[错误] 缺少必需模型权重文件：{detail}", flush=True)
        return 3

    base_env = os.environ.copy()
    base_env["PYTHONUNBUFFERED"] = "1"
    base_env["PYTHONIOENCODING"] = "utf-8"
    base_env["PYTHONUTF8"] = "1"
    base_env.update(get_safe_ascii_cache_env(PROJECT_ROOT, "auto"))
    base_env.update(safeguard_env_patch)
    base_env["PYTHONPATH"] = build_runtime_pythonpath(
        trainer_dir, PROJECT_ROOT, base_env.get("PYTHONPATH", ""), engine_id="fizgig"
    )
    if cfg["family"] == "anima" and not cfg["skip_cache"]:
        try:
            helper_dir = ensure_anima_helper_files()
            base_env["FIZGIG_ANIMA_HELPER_DIR"] = str(helper_dir)
            base_env["FIZGIG_LOCAL_HELPERS"] = str(helper_dir.parent)
        except Exception as exc:
            print(f"[错误] 准备 Anima 分词器辅助文件失败：{exc}", flush=True)
            log_app_event("ERROR", f"[train_fizgig_local] Anima helper 准备失败: {exc}")
            return 3
    else:
        default_helper = (PROJECT_ROOT / "models" / "helpers" / "anima_diffusers").resolve()
        if default_helper.is_dir():
            base_env.setdefault("FIZGIG_ANIMA_HELPER_DIR", str(default_helper))
            base_env.setdefault("FIZGIG_LOCAL_HELPERS", str(default_helper.parent))

    gui_pause_file = PROJECT_ROOT / "workspace" / ".pause_request"
    fizgig_pause_file = fizgig_out_dir / ".pause_requested"
    for pf in (gui_pause_file, fizgig_pause_file):
        try:
            if pf.exists():
                pf.unlink()
        except OSError:
            pass

    if not cfg["skip_cache"]:
        print_banner("Stage 1 & 2 · 离线特征缓存 (Latents + Text Embeddings)")
        if multi_gpu:
            results = {}

            def _run_cache_stage(stage_key: str, gpu_id: str) -> None:
                c_env = dict(base_env)
                c_env["CUDA_VISIBLE_DEVICES"] = gpu_id
                results[stage_key] = _stream_subprocess(
                    cache_cmds[stage_key], c_env, trainer_dir, prefix=f"[Cache:{stage_key}@GPU{gpu_id}] "
                )

            t_lat = threading.Thread(target=_run_cache_stage, args=("latents", gpu_ids[0]), daemon=True)
            t_txt = threading.Thread(target=_run_cache_stage, args=("text", gpu_ids[1]), daemon=True)
            t_lat.start()
            t_txt.start()
            t_lat.join()
            t_txt.join()
            for stg in ("latents", "text"):
                if results.get(stg, 1) != 0:
                    print(f"[错误] 缓存阶段 {stg} 失败（Exit={results.get(stg)}）", flush=True)
                    return int(results.get(stg) or 1)
        else:
            c_env = dict(base_env)
            c_env["CUDA_VISIBLE_DEVICES"] = gpu_ids[0]
            for stg in ("latents", "text"):
                rc = _stream_subprocess(cache_cmds[stg], c_env, trainer_dir, prefix=f"[Cache:{stg}] ")
                if rc != 0:
                    print(f"[错误] 缓存阶段 {stg} 失败（Exit={rc}）", flush=True)
                    return rc

    if cfg["mode"] == "fresh" and metrics_jsonl.is_file():
        try:
            metrics_jsonl.unlink()
        except OSError:
            pass

    step_log_path = fizgig_out_dir / f".fizgig_loss_{cfg['lora_name']}.jsonl"
    bridge = FizgigStepLogBridge(step_log_path, metrics_jsonl)
    pause_bridge = PauseFlagBridge(gui_pause_file, fizgig_pause_file)
    coordinator = (
        LocalTrainingShareCoordinator(fizgig_out_dir, worker_dir, cfg["lora_name"], helper_name=f"GPU {gpu_ids[1]}")
        if multi_gpu
        else None
    )

    bridge.start()
    pause_bridge.start()
    if coordinator is not None:
        coordinator.start()

    rc_lead = 1
    worker_thread = None
    try:
        print_banner(
            f"Stage 3 · 启动 Fizgig 训练 ({'双卡 Training Share: GPU ' + ','.join(gpu_ids) if multi_gpu else '单卡 GPU ' + gpu_ids[0]})"
        )
        lead_env = dict(base_env)
        lead_env["CUDA_VISIBLE_DEVICES"] = gpu_ids[0]

        if multi_gpu and worker_cmd is not None:
            worker_env = dict(base_env)
            worker_env["CUDA_VISIBLE_DEVICES"] = gpu_ids[1]

            def _run_worker() -> None:
                _stream_subprocess(worker_cmd, worker_env, trainer_dir, prefix=f"[Worker@GPU{gpu_ids[1]}] ")

            worker_thread = threading.Thread(target=_run_worker, daemon=True)
            worker_thread.start()

        rc_lead = _stream_subprocess(lead_cmd, lead_env, trainer_dir, bridge=bridge)
    finally:
        if coordinator is not None:
            coordinator.stop()
        if worker_thread is not None:
            worker_thread.join(timeout=15.0)
        pause_bridge.stop()
        bridge.stop()

    dest_dir = Path(cfg["output_dir"] or str(PROJECT_ROOT / "output")).resolve() / safe_run_slug(cfg["lora_name"])
    archive_fizgig_outputs(
        fizgig_out_dir,
        run_dir,
        dest_dir,
        cfg["lora_name"],
        comfy_models_dir=cfg["comfy_models_dir"],
        copy_to_comfy=cfg["copy_to_comfy_loras"],
        quiet=False,
    )
    log_app_event("INFO", f"[train_fizgig_local] finished rc={rc_lead} family={cfg['family']} lora={cfg['lora_name']}")
    return int(rc_lead)


if __name__ == "__main__":
    raise SystemExit(main())
