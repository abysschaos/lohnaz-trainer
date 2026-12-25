"""Hugging Face & CN mirror resumable downloader for MOSS-Image Transformer, Qwen3.5-9B TE, and FLUX.2 VAE."""

from concurrent.futures import ThreadPoolExecutor
import os
import urllib.error
import urllib.request
from pathlib import Path

from .config_store import PROJECT_ROOT
from .wheel_cache import download_file_resumable, format_bytes_human, probe_url_size

MODEL_CATALOG = {
    "heal_int8": {
        "model_family": "moss",
        "shared_asset_id": "moss_heal_int8",
        "category": "diffusion_models",
        "repo_id": "KBlueLeaf/MOSS-Image-heal",
        "remote_path": "comfyui/moss_image_heal_int8_convrot.safetensors",
        "filename": "moss_image_heal_int8_convrot.safetensors",
        "size_hint": "~5.8 GB",
        "label": "MOSS-Image-heal INT8 (推荐 6G~16G)",
    },
    "heal_bf16": {
        "model_family": "moss",
        "shared_asset_id": "moss_heal_bf16",
        "category": "diffusion_models",
        "repo_id": "KBlueLeaf/MOSS-Image-heal",
        "remote_path": "comfyui/moss_image_heal_bf16.safetensors",
        "filename": "moss_image_heal_bf16.safetensors",
        "size_hint": "~10.0 GB",
        "label": "MOSS-Image-heal BF16 (24G+/FP8微调推荐)",
    },
    "base_int8": {
        "model_family": "moss",
        "shared_asset_id": "moss_base_int8",
        "category": "diffusion_models",
        "repo_id": "Comfy-Org/MOSS-Image",
        "remote_path": "diffusion_models/moss_image_base_int8_convrot.safetensors",
        "filename": "moss_image_base_int8_convrot.safetensors",
        "size_hint": "~5.8 GB",
        "label": "MOSS-Image-Base INT8",
    },
    "base_bf16": {
        "model_family": "moss",
        "shared_asset_id": "moss_base_bf16",
        "category": "diffusion_models",
        "repo_id": "Comfy-Org/MOSS-Image",
        "remote_path": "diffusion_models/moss_image_base_bf16.safetensors",
        "filename": "moss_image_base_bf16.safetensors",
        "size_hint": "~10.0 GB",
        "label": "MOSS-Image-Base BF16",
    },
    "te_int8": {
        "model_family": "moss",
        "shared_asset_id": "qwen3_5_9b_int8",
        "category": "text_encoders",
        "repo_id": "Comfy-Org/MOSS-Image",
        "remote_path": "text_encoders/qwen3.5_9b_int8_convrot.safetensors",
        "filename": "qwen3.5_9b_int8_convrot.safetensors",
        "size_hint": "~9.7 GB",
        "label": "Qwen3.5-9B INT8 (省内存推荐)",
    },
    "te_bf16": {
        "model_family": "moss",
        "shared_asset_id": "qwen3_5_9b_bf16",
        "category": "text_encoders",
        "repo_id": "Comfy-Org/MOSS-Image",
        "remote_path": "text_encoders/qwen3.5_9b_bf16.safetensors",
        "filename": "qwen3.5_9b_bf16.safetensors",
        "size_hint": "~18.0 GB",
        "label": "Qwen3.5-9B BF16 (32G+ 内存首选)",
    },
    "vae_small": {
        "model_family": "moss",
        "shared_asset_id": "flux2_vae_small",
        "category": "vae",
        "repo_id": "Comfy-Org/MOSS-Image",
        "remote_path": "vae/flux2-vae_small.safetensors",
        "filename": "flux2-vae_small.safetensors",
        "size_hint": "~168 MB",
        "label": "FLUX.2 VAE Small (必需，约 168 MB)",
    },
    # ==================== Anima (2B) ====================
    "anima_base_bf16": {
        "model_family": "anima",
        "shared_asset_id": "anima_base_v1",
        "category": "diffusion_models",
        "repo_id": "circlestone-labs/Anima",
        "remote_path": "split_files/diffusion_models/anima-base-v1.0.safetensors",
        "filename": "anima-base-v1.0.safetensors",
        "size_hint": "~4.18 GB",
        "label": "Anima Base v1.0 DiT (~4.18 GB)",
    },
    "anima_te_qwen3_06b": {
        "model_family": "anima",
        "shared_asset_id": "qwen_3_06b_base",
        "category": "text_encoders",
        "repo_id": "circlestone-labs/Anima",
        "remote_path": "split_files/text_encoders/qwen_3_06b_base.safetensors",
        "filename": "qwen_3_06b_base.safetensors",
        "size_hint": "~1.19 GB",
        "label": "Qwen3-0.6B Base 文本编码器 (~1.19 GB)",
    },
    "anima_turbo_lora": {
        "model_family": "anima",
        "shared_asset_id": "anima_turbo_lora",
        "category": "loras",
        "repo_id": "circlestone-labs/Anima-Official-LoRAs",
        "remote_path": "anima-turbo-lora-v0.2.safetensors",
        "filename": "anima-turbo-lora-v0.2.safetensors",
        "size_hint": "~0.2 GB",
        "label": "Anima Turbo 预览加速 LoRA (可选)",
        "optional": True,
    },
    # ==================== Krea 2 (12.9B) ====================
    "krea2_raw_bf16": {
        "model_family": "krea2",
        "shared_asset_id": "krea2_raw_bf16",
        "category": "diffusion_models",
        "repo_id": "Comfy-Org/Krea-2",
        "remote_path": "diffusion_models/krea2_raw_bf16.safetensors",
        "filename": "krea2_raw_bf16.safetensors",
        "size_hint": "~25.9 GB",
        "label": "Krea 2 RAW BF16 DiT (~25.9 GB，加载时自动量化 INT8/NF4)",
    },
    "krea2_te_fp8": {
        "model_family": "krea2",
        "shared_asset_id": "qwen3vl_4b_fp8",
        "category": "text_encoders",
        "repo_id": "Comfy-Org/Krea-2",
        "remote_path": "text_encoders/qwen3vl_4b_fp8_scaled.safetensors",
        "filename": "qwen3vl_4b_fp8_scaled.safetensors",
        "size_hint": "~5.2 GB",
        "label": "Qwen3-VL-4B FP8 Scaled (推荐，~5.2 GB)",
    },
    "krea2_te_bf16": {
        "model_family": "krea2",
        "shared_asset_id": "qwen3vl_4b_bf16",
        "category": "text_encoders",
        "repo_id": "Comfy-Org/Krea-2",
        "remote_path": "text_encoders/qwen3vl_4b_bf16.safetensors",
        "filename": "qwen3vl_4b_bf16.safetensors",
        "size_hint": "~8.88 GB",
        "label": "Qwen3-VL-4B BF16 (高内存可选，~8.88 GB)",
    },
    "krea2_turbo_lora": {
        "model_family": "krea2",
        "shared_asset_id": "krea2_turbo_lora",
        "category": "loras",
        "repo_id": "Comfy-Org/Krea-2",
        "remote_path": "loras/krea2_turbo_lora_rank_64_bf16.safetensors",
        "filename": "krea2_turbo_lora_rank_64_bf16.safetensors",
        "size_hint": "~0.47 GB",
        "label": "Krea 2 Turbo 8步预览 LoRA (可选)",
        "optional": True,
    },
    # ==================== 跨家族共享 VAE ====================
    "qwen_image_vae": {
        "model_family": "shared",
        "shared_asset_id": "qwen_image_vae",
        "category": "vae",
        "repo_id": "Comfy-Org/Krea-2",
        "remote_path": "vae/qwen_image_vae.safetensors",
        "filename": "qwen_image_vae.safetensors",
        "size_hint": "~0.25 GB",
        "label": "Qwen Image VAE (Anima / Krea 2 共用，~254 MB)",
    },
}

SHARED_MODEL_ASSETS = {
    "flux2_vae_small": {
        "category": "vae",
        "filename": "flux2-vae_small.safetensors",
        "shared_by": ("moss",),
        "label": "FLUX.2 VAE Small",
    },
    "qwen_image_vae": {
        "category": "vae",
        "filename": "qwen_image_vae.safetensors",
        "shared_by": ("anima", "krea2", "qwen21"),
        "label": "Qwen Image VAE（Anima / Krea 2 / Qwen-Image 2.1 共用）",
    },
}


def get_model_catalog_for_family(model_family: str = "moss") -> dict:
    """按模型家族返回可用底模声明字典（含共享组件映射；未接入家族保持 planned 占位条目）。"""
    fam = str(model_family or "moss").strip().lower()
    if not fam:
        return {}
    out = {}
    for key, meta in MODEL_CATALOG.items():
        if meta.get("model_family") == fam:
            out[key] = dict(meta)
        else:
            aid = meta.get("shared_asset_id", "")
            shared_meta = SHARED_MODEL_ASSETS.get(aid) or {}
            if fam in shared_meta.get("shared_by", ()) and meta.get("model_family") == "shared":
                item = dict(meta)
                item["model_family"] = fam
                out[key] = item

    # 对尚未完整接入具体底模目录的规划家族（如 qwen21），继续暴露共享资产 planned 占位
    if not out and fam in ("qwen21",):
        for asset_id, meta in SHARED_MODEL_ASSETS.items():
            if fam in meta.get("shared_by", ()):
                out[asset_id] = {
                    "model_family": fam,
                    "shared_asset_id": asset_id,
                    "category": meta["category"],
                    "filename": meta["filename"],
                    "repo_id": "",
                    "remote_path": "",
                    "label": meta["label"],
                    "status": "planned",
                }
    return out


def build_hf_download_urls(repo_id: str, remote_path: str, mirror_mode: str = "auto", proxy_url: str = "") -> list:
    """按直连 / HF-Mirror 国内镜像偏好生成候选下载 URL 列表。"""
    clean_repo = str(repo_id).strip().strip("/")
    clean_file = str(remote_path).strip().lstrip("/")
    hf_url = f"https://huggingface.co/{clean_repo}/resolve/main/{clean_file}"
    mirror_url = f"https://hf-mirror.com/{clean_repo}/resolve/main/{clean_file}"

    mode = str(mirror_mode or "auto").strip().lower()
    if mode == "hf_mirror":
        return [mirror_url, hf_url]
    if mode == "huggingface":
        return [hf_url, mirror_url]
    # auto: 检测到本地代理时优先官方，否则优先 hf-mirror 再回退官方
    return [hf_url, mirror_url] if str(proxy_url or "").strip() else [mirror_url, hf_url]


def _build_opener(proxy_url: str = ""):
    if str(proxy_url or "").strip():
        return urllib.request.build_opener(urllib.request.ProxyHandler({"http": proxy_url, "https": proxy_url}))
    return urllib.request.build_opener()


def _detect_hf_proxy(proxy_url: str = "") -> str:
    if str(proxy_url or "").strip():
        return str(proxy_url).strip()
    try:
        from .kaggle_bridge import detect_system_proxy_url

        return detect_system_proxy_url()
    except Exception:
        return ""


def get_model_resume_status(meta: dict, target_root: Path = PROJECT_ROOT / "models") -> dict:
    """检查单个底模在目标目录中是否已存在成品或可续传 .part 断点文件。"""
    root = Path(target_root)
    cat = str((meta or {}).get("category") or "").strip()
    fn = str((meta or {}).get("filename") or "").strip()
    dest = (root / cat / fn) if (cat and fn) else (root / fn)
    part = dest.with_name(dest.name + ".part") if fn else dest
    complete_bytes = dest.stat().st_size if (fn and dest.is_file()) else 0
    part_bytes = part.stat().st_size if (fn and part.is_file()) else 0
    return {
        "exists": complete_bytes > 1024,
        "complete_bytes": complete_bytes,
        "part_bytes": part_bytes,
        "dest": dest,
        "part": part,
    }


def probe_model_file_size(
    repo_id: str,
    remote_path: str,
    *,
    mirror_mode: str = "auto",
    hf_token: str = "",
    proxy_url: str = "",
) -> int:
    """通过 HEAD / X-Linked-Size / Range 0-0 探测 Hugging Face 或国内镜像底模的精确字节数。"""
    proxy = _detect_hf_proxy(proxy_url)
    urls = build_hf_download_urls(repo_id, remote_path, mirror_mode=mirror_mode, proxy_url=proxy)
    headers = {"User-Agent": "Lohnaz-Trainer/2.0"}
    if str(hf_token or "").strip():
        headers["Authorization"] = f"Bearer {hf_token.strip()}"
    return probe_url_size(urls, proxy_url=proxy, extra_headers=headers, timeout=15)


def download_model_file(
    repo_id: str,
    remote_path: str,
    dest_path: Path,
    *,
    mirror_mode: str = "auto",
    hf_token: str = "",
    proxy_url: str = "",
    expected_size: int = 0,
    on_progress=None,
    on_log=None,
    cancel_event=None,
) -> dict:
    """
    从 HuggingFace 或国内镜像流式下载单个底模权重（支持 .part HTTP Range 断点续传与安全取消）。
    """
    dest = Path(dest_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    exp_size = max(0, int(expected_size or 0))
    if dest.is_file() and dest.stat().st_size > 1024 and (exp_size == 0 or dest.stat().st_size == exp_size):
        sz = dest.stat().st_size
        if on_progress:
            on_progress(sz, sz, dest.name)
        return {"ok": True, "path": str(dest), "skipped": True, "bytes": sz}

    proxy = _detect_hf_proxy(proxy_url)
    urls = build_hf_download_urls(repo_id, remote_path, mirror_mode=mirror_mode, proxy_url=proxy)
    headers = {"User-Agent": "MOSS-LoRA-Trainer/1.10"}
    if str(hf_token or "").strip():
        headers["Authorization"] = f"Bearer {hf_token.strip()}"

    part_path = dest.with_name(dest.name + ".part")
    existing_bytes = part_path.stat().st_size if part_path.is_file() else 0
    if on_log and urls:
        resume_note = f" (断点续传自 {format_bytes_human(existing_bytes)})" if existing_bytes > 0 else ""
        sz_note = f" [{format_bytes_human(exp_size)}]" if exp_size > 0 else ""
        on_log(f"[底模拉取] 连接源: {urls[0]}{sz_note}{resume_note}\n")

    res = download_file_resumable(
        urls,
        dest,
        expected_size=exp_size,
        proxy_url=proxy,
        extra_headers=headers,
        on_progress=on_progress,
        on_log=on_log,
        cancel_event=cancel_event,
        chunk_size=1024 * 1024,
        max_retries=3,
        timeout=30,
    )
    if res.get("cancelled"):
        return {
            "ok": False,
            "cancelled": True,
            "error": res.get("error") or "用户已取消下载（已保存 .part 断点）",
        }
    if res.get("ok"):
        if on_log and not res.get("skipped"):
            on_log(f"[底模就绪] {dest.name} ({format_bytes_human(int(res.get('bytes') or 0))})\n")
        return {
            "ok": True,
            "path": res["path"],
            "skipped": bool(res.get("skipped")),
            "bytes": int(res.get("bytes") or 0),
        }
    return {"ok": False, "error": res.get("error") or "全部下载镜像均失败"}


def download_missing_models(
    item_keys: list,
    *,
    target_root: Path = PROJECT_ROOT / "models",
    mirror_mode: str = "auto",
    hf_token: str = "",
    proxy_url: str = "",
    on_progress=None,
    on_batch_progress=None,
    on_log=None,
    cancel_event=None,
) -> dict:
    """批量并发探测大小并按总字节精确上报进度地断点拉取缺失核心底模，返回 {ok, downloaded, errors}。"""
    slot_map = {
        "diffusion_models": "transformer",
        "text_encoders": "text_encoder",
        "vae": "vae",
        "loras": "speed_lora",
    }
    downloaded = {}
    errors = []
    root = Path(target_root)
    proxy = _detect_hf_proxy(proxy_url)

    valid_items = []
    for key in item_keys or []:
        meta = MODEL_CATALOG.get(key)
        if not meta:
            errors.append(f"未知模型目录项: {key}")
            continue
        valid_items.append({"key": key, "meta": meta, "dest": root / meta["category"] / meta["filename"], "size": 0})

    if not valid_items:
        return {"ok": len(errors) == 0, "downloaded": downloaded, "errors": errors}

    if cancel_event is not None and cancel_event.is_set():
        return {"ok": False, "cancelled": True, "downloaded": downloaded, "errors": ["用户已取消下载（已保存 .part 断点）"]}

    # 1. 并发探测每个选定底模的精确字节大小（已有完整文件直取本地大小）
    def _probe_item(entry: dict) -> int:
        dest = entry["dest"]
        if dest.is_file() and dest.stat().st_size > 1024:
            return dest.stat().st_size
        m = entry["meta"]
        return probe_model_file_size(
            m["repo_id"],
            m["remote_path"],
            mirror_mode=mirror_mode,
            hf_token=hf_token,
            proxy_url=proxy,
        )

    with ThreadPoolExecutor(max_workers=min(4, max(1, len(valid_items)))) as pool:
        sizes = list(pool.map(_probe_item, valid_items))
    for entry, sz in zip(valid_items, sizes):
        entry["size"] = max(0, int(sz or 0))

    grand_total = sum(x["size"] for x in valid_items)
    initial_got = 0
    for entry in valid_items:
        dest = entry["dest"]
        part = dest.with_name(dest.name + ".part")
        sz = entry["size"]
        if dest.is_file() and dest.stat().st_size > 1024:
            initial_got += dest.stat().st_size
        elif part.is_file():
            psz = part.stat().st_size
            initial_got += min(psz, sz) if sz > 0 else psz

    stage_hdr = (
        f"正在断点拉取缺失底模（共 {len(valid_items)} 个，总计 {format_bytes_human(grand_total)}）"
        if grand_total > 0
        else f"正在断点拉取缺失底模（共 {len(valid_items)} 个）"
    )
    if on_batch_progress:
        on_batch_progress({
            "stage": stage_hdr,
            "detail": f"已有完成/断点：{format_bytes_human(initial_got)}",
            "downloaded": initial_got,
            "total": grand_total,
            "byte_label": "已下载",
        })

    completed_bytes = 0
    n_tot = len(valid_items)
    for idx, entry in enumerate(valid_items, start=1):
        key = entry["key"]
        meta = entry["meta"]
        dest = entry["dest"]
        exp_sz = entry["size"]

        pending_base = 0
        for later in valid_items[idx:]:
            ldest = later["dest"]
            lpart = ldest.with_name(ldest.name + ".part")
            lsz = later["size"]
            if ldest.is_file() and ldest.stat().st_size > 1024:
                pending_base += ldest.stat().st_size
            elif lpart.is_file():
                psz = lpart.stat().st_size
                pending_base += min(psz, lsz) if lsz > 0 else psz

        def _item_prog(got_file: int, tot_file: int, fname: str):
            if on_progress:
                on_progress(got_file, tot_file, fname)
            if on_batch_progress:
                tot_show = grand_total
                if tot_show == 0 and tot_file > 0:
                    tot_show = completed_bytes + tot_file + pending_base
                elif tot_show > 0 and (completed_bytes + got_file + pending_base) > tot_show:
                    tot_show = completed_bytes + got_file + pending_base
                got_show = min(tot_show, completed_bytes + got_file + pending_base) if tot_show > 0 else (completed_bytes + got_file)
                f_tot_txt = format_bytes_human(tot_file) if tot_file > 0 else (meta.get("size_hint") or "未知")
                on_batch_progress({
                    "stage": stage_hdr,
                    "detail": f"[{idx}/{n_tot}] {fname} ({format_bytes_human(got_file)} / {f_tot_txt})",
                    "downloaded": got_show,
                    "total": tot_show,
                    "byte_label": "已下载",
                })

        res = download_model_file(
            meta["repo_id"],
            meta["remote_path"],
            dest,
            mirror_mode=mirror_mode,
            hf_token=hf_token,
            proxy_url=proxy,
            expected_size=exp_sz,
            on_progress=_item_prog,
            on_log=on_log,
            cancel_event=cancel_event,
        )
        if res.get("cancelled"):
            return {"ok": False, "cancelled": True, "downloaded": downloaded, "errors": [res.get("error", "")]}
        if res.get("ok"):
            slot = slot_map.get(meta["category"], key)
            downloaded[slot] = res["path"]
            downloaded[key] = res["path"]
            completed_bytes += int(res.get("bytes") or exp_sz or 0)
        else:
            errors.append(f"{meta['filename']}: {res.get('error')}")
            completed_bytes += exp_sz

    return {"ok": len(errors) == 0, "downloaded": downloaded, "errors": errors}


def _find_matching_model_file(roots: list, subdirs: tuple, exact_names: tuple, fuzzy_tokens: tuple = (), *, reject_substrings: tuple = (), warnings_out: list = None) -> str:
    """在多个模型根目录与候选子目录下按精确文件名优先、模糊关键字兜底检索 .safetensors 文件。"""
    seen_dirs = []
    for root in roots:
        rp = Path(root)
        if not rp.is_dir():
            continue
        for sd in subdirs:
            d = rp / sd if sd else rp
            if d.is_dir() and d not in seen_dirs:
                seen_dirs.append(d)
        if rp not in seen_dirs:
            seen_dirs.append(rp)

    for exact in exact_names:
        low_target = exact.lower()
        for d in seen_dirs:
            direct = d / exact
            if direct.is_file() and direct.stat().st_size > 1024:
                return str(direct.resolve())
            try:
                for hit in d.rglob(f"*{exact}*"):
                    if not hit.is_file() or hit.stat().st_size <= 1024:
                        continue
                    nl = hit.name.lower()
                    if any(bad in nl for bad in reject_substrings):
                        continue
                    if nl == low_target:
                        return str(hit.resolve())
            except Exception:
                pass

    if fuzzy_tokens:
        for d in seen_dirs:
            try:
                for hit in d.rglob("*.safetensors"):
                    if not hit.is_file() or hit.stat().st_size <= 1024:
                        continue
                    nl = hit.name.lower()
                    if any(bad in nl for bad in reject_substrings):
                        if warnings_out is not None and any(tok in nl for tok in fuzzy_tokens):
                            msg = f"已跳过不兼容权重文件：{hit.name}"
                            if msg not in warnings_out:
                                warnings_out.append(msg)
                        continue
                    if any(tok in nl for tok in fuzzy_tokens):
                        return str(hit.resolve())
            except Exception:
                pass
    return ""


def probe_models_for_family(
    model_family: str,
    saved_comfy_dir: str = "",
    *,
    prefer_bf16: bool = False,
    project_root: Path = PROJECT_ROOT,
    include_drive_scan: bool = True,
) -> dict:
    """
    跨模型家族零拷贝底模探测：
    - moss 沿用 train_local.probe_local_models 零回归
    - anima / krea2 聚合 ./models 与 discover_ai_model_roots 匹配官方权重（Krea2 自动拦截 int8_convrot TE）
    返回 {"transformer": ..., "text_encoder": ..., "vae": ..., "speed_lora": ..., "warnings": [...]}。
    """
    fam = str(model_family or "moss").strip().lower()
    if fam == "moss":
        import train_local

        found = train_local.probe_local_models(saved_comfy_dir or None, prefer_bf16_te=prefer_bf16)
        out = dict(found or {})
        out.setdefault("warnings", [])
        return out

    from .env_manager import discover_ai_model_roots

    roots = [Path(project_root) / "models"]
    for r in discover_ai_model_roots(saved_comfy_dir, include_drive_scan=include_drive_scan):
        rp = Path(r)
        if rp not in roots:
            roots.append(rp)

    warnings = []
    if fam == "anima":
        transformer = _find_matching_model_file(
            roots,
            ("diffusion_models", "unet"),
            ("anima-base-v1.0.safetensors", "anima_base_v1.0.safetensors"),
            ("anima-base", "anima_base"),
        )
        text_encoder = _find_matching_model_file(
            roots,
            ("text_encoders", "clip"),
            ("qwen_3_06b_base.safetensors", "qwen3_0.6b_base.safetensors"),
            ("qwen_3_06b", "qwen3_06b", "qwen3-0.6b"),
        )
        vae = _find_matching_model_file(
            roots,
            ("vae",),
            ("qwen_image_vae.safetensors",),
            ("qwen_image_vae",),
        )
        speed_lora = _find_matching_model_file(
            roots,
            ("loras",),
            ("anima-turbo-lora-v0.2.safetensors",),
            ("anima-turbo-lora",),
        )
        return {
            "transformer": transformer,
            "text_encoder": text_encoder,
            "vae": vae,
            "speed_lora": speed_lora,
            "warnings": warnings,
        }

    if fam == "krea2":
        transformer = _find_matching_model_file(
            roots,
            ("diffusion_models", "unet"),
            ("krea2_raw_bf16.safetensors",),
            ("krea2_raw",),
        )
        te_exact = (
            ("qwen3vl_4b_bf16.safetensors", "qwen3vl_4b_fp8_scaled.safetensors")
            if prefer_bf16
            else ("qwen3vl_4b_fp8_scaled.safetensors", "qwen3vl_4b_bf16.safetensors")
        )
        text_encoder = _find_matching_model_file(
            roots,
            ("text_encoders", "clip"),
            te_exact,
            ("qwen3vl_4b",),
            reject_substrings=("int8_convrot",),
            warnings_out=warnings,
        )
        vae = _find_matching_model_file(
            roots,
            ("vae",),
            ("qwen_image_vae.safetensors",),
            ("qwen_image_vae",),
        )
        speed_lora = _find_matching_model_file(
            roots,
            ("loras",),
            ("krea2_turbo_lora_rank_64_bf16.safetensors",),
            ("krea2_turbo_lora",),
        )
        return {
            "transformer": transformer,
            "text_encoder": text_encoder,
            "vae": vae,
            "speed_lora": speed_lora,
            "warnings": warnings,
        }

    return {"warnings": warnings}
