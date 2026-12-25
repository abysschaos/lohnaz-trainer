"""Tab 3 (📦 底模与框架): Base model scan/HF download, cross-PC Python reuse/bootstrap/doctor, and KohakuMossTrainer manager."""

import tkinter as tk
from tkinter import ttk

from core.config_store import open_in_explorer
from .theme import PALETTE
from .widgets import FlatButton, HoverTooltip, ScrollableFrame, create_file_picker_block


def build_models_tab(parent, app) -> ScrollableFrame:
    """构建 Tab 3【📦 底模与框架】面板并返回其 ScrollableFrame。"""
    c = PALETTE
    scroll = ScrollableFrame(parent, bg=c["card_bg"])
    scroll.pack(fill=tk.BOTH, expand=True)
    body = scroll.content

    # ==================== 1. 三核心底模寻址与一键拉取卡 ====================
    model_card = tk.Frame(body, bg=c["bg_dark"], highlightbackground=c["input_bg"], highlightthickness=1, padx=10, pady=8)
    model_card.pack(fill=tk.X, pady=(0, 8))

    mdl_hdr = tk.Frame(model_card, bg=c["bg_dark"])
    mdl_hdr.pack(fill=tk.X, pady=(0, 5))
    tk.Label(
        mdl_hdr,
        text="📦 底层大模型路径 (零拷贝直连 ComfyUI / extra_model_paths / ./models)",
        bg=c["bg_dark"],
        fg=c["accent_blue"],
        font=(c["font_family"], 9, "bold"),
    ).pack(side=tk.LEFT)

    btn_dl_models = FlatButton(
        mdl_hdr,
        text="⬇️ 拉取缺失底模",
        bg=c["input_bg"],
        fg=c["accent_peach"],
        font=(c["font_family"], 8, "bold"),
        padx=8,
        pady=3,
        command=app.open_model_download_dialog,
    )
    btn_dl_models.pack(side=tk.RIGHT, padx=(4, 0))
    HoverTooltip(btn_dl_models, "从 Hugging Face 或国内镜像 hf-mirror.com 断点续传下载当前引擎缺失的底座权重到 ./models。")

    FlatButton(
        mdl_hdr,
        text="🔍 自动扫描底模",
        bg=c["input_bg"],
        fg=c["accent_green"],
        font=(c["font_family"], 8, "bold"),
        padx=8,
        pady=3,
        command=lambda: app.auto_scan_models(silent=False),
    ).pack(side=tk.RIGHT)

    scan_lbl = tk.Label(
        model_card,
        textvariable=app.var_model_scan_stat,
        bg=c["card_bg"],
        fg=c["accent_green"],
        font=(c["font_family"], 8),
        anchor="w",
        justify=tk.LEFT,
        padx=8,
        pady=5,
        wraplength=560,
    )
    scan_lbl.pack(fill=tk.X, pady=(0, 6))
    scroll.register_wrap_label(scan_lbl)

    model_pick_wrap = tk.Frame(model_card, bg=c["card_bg"], padx=8, pady=6)
    model_pick_wrap.pack(fill=tk.X)
    app.model_slots_container = model_pick_wrap
    app.model_slot_widgets = {}
    rebuild_model_slots_ui(app)

    # ==================== 2. 独立隔离运行环境安装与硬件诊断卡 ====================
    env_card = tk.Frame(body, bg=c["bg_dark"], highlightbackground=c["input_bg"], highlightthickness=1, padx=10, pady=8)
    env_card.pack(fill=tk.X, pady=(0, 8))

    env_hdr = tk.Frame(env_card, bg=c["bg_dark"])
    env_hdr.pack(fill=tk.X, pady=(0, 5))
    tk.Label(
        env_hdr,
        text="🐍 独立隔离运行环境管理与硬件诊断（引擎间严格物理隔离）",
        bg=c["bg_dark"],
        fg=c["accent_blue"],
        font=(c["font_family"], 9, "bold"),
    ).pack(side=tk.LEFT)

    btn_doctor = FlatButton(
        env_hdr,
        text="🩺 硬件诊断 (Doctor)",
        bg=c["input_bg"],
        fg=c["accent_yellow"],
        font=(c["font_family"], 8, "bold"),
        padx=7,
        pady=3,
        command=app.run_hardware_doctor_dialog,
    )
    btn_doctor.pack(side=tk.RIGHT, padx=(4, 0))
    HoverTooltip(btn_doctor, "异步检查当前引擎独立环境的 GPU、PyTorch、算子与编译器状态（带中文实战建议）。")

    btn_boot = FlatButton(
        env_hdr,
        text="⚡ 一键安装独立环境",
        bg=c["input_bg"],
        fg=c["accent_peach"],
        font=(c["font_family"], 8, "bold"),
        padx=7,
        pady=3,
        command=app.run_runtime_bootstrap_dialog,
    )
    btn_boot.pack(side=tk.RIGHT, padx=(4, 0))
    HoverTooltip(btn_boot, "自动通过 uv 为当前引擎创建物理独立 venv 并安装专版 PyTorch 与依赖（或切换纯云端轻量模式）。")

    env_stat_lbl = tk.Label(
        env_card,
        textvariable=app.var_train_env_stat,
        bg=c["card_bg"],
        fg=c["text_main"],
        font=(c["font_family"], 8),
        anchor="w",
        justify=tk.LEFT,
        padx=8,
        pady=5,
        wraplength=560,
    )
    env_stat_lbl.pack(fill=tk.X, pady=(0, 6))
    scroll.register_wrap_label(env_stat_lbl)

    env_row = tk.Frame(env_card, bg=c["card_bg"], padx=8, pady=6)
    env_row.pack(fill=tk.X)
    env_row.columnconfigure(1, weight=1)

    ttk.Label(env_row, text="训练 Python:").grid(row=0, column=0, sticky="w", padx=(0, 6), pady=2)
    train_py_entry = tk.Entry(
        env_row,
        textvariable=app.var_train_python,
        bg=c["input_bg"],
        fg=c["text_main"],
        readonlybackground=c["input_bg"],
        state="readonly",
        relief=tk.FLAT,
        font=("Consolas", 8),
    )
    train_py_entry.grid(row=0, column=1, sticky="ew", padx=(0, 10), pady=2)
    HoverTooltip(
        train_py_entry,
        "由【⚡ 一键安装独立环境】自动托管的当前引擎项目内独立 venv（只读，禁止跨引擎或外部整合包混用）。",
    )

    ttk.Label(env_row, text="训练显卡:").grid(row=0, column=2, sticky="w", padx=(0, 6), pady=2)
    app.cb_gpu_device = ttk.Combobox(
        env_row,
        textvariable=app.var_gpu_device,
        values=["auto"],
        state="readonly",
        width=22,
    )
    app.cb_gpu_device.grid(row=0, column=3, sticky="e", pady=2)
    HoverTooltip(app.cb_gpu_device, "多显卡机器可指定物理 GPU 索引（自动配合 CUDA_DEVICE_ORDER=PCI_BUS_ID），避免亮机卡与算力卡序错位。")

    # ==================== 3. 底层训练核心引擎管理卡 ====================
    trainer_card = tk.Frame(body, bg=c["bg_dark"], highlightbackground=c["input_bg"], highlightthickness=1, padx=10, pady=8)
    trainer_card.pack(fill=tk.X, pady=(0, 6))

    trn_hdr = tk.Frame(trainer_card, bg=c["bg_dark"])
    trn_hdr.pack(fill=tk.X, pady=(0, 6))
    tk.Label(
        trn_hdr,
        textvariable=app.var_engine_card_title,
        bg=c["bg_dark"],
        fg=c["accent_blue"],
        font=(c["font_family"], 9, "bold"),
    ).pack(side=tk.LEFT)

    app.btn_open_native_workbench = FlatButton(
        trn_hdr,
        text="🛠️ 原生工作台",
        bg=c["input_bg"],
        fg=c["accent_purple"],
        font=(c["font_family"], 8, "bold"),
        padx=7,
        pady=3,
        command=app.open_native_workbench,
    )
    HoverTooltip(app.btn_open_native_workbench, "打开当前引擎自带的高级原生工作台（如 Repair Studio / LoRA Royale 等）。")

    for text, fg, cmd in (
        ("🌐 GitHub", c["text_sub"], app.open_trainer_github),
        ("📂 目录", c["accent_green"], app.open_trainer_folder),
        ("🔧 补丁修复", c["accent_yellow"], app.patch_trainer_manually),
    ):
        FlatButton(
            trn_hdr,
            text=text,
            bg=c["input_bg"],
            fg=fg,
            font=(c["font_family"], 8),
            padx=7,
            pady=3,
            command=cmd,
        ).pack(side=tk.RIGHT, padx=(4, 0))

    trn_body = tk.Frame(trainer_card, bg=c["card_bg"], padx=8, pady=6)
    trn_body.pack(fill=tk.X)

    FlatButton(
        trn_body,
        text="⬇️ 一键安装 / 同步引擎",
        bg=c["accent_blue"],
        fg=c["on_accent"],
        font=(c["font_family"], 8, "bold"),
        padx=10,
        pady=5,
        command=app.download_or_clone_trainer,
    ).pack(side=tk.RIGHT, padx=(8, 0))

    trn_stat_lbl = tk.Label(
        trn_body,
        textvariable=app.var_trainer_status,
        bg=c["card_bg"],
        fg=c["accent_green"],
        font=(c["font_family"], 8),
        anchor="w",
        justify=tk.LEFT,
        wraplength=400,
    )
    trn_stat_lbl.pack(side=tk.LEFT, fill=tk.X, expand=True)
    scroll.register_wrap_label(trn_stat_lbl)

    app.btn_open_native_workbench._pack_parent_ref = trn_hdr
    return scroll


def rebuild_model_slots_ui(app) -> None:
    """根据当前激活 EngineAdapter.get_model_slots() 动态构建底模文件选择器。"""
    container = getattr(app, "model_slots_container", None)
    if container is None:
        return
    for child in list(container.winfo_children()):
        child.destroy()
    app.model_slot_widgets = {}

    for slot in app.active_adapter.get_model_slots():
        var = app.get_model_slot_var(slot.config_key, create=True)
        shared_hint = f" · 共享资产: {slot.shared_asset_id}" if slot.shared_asset_id else ""
        req_hint = "必选" if slot.required else "可选"
        title = f"{slot.label} [{req_hint}{shared_hint}]:"
        folder_rel = f"models/{slot.category}"
        create_file_picker_block(
            container,
            title,
            var,
            f"选择 {slot.label}",
            folder_rel,
            open_in_explorer,
        )
        app.model_slot_widgets[slot.slot_key] = var
