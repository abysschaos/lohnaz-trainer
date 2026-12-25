"""Tab 1 (🏠 总工作台): master workbench uniting ecosystem selector, 4-step LoRA quickstart, per-engine diagnostics, and offline guides."""

import tkinter as tk
from tkinter import ttk
import webbrowser
from pathlib import Path

from core import APP_REPO
from core.config_store import PROJECT_ROOT, open_in_explorer
from .theme import PALETTE
from .widgets import FlatButton, HoverTooltip, ScrollableFrame


def _open_dir_ensured(path_str: str) -> None:
    target = Path(str(path_str or "")).expanduser()
    target.mkdir(parents=True, exist_ok=True)
    open_in_explorer(str(target))


def build_help_tab(parent, app) -> ScrollableFrame:
    """构建 Tab 1【🏠 总工作台】总览快捷工作台、生态总控、新手 4 步闭环、分引擎体检与离线手册。"""
    c = PALETTE
    scroll = ScrollableFrame(parent, bg=c["card_bg"])
    scroll.pack(fill=tk.BOTH, expand=True)
    body = scroll.content

    # ==================== 1. 训练生态、模型方案与任务总控 ====================
    eco_card = tk.Frame(body, bg=c["bg_dark"], highlightbackground=c["input_bg"], highlightthickness=1, padx=12, pady=10)
    eco_card.pack(fill=tk.X, pady=(0, 8))

    eco_hdr = tk.Frame(eco_card, bg=c["bg_dark"])
    eco_hdr.pack(fill=tk.X, pady=(0, 6))
    tk.Label(
        eco_hdr,
        text="🎯 第一步：选择训练生态（模型方案 × 训练引擎 × 任务三方绑定）",
        bg=c["bg_dark"],
        fg=c["accent_blue"],
        font=(c["font_family"], 9, "bold"),
        anchor="w",
    ).pack(side=tk.LEFT)

    FlatButton(
        eco_hdr,
        text="🗂️ 档案管理",
        bg=c["input_bg"],
        fg=c["accent_purple"],
        font=(c["font_family"], 8, "bold"),
        padx=7,
        pady=2,
        command=lambda: app.select_tab("profiles"),
    ).pack(side=tk.RIGHT, padx=(4, 0))
    FlatButton(
        eco_hdr,
        text="➕ 另存为新任务",
        bg=c["input_bg"],
        fg=c["accent_green"],
        font=(c["font_family"], 8, "bold"),
        padx=7,
        pady=2,
        command=lambda: app.open_create_profile_dialog("current"),
    ).pack(side=tk.RIGHT)

    # 三枚并排生态快捷卡（一键切换模型 + 引擎）
    eco_btn_row = tk.Frame(eco_card, bg=c["bg_dark"])
    eco_btn_row.pack(fill=tk.X, pady=(0, 6))
    app.guide_ecosystem_buttons = {}
    eco_specs = [
        ("moss", "kohaku", "🔷 MOSS-Image (5B) · Kohaku", "OpenMOSS 中文/自然语言 5B，使用独立 Kohaku 引擎"),
        ("anima", "fizgig", "🌸 Anima (2B) · Fizgig", "二次元 Danbooru 标签 2B，使用隔离 Fizgig 引擎"),
        ("krea2", "fizgig", "✨ Krea 2 (12.9B) · Fizgig", "摄影/写实高精 12.9B，使用隔离 Fizgig 引擎"),
    ]
    for idx, (fam, eng, text_lbl, tip) in enumerate(eco_specs):
        btn = FlatButton(
            eco_btn_row,
            text=text_lbl,
            bg=c["input_bg"],
            fg=c["text_main"],
            font=(c["font_family"], 8, "bold"),
            pady=6,
            command=lambda f=fam, e=eng: app.engine_ctrl.switch_engine(f, e, silent=False, changed_by="family"),
        )
        btn.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0 if idx == 0 else 6, 0))
        HoverTooltip(btn, tip)
        app.guide_ecosystem_buttons[(fam, eng)] = btn

    # 精确双向绑定下拉框（保留原 app.cb_model_family / app.cb_engine_id 属性兼容）
    sel_row = tk.Frame(eco_card, bg=c["card_bg"], padx=8, pady=6)
    sel_row.pack(fill=tk.X, pady=(0, 6))
    sel_row.columnconfigure(1, weight=1)
    sel_row.columnconfigure(3, weight=1)

    tk.Label(sel_row, text="底层模型方案:", bg=c["card_bg"], fg=c["text_sub"], font=(c["font_family"], 8, "bold")).grid(
        row=0, column=0, sticky="w", padx=(0, 6)
    )
    app.cb_model_family = ttk.Combobox(
        sel_row,
        textvariable=app.var_header_family_sel,
        values=app.engine_ctrl.get_family_display_options(),
        state="readonly",
    )
    app.cb_model_family.grid(row=0, column=1, sticky="ew", padx=(0, 12))
    app.cb_model_family.bind("<<ComboboxSelected>>", app.on_engine_selection_changed)
    HoverTooltip(
        app.cb_model_family,
        "选择底层模型方案，并自动联动兼容引擎（MOSS -> kohaku；Anima / Krea 2 -> fizgig）。切换将自动解绑旧模型任务档案。",
    )

    tk.Label(sel_row, text="底层训练引擎:", bg=c["card_bg"], fg=c["text_sub"], font=(c["font_family"], 8, "bold")).grid(
        row=0, column=2, sticky="w", padx=(0, 6)
    )
    app.cb_engine_id = ttk.Combobox(
        sel_row,
        textvariable=app.var_header_engine_sel,
        values=app.engine_ctrl.get_engine_display_options(app.active_adapter.model_family),
        state="readonly",
    )
    app.cb_engine_id.grid(row=0, column=3, sticky="ew")
    app.cb_engine_id.bind("<<ComboboxSelected>>", lambda _e: app.on_engine_selection_changed(_e, keep_family=True))
    HoverTooltip(
        app.cb_engine_id,
        "Kohaku 仅支持 MOSS-Image；Fizgig 全生态支持（Anima / Krea 2）。切换冲突时自动联动调整模型并解绑旧任务档案。",
    )

    route_lbl = tk.Label(
        eco_card,
        textvariable=app.var_guide_route_summary,
        bg=c["bg_dark"],
        fg=c["text_sub"],
        font=(c["font_family"], 8),
        anchor="w",
        justify=tk.LEFT,
        wraplength=560,
    )
    route_lbl.pack(fill=tk.X)
    scroll.register_wrap_label(route_lbl)

    # ==================== 2. 新手引导 · LoRA 四步一页快捷通道 ====================
    guide_card = tk.Frame(body, bg=c["bg_dark"], highlightbackground=c["input_bg"], highlightthickness=1, padx=12, pady=10)
    guide_card.pack(fill=tk.X, pady=(0, 8))

    tk.Label(
        guide_card,
        text="🧭 第二步：LoRA 快速起步四步通道（基础操作在本页完成，复杂调优前往对应选项卡）",
        bg=c["bg_dark"],
        fg=c["accent_blue"],
        font=(c["font_family"], 9, "bold"),
        anchor="w",
    ).pack(fill=tk.X, pady=(0, 6))

    # --- 步骤 ① 图集 ---
    step1 = tk.Frame(guide_card, bg=c["card_bg"], padx=8, pady=6)
    step1.pack(fill=tk.X, pady=(0, 5))
    s1_lbl = tk.Label(
        step1,
        textvariable=app.var_guide_step_dataset,
        bg=c["card_bg"],
        fg=c["text_main"],
        font=(c["font_family"], 8, "bold"),
        anchor="w",
        wraplength=540,
        justify=tk.LEFT,
    )
    s1_lbl.pack(fill=tk.X, pady=(0, 4))
    scroll.register_wrap_label(s1_lbl)
    s1_btns = tk.Frame(step1, bg=c["card_bg"])
    s1_btns.pack(fill=tk.X)
    for text, fg, cmd in (
        ("📂 打开图集目录放图", c["accent_green"], lambda: _open_dir_ensured(app.var_data_dir.get() or str(PROJECT_ROOT / "dataset"))),
        ("📁 选择图集文件夹", c["accent_blue"], app.browse_data_dir),
        ("⚙️ 多子集/续炼 (Tab 3)", c["text_sub"], lambda: app.select_tab("dataset")),
    ):
        FlatButton(
            s1_btns, text=text, bg=c["input_bg"], fg=fg, font=(c["font_family"], 8, "bold"), padx=8, pady=4, command=cmd
        ).pack(side=tk.LEFT, padx=(0, 6))

    # --- 步骤 ② 底模与引擎环境 ---
    step2 = tk.Frame(guide_card, bg=c["card_bg"], padx=8, pady=6)
    step2.pack(fill=tk.X, pady=(0, 5))
    s2_m_lbl = tk.Label(
        step2,
        textvariable=app.var_guide_step_models,
        bg=c["card_bg"],
        fg=c["text_main"],
        font=(c["font_family"], 8, "bold"),
        anchor="w",
        wraplength=540,
        justify=tk.LEFT,
    )
    s2_m_lbl.pack(fill=tk.X)
    scroll.register_wrap_label(s2_m_lbl)
    s2_e_lbl = tk.Label(
        step2,
        textvariable=app.var_guide_step_engine,
        bg=c["card_bg"],
        fg=c["text_sub"],
        font=(c["font_family"], 8),
        anchor="w",
        wraplength=540,
        justify=tk.LEFT,
    )
    s2_e_lbl.pack(fill=tk.X, pady=(1, 4))
    scroll.register_wrap_label(s2_e_lbl)

    s2_row1 = tk.Frame(step2, bg=c["card_bg"])
    s2_row1.pack(fill=tk.X, pady=(0, 4))
    for text, fg, cmd in (
        ("📂 打开底模目录 (models/)", c["accent_green"], lambda: _open_dir_ensured(str(PROJECT_ROOT / "models"))),
        ("🔍 扫描本地底模", c["accent_blue"], lambda: app.auto_scan_models(silent=False)),
        ("⬇️ 拉取缺失底模", c["accent_peach"], app.open_model_download_dialog),
        ("⚙️ 详细底模/框架 (Tab 4)", c["text_sub"], lambda: app.select_tab("models")),
    ):
        FlatButton(
            s2_row1, text=text, bg=c["input_bg"], fg=fg, font=(c["font_family"], 8, "bold"), padx=7, pady=4, command=cmd
        ).pack(side=tk.LEFT, padx=(0, 5))

    s2_row2 = tk.Frame(step2, bg=c["card_bg"])
    s2_row2.pack(fill=tk.X)
    for text, fg, cmd in (
        ("⬇️ 从仓库安装/同步引擎", c["accent_blue"], app.download_or_clone_trainer),
        ("⚡ 一键安装独立环境", c["accent_yellow"], app.run_runtime_bootstrap_dialog),
    ):
        FlatButton(
            s2_row2, text=text, bg=c["input_bg"], fg=fg, font=(c["font_family"], 8, "bold"), padx=7, pady=4, command=cmd
        ).pack(side=tk.LEFT, padx=(0, 5))

    # --- 步骤 ③ 快速命名、触发词与黄金预设 ---
    step3 = tk.Frame(guide_card, bg=c["card_bg"], padx=8, pady=6)
    step3.pack(fill=tk.X, pady=(0, 5))
    tk.Label(
        step3,
        text="③ 基础参数与场景预设（可直接填名并一键套用模板，进阶调参点右方前往 Tab 2）",
        bg=c["card_bg"],
        fg=c["text_main"],
        font=(c["font_family"], 8, "bold"),
        anchor="w",
    ).pack(fill=tk.X, pady=(0, 4))

    s3_grid = tk.Frame(step3, bg=c["card_bg"])
    s3_grid.pack(fill=tk.X)
    s3_grid.columnconfigure(1, weight=1)
    s3_grid.columnconfigure(3, weight=1)

    tk.Label(s3_grid, text="LoRA 名称:", bg=c["card_bg"], fg=c["text_sub"], font=(c["font_family"], 8)).grid(
        row=0, column=0, sticky="w", padx=(0, 6), pady=2
    )
    tk.Entry(
        s3_grid,
        textvariable=app.var_lora_name,
        bg=c["input_bg"],
        fg=c["text_main"],
        insertbackground=c["text_main"],
        relief=tk.FLAT,
        font=("Consolas", 9),
    ).grid(row=0, column=1, sticky="ew", padx=(0, 10), pady=2)

    tk.Label(s3_grid, text="触发词:", bg=c["card_bg"], fg=c["text_sub"], font=(c["font_family"], 8)).grid(
        row=0, column=2, sticky="w", padx=(0, 6), pady=2
    )
    tk.Entry(
        s3_grid,
        textvariable=app.var_trigger,
        bg=c["input_bg"],
        fg=c["text_main"],
        insertbackground=c["text_main"],
        relief=tk.FLAT,
        font=("Consolas", 9),
    ).grid(row=0, column=3, sticky="ew", pady=2)

    tk.Label(s3_grid, text="快速预设:", bg=c["card_bg"], fg=c["text_sub"], font=(c["font_family"], 8)).grid(
        row=1, column=0, sticky="w", padx=(0, 6), pady=(4, 2)
    )
    app.cb_guide_quick_preset = ttk.Combobox(
        s3_grid,
        textvariable=app.var_guide_quick_preset,
        values=[],
        state="readonly",
    )
    app.cb_guide_quick_preset.grid(row=1, column=1, columnspan=2, sticky="ew", padx=(0, 8), pady=(4, 2))

    s3_preset_btns = tk.Frame(s3_grid, bg=c["card_bg"])
    s3_preset_btns.grid(row=1, column=3, sticky="e", pady=(4, 2))
    FlatButton(
        s3_preset_btns,
        text="✨ 套用所选预设",
        bg=c["accent_blue"],
        fg=c["on_accent"],
        font=(c["font_family"], 8, "bold"),
        padx=8,
        pady=3,
        command=app.apply_guide_quick_preset,
    ).pack(side=tk.LEFT, padx=(0, 6))
    FlatButton(
        s3_preset_btns,
        text="🎛️ 精细超参 (Tab 2)",
        bg=c["input_bg"],
        fg=c["accent_purple"],
        font=(c["font_family"], 8, "bold"),
        padx=7,
        pady=3,
        command=lambda: app.select_tab("train"),
    ).pack(side=tk.LEFT)

    # --- 步骤 ④ 立即开炼 ---
    step4 = tk.Frame(guide_card, bg=c["card_bg"], padx=8, pady=6)
    step4.pack(fill=tk.X)
    s4_lbl = tk.Label(
        step4,
        textvariable=app.var_guide_step_launch,
        bg=c["card_bg"],
        fg=c["text_main"],
        font=(c["font_family"], 8, "bold"),
        anchor="w",
        wraplength=540,
        justify=tk.LEFT,
    )
    s4_lbl.pack(fill=tk.X, pady=(0, 4))
    scroll.register_wrap_label(s4_lbl)

    s4_btns = tk.Frame(step4, bg=c["card_bg"])
    s4_btns.pack(fill=tk.X)
    FlatButton(
        s4_btns,
        text="🚀 立即开始本机训练",
        bg=c["accent_green"],
        fg=c["on_accent"],
        font=(c["font_family"], 9, "bold"),
        padx=12,
        pady=6,
        command=app.start_training,
    ).pack(side=tk.LEFT, padx=(0, 8))
    FlatButton(
        s4_btns,
        text="☁️ 前往云端遥控 (Kaggle 双卡 T4)",
        bg=c["input_bg"],
        fg=c["accent_blue"],
        font=(c["font_family"], 8, "bold"),
        padx=10,
        pady=6,
        command=lambda: app.select_tab("cloud"),
    ).pack(side=tk.LEFT, padx=(0, 8))
    FlatButton(
        s4_btns,
        text="📂 打开输出目录",
        bg=c["input_bg"],
        fg=c["accent_peach"],
        font=(c["font_family"], 8, "bold"),
        padx=9,
        pady=6,
        command=app.open_lora_output_folder,
    ).pack(side=tk.LEFT)

    # ==================== 3. 分引擎独立环境自检中心 ====================
    diag_card = tk.Frame(body, bg=c["bg_dark"], highlightbackground=c["input_bg"], highlightthickness=1, padx=12, pady=10)
    diag_card.pack(fill=tk.X, pady=(0, 8))

    tk.Label(
        diag_card,
        text="🩺 第三步：分引擎独立环境自检中心（Kohaku 与 Fizgig 环境严格隔离，可按需单独自检或对比自检）",
        bg=c["bg_dark"],
        fg=c["accent_blue"],
        font=(c["font_family"], 9, "bold"),
        anchor="w",
    ).pack(fill=tk.X, pady=(0, 6))

    diag_row1 = tk.Frame(diag_card, bg=c["bg_dark"])
    diag_row1.pack(fill=tk.X, pady=(0, 5))
    for idx, (text, bg_key, fg_val, eng_arg) in enumerate(
        (
            ("🩺 自检 Kohaku 引擎 (MOSS)", "input_bg", c["accent_blue"], "kohaku"),
            ("🩺 自检 Fizgig 引擎 (Anima/Krea2)", "input_bg", c["accent_purple"], "fizgig"),
            ("🩺 双引擎全面对比自检", "accent_green", c["on_accent"], "all"),
        )
    ):
        FlatButton(
            diag_row1,
            text=text,
            bg=c[bg_key],
            fg=fg_val,
            font=(c["font_family"], 8, "bold"),
            pady=6,
            command=lambda target=eng_arg: app.run_quick_env_diagnostics(target),
        ).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0 if idx == 0 else 6, 0))

    diag_row2 = tk.Frame(diag_card, bg=c["bg_dark"])
    diag_row2.pack(fill=tk.X)
    FlatButton(
        diag_row2,
        text="🔬 当前引擎深度硬件诊断 (Doctor)",
        bg=c["input_bg"],
        fg=c["accent_yellow"],
        font=(c["font_family"], 8, "bold"),
        pady=5,
        command=app.run_hardware_doctor_dialog,
    ).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 6))
    FlatButton(
        diag_row2,
        text="🔄 刷新总工作台状态灯",
        bg=c["input_bg"],
        fg=c["text_main"],
        font=(c["font_family"], 8, "bold"),
        pady=5,
        command=app.refresh_onboarding_checklist,
    ).pack(side=tk.LEFT, fill=tk.X, expand=True)

    diag_row3 = tk.Frame(diag_card, bg=c["bg_dark"])
    diag_row3.pack(fill=tk.X, pady=(5, 0))
    FlatButton(
        diag_row3,
        text="📜 查看运行与报错日志",
        bg=c["input_bg"],
        fg=c["accent_blue"],
        font=(c["font_family"], 8, "bold"),
        pady=5,
        command=app.open_runtime_logs_viewer,
    ).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 6))
    FlatButton(
        diag_row3,
        text="📦 导出排障日志包 (.zip)",
        bg=c["input_bg"],
        fg=c["accent_peach"],
        font=(c["font_family"], 8, "bold"),
        pady=5,
        command=app.export_diagnostic_bundle_ui,
    ).pack(side=tk.LEFT, fill=tk.X, expand=True)

    # ==================== 4. 离线实战百科与常用目录维护 ====================
    docs_card = tk.Frame(body, bg=c["bg_dark"], highlightbackground=c["input_bg"], highlightthickness=1, padx=12, pady=10)
    docs_card.pack(fill=tk.X, pady=(0, 6))

    tk.Label(
        docs_card,
        text="📚 离线实战指南与常用目录工具 (支持 Ctrl+1~6 快捷切页)",
        bg=c["bg_dark"],
        fg=c["accent_blue"],
        font=(c["font_family"], 9, "bold"),
        anchor="w",
    ).pack(fill=tk.X, pady=(0, 6))

    doc_items = [
        ("🟢 傻瓜式入门说明书", c["accent_green"], "新手傻瓜式操作与参数手册", "docs/beginner_guide.md"),
        ("📐 全量参数全景字典", c["accent_blue"], "全量参数权威配置字典", "docs/parameter_configuration_reference.md"),
        ("🎯 超参调优与防过拟合", c["accent_purple"], "超参数调优、LoRA+ / DoRA / LoKr / Muon 实战", "docs/hyperparameter_tuning_guide.md"),
        ("🎨 ComfyUI 推理对齐指南", c["accent_yellow"], "ComfyUI 原生加载与推理排查", "docs/comfyui_inference_guide.md"),
        ("🚑 爆显存 / NaN 排障矩阵", c["accent_peach"], "常见故障排查对照表", "docs/troubleshooting_matrix.md"),
        ("📝 版本变更历史 (CHANGELOG)", c["text_main"], "版本更新日志 (CHANGELOG.md)", "CHANGELOG.md"),
    ]
    doc_grid = tk.Frame(docs_card, bg=c["bg_dark"])
    doc_grid.pack(fill=tk.X, pady=(0, 6))
    doc_grid.columnconfigure(0, weight=1)
    doc_grid.columnconfigure(1, weight=1)
    for i, (label, fg, title, rel_path) in enumerate(doc_items):
        r_idx, c_idx = divmod(i, 2)
        FlatButton(
            doc_grid,
            text=label,
            bg=c["input_bg"],
            fg=fg,
            font=(c["font_family"], 8, "bold"),
            anchor="w",
            padx=8,
            pady=5,
            command=lambda t=title, p=rel_path: app.open_doc_viewer(t, p),
        ).grid(row=r_idx, column=c_idx, sticky="ew", padx=(0 if c_idx == 0 else 6, 0), pady=(0, 4))

    def _open_engine_cfg_dir():
        ad = app._get_active_adapter() if hasattr(app, "_get_active_adapter") else app.active_adapter
        tdir = ad.get_trainer_dir(PROJECT_ROOT)
        sub = "user_data" if ad.engine_id == "fizgig" else "configs/user"
        target = tdir / sub
        open_in_explorer(str(target if target.exists() else tdir))

    folder_rows = [
        (
            ("📂 打开输出成果 (output/)", c["accent_blue"], lambda: open_in_explorer(app.var_output_dir.get() or str(PROJECT_ROOT / "output"))),
            ("📂 打开临时工作区 (workspace/)", c["accent_yellow"], lambda: open_in_explorer(str(PROJECT_ROOT / "workspace"))),
        ),
        (
            ("📂 打开当前引擎配置目录", c["accent_purple"], _open_engine_cfg_dir),
            ("📂 打开项目根目录", c["text_main"], lambda: open_in_explorer(str(PROJECT_ROOT))),
        ),
        (
            ("🌐 访问项目 GitHub 仓库", c["accent_peach"], lambda: webbrowser.open(f"https://github.com/{APP_REPO}")),
            ("🧹 清理临时工作区与空目录", c["accent_yellow"], app.clean_workspace_caches_ui),
        ),
    ]
    for left_btn, right_btn in folder_rows:
        r = tk.Frame(docs_card, bg=c["bg_dark"])
        r.pack(fill=tk.X, pady=(0, 4))
        for idx, (text, fg, cmd) in enumerate((left_btn, right_btn)):
            FlatButton(
                r,
                text=text,
                bg=c["input_bg"],
                fg=fg,
                font=(c["font_family"], 8, "bold"),
                pady=5,
                command=cmd,
            ).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0 if idx == 0 else 6, 0))

    return scroll
