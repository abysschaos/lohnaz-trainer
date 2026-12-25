"""Dual low-glare theme engine (Catppuccin Mocha dark & soft daylight paper), DWM titlebar sync, and instant in-place retheming."""

import ctypes
import os
import tkinter as tk
from tkinter import ttk

DARK_PALETTE = {
    "mode": "dark",
    "bg_dark": "#181825",
    "card_bg": "#1e1e2e",
    "input_bg": "#313244",
    "surface_dim": "#242436",
    "surface_deep": "#11111b",
    "border": "#45475a",
    "tab_hover": "#252538",
    "accent_blue": "#89b4fa",
    "accent_green": "#a6e3a1",
    "accent_red": "#f38ba8",
    "accent_yellow": "#f9e2af",
    "accent_purple": "#cba6f7",
    "accent_peach": "#fab387",
    "accent_teal": "#94e2d5",
    "text_main": "#cdd6f4",
    "text_sub": "#a6adc8",
    "text_muted": "#6c7086",
    "text_bold": "#ffffff",
    "on_accent": "#11111b",
    "danger_bg": "#4a222b",
    "danger_hover": "#6b2d3a",
    "danger_pressed": "#36181f",
    "action_navy_bg": "#1e3a5f",
    "action_navy_hover": "#264b78",
    "action_navy_pressed": "#162c47",
    "console_fg": "#a6e3a1",
    "grid_line": "#24273a",
    "axis_text": "#9399b2",
    "raw_loss_line": "#587bb8",
    "font_family": "Microsoft YaHei UI",
}

# 低眩光护眼浅色纸感主题（参考 Catppuccin Latte 对比度层次，避免刺眼纯白与高饱和荧光色）
LIGHT_PALETTE = {
    "mode": "light",
    "bg_dark": "#e8ecf2",
    "card_bg": "#f4f6fa",
    "input_bg": "#dfe4ee",
    "surface_dim": "#e5e9f2",
    "surface_deep": "#eef1f6",
    "border": "#c5cddb",
    "tab_hover": "#e1e7f0",
    "accent_blue": "#2d5fa8",
    "accent_green": "#2b7a52",
    "accent_red": "#b83b4d",
    "accent_yellow": "#9a6515",
    "accent_purple": "#6b47a8",
    "accent_peach": "#b35424",
    "accent_teal": "#1e767c",
    "text_main": "#383d52",
    "text_sub": "#5c637a",
    "text_muted": "#7c849b",
    "text_bold": "#262b3d",
    "on_accent": "#f8fafc",
    "danger_bg": "#f2dce0",
    "danger_hover": "#e8c8ce",
    "danger_pressed": "#ddb3bb",
    "action_navy_bg": "#d8e4f5",
    "action_navy_hover": "#c7d8f0",
    "action_navy_pressed": "#b3c9ea",
    "console_fg": "#2f3c4f",
    "grid_line": "#d6dce8",
    "axis_text": "#677088",
    "raw_loss_line": "#6f94c9",
    "font_family": "Microsoft YaHei UI",
}

THEMES = {
    "dark": DARK_PALETTE,
    "light": LIGHT_PALETTE,
}

# 原地可变的当前激活调色板（兼容所有 `from .theme import PALETTE` 引用）
PALETTE = dict(DARK_PALETTE)


def normalize_theme_mode(mode: str) -> str:
    """将任意输入规范化为 'dark' 或 'light'。"""
    raw = str(mode or "dark").strip().lower()
    return "light" if raw in ("light", "white", "latte") else "dark"


def get_current_theme_mode() -> str:
    """返回当前全局激活的主题模式标识（'dark' 或 'light'）。"""
    return normalize_theme_mode(PALETTE.get("mode", "dark"))


def set_palette_mode(mode: str) -> dict:
    """原地切换全局 PALETTE 为暗色或护眼浅色主题，并返回 PALETTE 引用。"""
    norm = normalize_theme_mode(mode)
    target = THEMES[norm]
    PALETTE.clear()
    PALETTE.update(target)
    return PALETTE


def resolve_preset_button_bg(raw_bg: str, palette: dict = None) -> str:
    """将预设元数据里的深色底色在浅色主题下自适应映射为低对比柔和底色。"""
    c = palette if isinstance(palette, dict) else PALETTE
    bg_s = str(raw_bg or "").strip()
    if c.get("mode") == "light":
        low = bg_s.lower()
        if low == "#45475a":
            return c["border"]
        if low == "#313244":
            return c["input_bg"]
    return bg_s or c["input_bg"]


def build_color_remap(old_mode: str, new_mode: str) -> dict:
    """构造旧主题到新主题的十六进制颜色映射表（供原地无闪烁换肤复用）。"""
    src_mode = normalize_theme_mode(old_mode)
    dst_mode = normalize_theme_mode(new_mode)
    src = THEMES[src_mode]
    dst = THEMES[dst_mode]
    cmap = {}
    for key, sval in src.items():
        if key in ("mode", "font_family"):
            continue
        if isinstance(sval, str) and sval.startswith("#") and len(sval) == 7:
            dval = dst.get(key)
            if isinstance(dval, str) and dval.startswith("#"):
                cmap[sval.lower()] = dval
    # 兼容历史硬编码预设与交互状态色
    if src_mode == "dark" and dst_mode == "light":
        cmap.setdefault("#45475a", dst["border"])
        cmap.setdefault("#313244", dst["input_bg"])
        cmap.setdefault("#52556b", dst["tab_hover"])
        cmap.setdefault("#5c202a", dst["danger_bg"])
        cmap.setdefault("#5a232e", dst["danger_bg"])
        cmap.setdefault("#7a2936", dst["danger_hover"])
        cmap.setdefault("#3d141b", dst["danger_pressed"])
        cmap.setdefault("#9399b2", dst["text_muted"])
        cmap.setdefault("#749be0", dst["raw_loss_line"])
        cmap.setdefault("#bac2de", dst["text_sub"])
        cmap.setdefault("#11111b", dst["on_accent"])
    elif src_mode == "light" and dst_mode == "dark":
        cmap.setdefault(LIGHT_PALETTE["border"].lower(), "#45475a")
        cmap.setdefault(LIGHT_PALETTE["input_bg"].lower(), "#313244")
        cmap.setdefault(LIGHT_PALETTE["tab_hover"].lower(), "#252538")
    return cmap


def _safe_remap_widget_options(widget, cmap: dict) -> None:
    for opt in (
        "bg",
        "fg",
        "insertbackground",
        "selectbackground",
        "highlightbackground",
        "highlightcolor",
        "disabledforeground",
    ):
        try:
            cur = str(widget.cget(opt) or "").strip().lower()
        except Exception:
            continue
        if cur in cmap:
            try:
                widget.configure(**{opt: cmap[cur]})
            except Exception:
                pass


def retheme_widget_tree(root, old_mode: str, new_mode: str) -> None:
    """原地递归遍历并重绘整个 Tk 控件树（零销毁重建、零滚动重置、瞬时无闪烁换肤）。"""
    if root is None:
        return
    dst_mode = normalize_theme_mode(new_mode)
    cmap = build_color_remap(old_mode, dst_mode)
    new_pal = THEMES[dst_mode]

    def _walk(w):
        try:
            if not w.winfo_exists():
                return
        except Exception:
            return

        if isinstance(w, tk.Toplevel):
            apply_windows_titlebar_theme(w, dst_mode)

        cls_name = ""
        try:
            cls_name = str(w.winfo_class() or "")
        except Exception:
            pass

        if hasattr(w, "reapply_theme_colors"):
            try:
                w.reapply_theme_colors(cmap, new_pal)
            except Exception:
                pass
            # 自定义复合控件内部已自行处理，不再重复覆写自身颜色
            if cls_name in ("Frame", "Labelframe"):
                for child in w.winfo_children():
                    _walk(child)
            return

        # ttk 控件统一由 ttk.Style(root) 管理
        if not cls_name.startswith("T") or cls_name == "Text":
            _safe_remap_widget_options(w, cmap)

        rich_font = getattr(w, "_rich_text_font_family", None)
        if rich_font and cls_name == "Text":
            try:
                from .widgets import _configure_rich_text_tags

                _configure_rich_text_tags(w, rich_font)
            except Exception:
                pass

        try:
            children = w.winfo_children()
        except Exception:
            children = ()
        for child in children:
            _walk(child)

    _walk(root)


def adjust_hex_color(hex_color: str, delta: int) -> str:
    """微调 #rrggbb 十六进制颜色明暗度，用于悬停与按压无闪烁状态色生成。"""
    s = (hex_color or "").strip()
    if len(s) != 7 or not s.startswith("#"):
        return hex_color
    try:
        r = max(0, min(255, int(s[1:3], 16) + delta))
        g = max(0, min(255, int(s[3:5], 16) + delta))
        b = max(0, min(255, int(s[5:7], 16) + delta))
        return f"#{r:02x}{g:02x}{b:02x}"
    except Exception:
        return hex_color


def apply_windows_titlebar_theme(window, mode: str = None) -> None:
    """在 Windows 10/11 下为顶层窗口或弹窗同步原生 DWM 亮色/暗色标题栏。"""
    if os.name != "nt" or window is None:
        return
    eff_mode = normalize_theme_mode(mode) if mode is not None else get_current_theme_mode()
    try:
        window.update_idletasks()
        user32 = ctypes.windll.user32
        dwmapi = ctypes.windll.dwmapi
        wid = window.winfo_id()
        hwnd = user32.GetParent(wid) or user32.GetAncestor(wid, 2) or wid
        val = ctypes.c_int(0 if eff_mode == "light" else 1)
        for attr in (20, 19):
            res = dwmapi.DwmSetWindowAttribute(hwnd, attr, ctypes.byref(val), ctypes.sizeof(val))
            if res == 0:
                break
    except Exception:
        pass


def apply_windows_dark_titlebar(window) -> None:
    """兼容旧调用点：自动跟随当前激活主题应用 Windows 标题栏。"""
    apply_windows_titlebar_theme(window, mode=None)


def apply_theme(root, mode: str = "dark") -> ttk.Style:
    """配置全局暗色或护眼浅色 ttk 样式（含 Combobox/Treeview/Notebook/Button 默认态）。"""
    c = set_palette_mode(mode)
    root.configure(bg=c["bg_dark"])

    style = ttk.Style(root)
    style.theme_use("clam")
    style.configure(".", background=c["bg_dark"], foreground=c["text_main"], font=(c["font_family"], 9))
    style.configure("Card.TFrame", background=c["card_bg"])
    style.configure("TLabel", background=c["card_bg"], foreground=c["text_main"], font=(c["font_family"], 9))
    style.configure("Sub.TLabel", background=c["card_bg"], foreground=c["text_sub"], font=(c["font_family"], 8))
    style.configure(
        "Header.TLabel",
        background=c["card_bg"],
        foreground=c["accent_blue"],
        font=(c["font_family"], 10, "bold"),
    )
    style.configure("TCheckbutton", background=c["card_bg"], foreground=c["text_main"], font=(c["font_family"], 9))
    style.map(
        "TCheckbutton",
        background=[("active", c["card_bg"])],
        foreground=[("disabled", c["text_muted"]), ("active", c["text_main"])],
    )
    style.configure("TRadiobutton", background=c["card_bg"], foreground=c["text_main"], font=(c["font_family"], 9))
    style.map(
        "TRadiobutton",
        background=[("active", c["card_bg"])],
        foreground=[("disabled", c["text_muted"]), ("active", c["text_main"])],
    )

    style.configure(
        "TCombobox",
        fieldbackground=c["input_bg"],
        background=c["border"],
        foreground=c["text_main"],
        darkcolor=c["card_bg"],
        lightcolor=c["card_bg"],
        arrowcolor=c["text_main"],
        bordercolor=c["border"],
        padding=3,
        font=(c["font_family"], 9),
    )
    style.map(
        "TCombobox",
        fieldbackground=[
            ("readonly", c["input_bg"]),
            ("disabled", c["card_bg"]),
            ("focus", c["input_bg"]),
            ("active", c["input_bg"]),
        ],
        foreground=[
            ("readonly", c["text_main"]),
            ("disabled", c["text_sub"]),
            ("focus", c["text_main"]),
            ("active", c["text_main"]),
        ],
        selectbackground=[("readonly", c["input_bg"]), ("focus", c["accent_blue"])],
        selectforeground=[("readonly", c["text_main"]), ("focus", c["on_accent"])],
        background=[("readonly", c["border"]), ("active", c["accent_blue"])],
        arrowcolor=[("readonly", c["text_main"]), ("active", c["on_accent"])],
    )

    root.option_add("*TCombobox*Listbox*Background", c["input_bg"])
    root.option_add("*TCombobox*Listbox*Foreground", c["text_main"])
    root.option_add("*TCombobox*Listbox*selectBackground", c["accent_blue"])
    root.option_add("*TCombobox*Listbox*selectForeground", c["on_accent"])
    root.option_add("*TCombobox*Listbox*font", (c["font_family"], 9))

    style.configure(
        "Dark.Treeview",
        background=c["input_bg"],
        fieldbackground=c["input_bg"],
        foreground=c["text_main"],
        bordercolor=c["border"],
        rowheight=24,
        font=(c["font_family"], 8),
    )
    style.map(
        "Dark.Treeview",
        background=[("selected", c["accent_blue"])],
        foreground=[("selected", c["on_accent"])],
    )
    style.configure(
        "Dark.Treeview.Heading",
        background=c["bg_dark"],
        foreground=c["accent_blue"],
        relief="flat",
        font=(c["font_family"], 8, "bold"),
    )
    style.map("Dark.Treeview.Heading", background=[("active", c["input_bg"])])

    style.configure(
        "Dark.TNotebook",
        background=c["bg_dark"],
        borderwidth=0,
        tabmargins=[2, 4, 2, 0],
        darkcolor=c["bg_dark"],
        lightcolor=c["bg_dark"],
    )
    style.configure(
        "Dark.TNotebook.Tab",
        background=c["bg_dark"],
        foreground=c["text_sub"],
        padding=(10, 6),
        borderwidth=0,
        focuscolor="",
        font=(c["font_family"], 9),
    )
    style.map(
        "Dark.TNotebook.Tab",
        background=[("selected", c["card_bg"]), ("active", c["tab_hover"])],
        foreground=[("selected", c["accent_blue"]), ("active", c["text_main"])],
        font=[("selected", (c["font_family"], 9, "bold"))],
        focuscolor=[("focus", c["card_bg"])],
    )
    style.configure("TabContent.TFrame", background=c["card_bg"])

    root.option_add("*Button.highlightThickness", 0)
    root.option_add("*Button.borderWidth", 0)
    root.option_add("*Button.takeFocus", 0)
    root.option_add("*Button.activeBackground", c["border"])
    root.option_add("*Button.activeForeground", c["text_main"])
    return style


def apply_dark_theme(root) -> ttk.Style:
    """向后兼容入口：应用暗色主题。"""
    return apply_theme(root, mode="dark")
