"""Reusable dark-themed zero-flicker Tkinter widgets (FlatButton, ToggleButton, SegmentedSelector, HoverTooltip, ScrollableFrame)."""

import re
import time
import tkinter as tk
from tkinter import filedialog, ttk

from core.config_store import PROJECT_ROOT
from .theme import PALETTE, adjust_hex_color, apply_windows_dark_titlebar


def _smart_hover_bg(bg: str) -> str:
    """浅色底微降亮度、深色底微提亮度，用于悬停稳态背景色生成。"""
    s = (bg or "").strip()
    if len(s) == 7 and s.startswith("#"):
        try:
            lum = (int(s[1:3], 16) + int(s[3:5], 16) + int(s[5:7], 16)) / 3.0
            return adjust_hex_color(s, -12 if lum > 205 else 14)
        except Exception:
            pass
    return adjust_hex_color(s, 14)


def _smart_press_bg(bg: str) -> str:
    """为高饱和浅亮按钮微降亮度、为深底按钮微提亮度，防止按压瞬间泛白闪烁。"""
    s = (bg or "").strip()
    if len(s) == 7 and s.startswith("#"):
        try:
            lum = (int(s[1:3], 16) + int(s[3:5], 16) + int(s[5:7], 16)) / 3.0
            return adjust_hex_color(s, -22 if lum > 110 else 18)
        except Exception:
            pass
    return adjust_hex_color(s, 12)


class FlatButton(tk.Button):
    """零闪烁主题自适应扁平按钮：锁定无边框、无焦点虚线、自定义悬停与按压稳态背景色，并在状态切换/释放后可靠回弹。"""

    def __init__(self, parent, bg=None, fg=None, hover_bg=None, pressed_bg=None, **kwargs):
        c = PALETTE
        base_bg = bg or c["input_bg"]
        base_fg = fg or c["text_main"]
        self._base_bg = base_bg
        self._base_fg = base_fg
        self._hover_bg = hover_bg or _smart_hover_bg(base_bg)
        self._pressed_bg = pressed_bg or _smart_press_bg(base_bg)
        self._hovered = False

        kwargs.setdefault("relief", tk.FLAT)
        kwargs.setdefault("overrelief", tk.FLAT)
        kwargs.setdefault("bd", 0)
        kwargs.setdefault("highlightthickness", 0)
        kwargs.setdefault("takefocus", 0)
        kwargs.setdefault("cursor", "hand2")
        kwargs["bg"] = base_bg
        kwargs["fg"] = base_fg
        kwargs["activebackground"] = self._pressed_bg
        kwargs["activeforeground"] = base_fg
        super().__init__(parent, **kwargs)

        self.bind("<Enter>", self._on_enter, add="+")
        self.bind("<Leave>", self._on_leave, add="+")
        self.bind("<ButtonRelease-1>", self._on_release, add="+")

    def configure(self, cnf=None, **kw):
        res = super().configure(cnf, **kw)
        has_state = "state" in kw or (isinstance(cnf, dict) and "state" in cnf)
        if has_state:
            try:
                cur_state = str(self.cget("state"))
                if cur_state == "disabled":
                    self._hovered = False
                    super().configure(bg=self._base_bg, relief=tk.FLAT, cursor="arrow")
                else:
                    super().configure(
                        bg=self._base_bg,
                        fg=self._base_fg,
                        relief=tk.FLAT,
                        cursor="hand2",
                    )
            except Exception:
                pass
        return res

    config = configure

    def set_colors(self, bg: str, fg: str = None, hover_bg: str = None, pressed_bg: str = None):
        """运行期无闪烁更新按钮颜色（用于运行态切换与当前激活预设高亮）。"""
        self._base_bg = bg
        if fg is not None:
            self._base_fg = fg
        self._hover_bg = hover_bg or _smart_hover_bg(bg)
        self._pressed_bg = pressed_bg or _smart_press_bg(bg)
        super().configure(
            bg=self._base_bg,
            fg=self._base_fg,
            activebackground=self._pressed_bg,
            activeforeground=self._base_fg,
            relief=tk.FLAT,
        )

    def _on_enter(self, _event=None):
        self._hovered = True
        if str(self.cget("state")) != "disabled":
            super().configure(bg=self._hover_bg)

    def _on_leave(self, _event=None):
        self._hovered = False
        super().configure(bg=self._base_bg, relief=tk.FLAT)

    def _on_release(self, _event=None):
        is_disabled = str(self.cget("state")) == "disabled"
        target_bg = self._hover_bg if (self._hovered and not is_disabled) else self._base_bg
        super().configure(bg=target_bg, relief=tk.FLAT)

    def reapply_theme_colors(self, cmap: dict, _new_pal: dict):
        """原地重映射按钮底色、前景色与禁用态前景色（支持无重建实时换肤）。"""
        new_bg = cmap.get(str(self._base_bg or "").strip().lower(), self._base_bg)
        new_fg = cmap.get(str(self._base_fg or "").strip().lower(), self._base_fg)
        self.set_colors(new_bg, new_fg)
        try:
            dfg = str(self.cget("disabledforeground") or "").strip().lower()
            if dfg in cmap:
                super().configure(disabledforeground=cmap[dfg])
        except Exception:
            pass


class ToggleButton(tk.Label):
    """无闪烁胶囊式双态开关按钮（替代旧版带勾方框 Checkbutton），支持 BooleanVar 双向同步。"""

    def __init__(
        self,
        parent,
        variable: tk.BooleanVar,
        text_on: str,
        text_off: str = None,
        command=None,
        on_bg: str = None,
        on_fg: str = None,
        off_bg: str = None,
        off_fg: str = None,
        font_family: str = None,
        font_size: int = 8,
        padx: int = 10,
        pady: int = 4,
    ):
        c = PALETTE
        self.variable = variable
        self._text_on = text_on
        self._text_off = text_off if text_off is not None else text_on
        self._command = command
        self._on_bg = on_bg or c["accent_purple"]
        self._on_fg = on_fg or c["on_accent"]
        self._off_bg = off_bg or c["surface_dim"]
        self._off_fg = off_fg or c["text_sub"]
        self._font_family = font_family or c["font_family"]
        self._font_size = font_size
        self._hovered = False
        self._disabled = False
        self._disabled_text = None

        super().__init__(
            parent,
            text="",
            bg=self._off_bg,
            fg=self._off_fg,
            highlightbackground=c["border"],
            highlightthickness=1,
            cursor="hand2",
            padx=padx,
            pady=pady,
            anchor="w",
        )
        self._trace_id = self.variable.trace_add("write", lambda *_: self._refresh_visual())
        self.bind("<Button-1>", self._on_click)
        self.bind("<Enter>", self._on_enter)
        self.bind("<Leave>", self._on_leave)
        self.bind("<Destroy>", self._on_destroy)
        self._refresh_visual()

    def set_disabled(self, disabled: bool, disabled_text: str = None):
        """锁定或解锁开关控件并同步更新禁用态暗色视觉指示。"""
        self._disabled = bool(disabled)
        self._disabled_text = disabled_text
        self.configure(cursor="arrow" if self._disabled else "hand2")
        self._refresh_visual()

    def _on_destroy(self, event=None):
        if event is None or event.widget is self:
            try:
                self.variable.trace_remove("write", self._trace_id)
            except Exception:
                pass

    def _on_click(self, _event=None):
        if self._disabled:
            return
        self.variable.set(not bool(self.variable.get()))
        if self._command:
            self._command()

    def _on_enter(self, _event=None):
        self._hovered = True
        self._refresh_visual()

    def _on_leave(self, _event=None):
        self._hovered = False
        self._refresh_visual()

    def _refresh_visual(self):
        c = PALETTE
        if self._disabled:
            label = self._disabled_text or self._text_off
            self.configure(
                text=f"◌ {label}",
                bg=self._off_bg,
                fg=c["text_sub"],
                highlightbackground=c["border"],
                font=(self._font_family, self._font_size),
            )
            return
        active = bool(self.variable.get())
        if active:
            base = self._on_bg
            bg = adjust_hex_color(base, -12 if self._hovered else 0)
            self.configure(
                text=f"● {self._text_on}",
                bg=bg,
                fg=self._on_fg,
                highlightbackground=self._on_bg,
                font=(self._font_family, self._font_size, "bold"),
            )
        else:
            base = self._off_bg
            bg = _smart_hover_bg(base) if self._hovered else base
            self.configure(
                text=f"○ {self._text_off}",
                bg=bg,
                fg=c["text_main"] if self._hovered else self._off_fg,
                highlightbackground=c["border"],
                font=(self._font_family, self._font_size),
            )

    def reapply_theme_colors(self, cmap: dict, new_pal: dict):
        """原地重映射开关控件双态配色并立即刷新外观。"""
        self._on_bg = cmap.get(str(self._on_bg or "").strip().lower(), self._on_bg)
        self._on_fg = cmap.get(str(self._on_fg or "").strip().lower(), new_pal["on_accent"])
        self._off_bg = cmap.get(str(self._off_bg or "").strip().lower(), new_pal["surface_dim"])
        self._off_fg = cmap.get(str(self._off_fg or "").strip().lower(), new_pal["text_sub"])
        self._refresh_visual()


class SegmentedSelector(tk.Frame):
    """无闪烁分段按钮组（替代旧版点状 Radiobutton），与 StringVar 双向实时联动。"""

    def __init__(
        self,
        parent,
        variable: tk.StringVar,
        options: list,
        command=None,
        font_family: str = None,
        font_size: int = 8,
        padx: int = 10,
    ):
        c = PALETTE
        super().__init__(parent, bg=c["surface_deep"], highlightbackground=c["border"], highlightthickness=1, padx=2, pady=2)
        self.variable = variable
        self._items = options
        self._command = command
        self._font_family = font_family or c["font_family"]
        self._font_size = font_size
        self._segments = {}
        self._hovered_val = None

        for idx, (val, label, active_bg) in enumerate(options):
            seg = tk.Label(
                self,
                text=label,
                bg=c["card_bg"],
                fg=c["text_sub"],
                font=(self._font_family, self._font_size),
                padx=padx,
                pady=4,
                cursor="hand2",
            )
            seg.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0 if idx == 0 else 2, 0))
            seg.bind("<Button-1>", lambda _e, v=val: self.select(v))
            seg.bind("<Enter>", lambda _e, v=val: self._set_hover(v))
            seg.bind("<Leave>", lambda _e, v=val: self._clear_hover(v))
            self._segments[val] = (seg, active_bg or c["accent_blue"])

        self._trace_id = self.variable.trace_add("write", lambda *_: self._refresh_visual())
        self.bind("<Destroy>", self._on_destroy)
        self._refresh_visual()

    def _on_destroy(self, event=None):
        if event is None or event.widget is self:
            try:
                self.variable.trace_remove("write", self._trace_id)
            except Exception:
                pass

    def select(self, value: str):
        if self.variable.get() != value:
            self.variable.set(value)
        if self._command:
            self._command()

    def _set_hover(self, value: str):
        self._hovered_val = value
        self._refresh_visual()

    def _clear_hover(self, value: str):
        if self._hovered_val == value:
            self._hovered_val = None
            self._refresh_visual()

    def _refresh_visual(self):
        c = PALETTE
        cur = self.variable.get()
        for val, (seg, active_bg) in self._segments.items():
            if val == cur:
                seg.configure(bg=active_bg, fg=c["on_accent"], font=(self._font_family, self._font_size, "bold"))
            elif val == self._hovered_val:
                seg.configure(bg=c["input_bg"], fg=c["text_main"], font=(self._font_family, self._font_size))
            else:
                seg.configure(bg=c["card_bg"], fg=c["text_sub"], font=(self._font_family, self._font_size))

    def reapply_theme_colors(self, cmap: dict, new_pal: dict):
        """原地重映射分段选择器外框与各选中态强调色。"""
        self.configure(bg=new_pal["surface_deep"], highlightbackground=new_pal["border"])
        remapped = {}
        for val, (seg, active_bg) in self._segments.items():
            remapped[val] = (seg, cmap.get(str(active_bg or "").strip().lower(), new_pal["accent_blue"]))
        self._segments = remapped
        self._refresh_visual()


class HoverTooltip:
    """轻量级暗色悬浮参数说明条（延迟弹出，自动避让屏幕边界，零焦点干扰）。"""

    def __init__(self, widget, text: str, delay_ms: int = 380):
        self.widget = widget
        self.text = text
        self.delay_ms = delay_ms
        self._after_id = None
        self._tip = None

        widget.bind("<Enter>", self._schedule, add="+")
        widget.bind("<Leave>", self._hide, add="+")
        widget.bind("<ButtonPress>", self._hide, add="+")
        widget.bind("<Destroy>", self._on_destroy, add="+")

    def _schedule(self, _event=None):
        self._cancel_timer()
        if self.text:
            self._after_id = self.widget.after(self.delay_ms, self._show)

    def _cancel_timer(self):
        if self._after_id is not None:
            try:
                self.widget.after_cancel(self._after_id)
            except Exception:
                pass
            self._after_id = None

    def _show(self):
        self._after_id = None
        if self._tip or not self.widget.winfo_ismapped():
            return
        c = PALETTE
        tip = tk.Toplevel(self.widget)
        tip.wm_overrideredirect(True)
        try:
            tip.wm_attributes("-topmost", True)
        except Exception:
            pass
        lbl = tk.Label(
            tip,
            text=self.text,
            bg=c["surface_deep"],
            fg=c["text_main"],
            highlightbackground=c["border"],
            highlightthickness=1,
            font=(c["font_family"], 8),
            justify=tk.LEFT,
            wraplength=320,
            padx=9,
            pady=6,
        )
        lbl.pack()
        tip.update_idletasks()
        x = self.widget.winfo_rootx() + 12
        y = self.widget.winfo_rooty() + self.widget.winfo_height() + 4
        sw, sh = self.widget.winfo_screenwidth(), self.widget.winfo_screenheight()
        tw, th = tip.winfo_reqwidth(), tip.winfo_reqheight()
        if x + tw > sw - 12:
            x = max(12, sw - tw - 12)
        if y + th > sh - 12:
            y = max(12, self.widget.winfo_rooty() - th - 4)
        tip.wm_geometry(f"+{x}+{y}")
        self._tip = tip

    def _hide(self, _event=None):
        self._cancel_timer()
        if self._tip is not None:
            try:
                self._tip.destroy()
            except Exception:
                pass
            self._tip = None

    def _on_destroy(self, event=None):
        if event is None or event.widget is self.widget:
            self._hide()


class ScrollableFrame(tk.Frame):
    """带按需自动显隐滚动条、宽屏自适应折行与安全滚轮绑定的容器面板。"""

    def __init__(self, parent, bg=None):
        bg_color = bg or PALETTE["card_bg"]
        super().__init__(parent, bg=bg_color)
        self._wrap_labels = []
        self._vscroll_visible = False
        self._scroll_check_job = None

        self.canvas = tk.Canvas(self, bg=bg_color, highlightthickness=0)
        self.scrollbar = ttk.Scrollbar(self, orient="vertical", command=self.canvas.yview)
        self.content = tk.Frame(self.canvas, bg=bg_color, padx=8, pady=6)
        self._canvas_window = self.canvas.create_window((0, 0), window=self.content, anchor="nw")

        self.canvas.configure(yscrollcommand=self.scrollbar.set)
        self.canvas.bind("<Configure>", self._on_canvas_configure)
        self.content.bind("<Configure>", lambda _e: self.refresh_scroll_region())

        self.canvas.bind("<Enter>", self._bind_wheel)
        self.canvas.bind("<Leave>", self._unbind_wheel)
        self.content.bind("<Enter>", self._bind_wheel)
        self.bind("<Destroy>", self._on_destroy_cleanup)

        self.canvas.pack(side="left", fill="both", expand=True)

    def _on_destroy_cleanup(self, event=None):
        if event is None or event.widget is self:
            if self._scroll_check_job is not None:
                try:
                    self.after_cancel(self._scroll_check_job)
                except Exception:
                    pass
                self._scroll_check_job = None

    def register_wrap_label(self, widget):
        """注册需要随容器宽度变化自适应 wraplength 的文本标签或复选框。"""
        self._wrap_labels.append(widget)
        return widget

    def _schedule_scrollbar_check(self):
        """防抖调度滚动条显隐校验，避免布局尚未落定时的抖动与销毁后回调报错。"""
        try:
            if not self.winfo_exists():
                return
        except Exception:
            return
        if self._scroll_check_job is not None:
            return
        try:
            self._scroll_check_job = self.after_idle(self._update_scrollbar_visibility)
        except Exception:
            self._scroll_check_job = None

    def _update_scrollbar_visibility(self):
        """仅当内容总高度确实超出可视高度时显示垂直滚动条，否则彻底隐藏并归零视图。"""
        self._scroll_check_job = None
        try:
            if not self.winfo_exists() or not self.canvas.winfo_exists():
                return
            canvas_h = self.canvas.winfo_height()
            content_h = self.content.winfo_reqheight()
            if canvas_h <= 1:
                return
            need_scroll = content_h > (canvas_h + 4)
            if need_scroll:
                if not self.scrollbar.winfo_ismapped():
                    self.scrollbar.pack(side="right", fill="y")
                self._vscroll_visible = True
            else:
                if self.scrollbar.winfo_ismapped():
                    self.scrollbar.pack_forget()
                self.canvas.yview_moveto(0.0)
                self._vscroll_visible = False
        except Exception:
            pass

    def refresh_scroll_region(self):
        try:
            if not self.winfo_exists() or not self.canvas.winfo_exists():
                return
            bbox = self.canvas.bbox("all")
            if bbox:
                self.canvas.configure(scrollregion=bbox)
        except Exception:
            return
        self._schedule_scrollbar_check()

    def _on_canvas_configure(self, event):
        self.canvas.itemconfig(self._canvas_window, width=event.width)
        new_wrap = max(440, event.width - 42)
        for lbl in self._wrap_labels:
            try:
                lbl.configure(wraplength=new_wrap)
            except Exception:
                pass
        self._schedule_scrollbar_check()

    def _on_mousewheel(self, event):
        if not self._vscroll_visible or not self.canvas.winfo_ismapped():
            return
        self.canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")

    def _bind_wheel(self, _event):
        if self._vscroll_visible and self.canvas.winfo_ismapped():
            self.canvas.bind_all("<MouseWheel>", self._on_mousewheel)

    def _unbind_wheel(self, _event):
        try:
            self.canvas.unbind_all("<MouseWheel>")
        except Exception:
            pass


def create_file_picker_block(
    parent,
    label_text: str,
    var: tk.StringVar,
    browse_title: str,
    folder_path: str,
    on_open_folder,
    on_selected=None,
    filetypes=None,
):
    """防遮挡两行式文件选择器：第 1 行右侧优先放置按钮，第 2 行全宽路径输入框。"""
    c = PALETTE
    if filetypes is None:
        filetypes = [("Safetensors模型", "*.safetensors"), ("所有模型", "*.safetensors *.pt *.bin"), ("所有文件", "*.*")]

    block = tk.Frame(parent, bg=c["card_bg"])
    block.pack(fill=tk.X, pady=3)

    top_bar = tk.Frame(block, bg=c["card_bg"])
    top_bar.pack(fill=tk.X, pady=(0, 2))

    def _browse_file():
        selected = filedialog.askopenfilename(title=browse_title, filetypes=filetypes)
        if selected:
            var.set(selected)
            if on_selected:
                on_selected(selected)

    FlatButton(
        top_bar,
        text="📁 点此自选文件...",
        bg=c["accent_blue"],
        fg=c["on_accent"],
        font=(c["font_family"], 8, "bold"),
        padx=8,
        pady=2,
        command=_browse_file,
    ).pack(side=tk.RIGHT, padx=(4, 0))

    FlatButton(
        top_bar,
        text="📂 打开放置目录",
        bg=c["input_bg"],
        fg=c["accent_green"],
        font=(c["font_family"], 8),
        padx=6,
        pady=2,
        command=lambda: on_open_folder(folder_path),
    ).pack(side=tk.RIGHT)

    tk.Label(
        top_bar,
        text=label_text,
        bg=c["card_bg"],
        fg=c["text_main"],
        font=(c["font_family"], 8, "bold"),
        anchor="w",
    ).pack(side=tk.LEFT, fill=tk.X, expand=True)

    tk.Entry(
        block,
        textvariable=var,
        bg=c["input_bg"],
        fg=c["text_main"],
        insertbackground=c["text_main"],
        relief=tk.SOLID,
        bd=1,
        font=("Consolas", 8),
    ).pack(fill=tk.X, pady=(1, 2))


def create_dir_picker_block(
    parent,
    label_text: str,
    var: tk.StringVar,
    browse_cmd,
    on_open_folder,
    open_target_cmd=None,
    stat_var=None,
):
    """防遮挡两行式文件夹选择器，支持可选状态指示行。"""
    c = PALETTE
    block = tk.Frame(parent, bg=c["card_bg"])
    block.pack(fill=tk.X, pady=3)

    top_bar = tk.Frame(block, bg=c["card_bg"])
    top_bar.pack(fill=tk.X, pady=(0, 2))

    FlatButton(
        top_bar,
        text="📁 点此自选文件夹...",
        bg=c["accent_blue"],
        fg=c["on_accent"],
        font=(c["font_family"], 8, "bold"),
        padx=8,
        pady=2,
        command=browse_cmd,
    ).pack(side=tk.RIGHT, padx=(4, 0))

    target_cmd = open_target_cmd if open_target_cmd else (lambda: on_open_folder(var.get()))
    FlatButton(
        top_bar,
        text="📂 打开此目录",
        bg=c["input_bg"],
        fg=c["accent_green"],
        font=(c["font_family"], 8),
        padx=6,
        pady=2,
        command=target_cmd,
    ).pack(side=tk.RIGHT)

    tk.Label(
        top_bar,
        text=label_text,
        bg=c["card_bg"],
        fg=c["text_main"],
        font=(c["font_family"], 8, "bold"),
        anchor="w",
    ).pack(side=tk.LEFT, fill=tk.X, expand=True)

    tk.Entry(
        block,
        textvariable=var,
        bg=c["input_bg"],
        fg=c["text_main"],
        insertbackground=c["text_main"],
        relief=tk.SOLID,
        bd=1,
        font=("Consolas", 8),
    ).pack(fill=tk.X, pady=(1, 2))

    if stat_var is not None:
        tk.Label(
            block,
            textvariable=stat_var,
            bg=c["card_bg"],
            fg=c["accent_yellow"],
            font=(c["font_family"], 8),
            anchor="w",
        ).pack(fill=tk.X, pady=(0, 2))


_MD_TOKEN_RE = re.compile(r"(`[^`\n]+`|\*\*[^*\n]+\*\*|\[[^\]\n]+\]\([^)\n]+\))")


def _configure_rich_text_tags(txt: tk.Text, base_family: str) -> None:
    """配置暗色富文本渲染样式标签（分级标题、粗体、行内胶囊代码、代码块、引用、状态着色与细分割线）。"""
    c = PALETTE
    txt.tag_configure("body", foreground=c["text_main"], font=(base_family, 10), spacing1=2, spacing2=2, spacing3=3)
    txt.tag_configure("h1", foreground=c["accent_blue"], font=(base_family, 13, "bold"), spacing1=10, spacing3=5)
    txt.tag_configure("h2", foreground=c["accent_purple"], font=(base_family, 11, "bold"), spacing1=9, spacing3=4)
    txt.tag_configure("h3", foreground=c["accent_yellow"], font=(base_family, 10, "bold"), spacing1=6, spacing3=2)
    txt.tag_configure("bold", foreground=c["text_bold"], font=(base_family, 10, "bold"))
    txt.tag_configure("code_inline", foreground=c["accent_peach"], background=c["tab_hover"], font=("Consolas", 9, "bold"))
    txt.tag_configure(
        "code_block",
        foreground=c["console_fg"],
        background=c["bg_dark"],
        font=("Consolas", 9),
        lmargin1=16,
        lmargin2=16,
        rmargin=12,
        spacing1=2,
        spacing3=2,
    )
    txt.tag_configure(
        "quote",
        foreground=c["text_sub"],
        background=c["bg_dark"],
        font=(base_family, 9),
        lmargin1=14,
        lmargin2=20,
        spacing1=2,
        spacing3=2,
    )
    txt.tag_configure("bullet", foreground=c["text_main"], font=(base_family, 10), lmargin1=10, lmargin2=26, spacing1=2, spacing3=2)
    txt.tag_configure("kv_key", foreground=c["text_sub"], font=(base_family, 10))
    txt.tag_configure("kv_val", foreground=c["text_main"], font=("Consolas", 9, "bold"))
    txt.tag_configure("status_ok", foreground=c["accent_green"], font=(base_family, 10, "bold"))
    txt.tag_configure("status_warn", foreground=c["accent_yellow"], font=(base_family, 10, "bold"))
    txt.tag_configure("status_err", foreground=c["accent_red"], font=(base_family, 10, "bold"))
    txt.tag_configure("fix_hint", foreground=c["accent_teal"], font=("Consolas", 9), lmargin1=24, lmargin2=24, spacing1=1, spacing3=4)
    txt.tag_configure("link_text", foreground=c["accent_blue"], font=(base_family, 10, "underline"))
    txt.tag_configure("hr", foreground=c["border"], font=(base_family, 8), spacing1=4, spacing3=4)


def _insert_inline_formatted(txt: tk.Text, text: str, base_tag: str = "body") -> None:
    """解析单行中的 **粗体**、`代码`、[文字](URL) 并以对应富文本标签插入，彻底消除原始符号泄露。"""
    pos = 0
    for m in _MD_TOKEN_RE.finditer(text):
        if m.start() > pos:
            txt.insert(tk.END, text[pos : m.start()], (base_tag,))
        tok = m.group(0)
        if tok.startswith("`") and tok.endswith("`") and len(tok) >= 2:
            txt.insert(tk.END, f" {tok[1:-1]} ", (base_tag, "code_inline"))
        elif tok.startswith("**") and tok.endswith("**") and len(tok) >= 4:
            txt.insert(tk.END, tok[2:-2], (base_tag, "bold"))
        elif tok.startswith("[") and "](" in tok and tok.endswith(")"):
            mid = tok.rfind("](")
            label = tok[1:mid]
            url = tok[mid + 2 : -1]
            txt.insert(tk.END, label, (base_tag, "link_text"))
            if url and url != label:
                txt.insert(tk.END, f" ({url})", (base_tag, "kv_key"))
        else:
            txt.insert(tk.END, tok, (base_tag,))
        pos = m.end()
    if pos < len(text):
        txt.insert(tk.END, text[pos:], (base_tag,))


def _insert_rich_markdown(txt: tk.Text, body_text: str, base_family: str) -> None:
    """将 Markdown 文档与结构化诊断/日志文本渲染为美观、无语法符号泄露的富文本视图。"""
    txt._rich_text_font_family = base_family
    _configure_rich_text_tags(txt, base_family)
    lines = str(body_text or "").splitlines()
    in_code_block = False
    tbl_sep_re = re.compile(r"^\s*\|?(?:\s*:?-{2,}:?\s*\|)+\s*:?-{2,}:?\s*\|?\s*$")
    sec_banner_re = re.compile(r"^\s*(?:---+|===+)\s*(.+?)\s*(?:---+|===+)\s*$")
    pure_hr_re = re.compile(r"^\s*(?:-{3,}|={3,}|\*{3,})\s*$")

    for raw_line in lines:
        line = raw_line.rstrip("\r")
        stripped = line.strip()

        if stripped.startswith("```"):
            in_code_block = not in_code_block
            continue

        if in_code_block:
            txt.insert(tk.END, f"  {line}\n", ("code_block",))
            continue

        if not stripped:
            txt.insert(tk.END, "\n", ("body",))
            continue

        if pure_hr_re.match(stripped) or tbl_sep_re.match(stripped):
            txt.insert(tk.END, "────────────────────────────────────────────────────────────────────────\n", ("hr",))
            continue

        m_sec = sec_banner_re.match(stripped)
        if m_sec:
            txt.insert(tk.END, f"{m_sec.group(1).strip()}\n", ("h2",))
            continue

        if stripped.startswith("### "):
            _insert_inline_formatted(txt, stripped[4:].strip(), base_tag="h3")
            txt.insert(tk.END, "\n", ("h3",))
            continue
        if stripped.startswith("## "):
            _insert_inline_formatted(txt, stripped[3:].strip(), base_tag="h2")
            txt.insert(tk.END, "\n", ("h2",))
            continue
        if stripped.startswith("# "):
            _insert_inline_formatted(txt, stripped[2:].strip(), base_tag="h1")
            txt.insert(tk.END, "\n", ("h1",))
            continue

        if stripped.startswith(">"):
            q_body = stripped[1:].lstrip()
            txt.insert(tk.END, "│ ", ("quote", "bold"))
            _insert_inline_formatted(txt, q_body, base_tag="quote")
            txt.insert(tk.END, "\n", ("quote",))
            continue

        # Markdown 表格数据行：去掉外框竖线并整理为整洁列分隔
        if "|" in stripped and stripped.startswith("|") and stripped.endswith("|"):
            cells = [c.strip() for c in stripped.strip("|").split("|")]
            cleaned_row = "  │  ".join(cells)
            _insert_inline_formatted(txt, cleaned_row, base_tag="body")
            txt.insert(tk.END, "\n", ("body",))
            continue

        # 诊断修复提示行与状态高亮
        if stripped.startswith("建议修复:"):
            txt.insert(tk.END, f"  ↳ {stripped}\n", ("fix_hint",))
            continue

        if stripped.startswith("✅"):
            _insert_inline_formatted(txt, line.lstrip(), base_tag="status_ok")
            txt.insert(tk.END, "\n", ("status_ok",))
            continue
        if stripped.startswith("⚠️"):
            _insert_inline_formatted(txt, line.lstrip(), base_tag="status_warn")
            txt.insert(tk.END, "\n", ("status_warn",))
            continue
        if stripped.startswith("❌") or stripped.startswith("🔴"):
            _insert_inline_formatted(txt, line.lstrip(), base_tag="status_err")
            txt.insert(tk.END, "\n", ("status_err",))
            continue

        if stripped.startswith("- ") or stripped.startswith("* "):
            indent_len = len(line) - len(line.lstrip(" "))
            prefix = "  " * min(3, indent_len // 2) + "• "
            txt.insert(tk.END, prefix, ("bullet", "bold"))
            _insert_inline_formatted(txt, stripped[2:].strip(), base_tag="bullet")
            txt.insert(tk.END, "\n", ("bullet",))
            continue

        if stripped.startswith("• "):
            txt.insert(tk.END, "• ", ("bullet", "bold"))
            _insert_inline_formatted(txt, stripped[2:].strip(), base_tag="bullet")
            txt.insert(tk.END, "\n", ("bullet",))
            continue

        _insert_inline_formatted(txt, line, base_tag="body")
        txt.insert(tk.END, "\n", ("body",))


def show_text_viewer_dialog(
    parent,
    title: str,
    header_text: str,
    header_color: str,
    body_text: str,
    size=(740, 500),
    copy_button: bool = True,
    extra_buttons: list = None,
    render_markdown: bool = True,
):
    """弹出统一的暗色可滚动富文本/报告/日志窗口（底部操作栏恒定锚定不截断，支持富文本去符号排版）。"""
    c = PALETTE
    dlg = tk.Toplevel(parent)
    dlg.title(title)
    dlg.configure(bg=c["card_bg"])
    dlg.transient(parent)
    dlg.minsize(640, 420)
    icon_path = PROJECT_ROOT / "assets" / "moss_trainer.ico"
    if icon_path.exists():
        try:
            dlg.iconbitmap(str(icon_path))
        except Exception:
            pass

    w, h = size
    try:
        sw = max(800, dlg.winfo_screenwidth())
        sh = max(600, dlg.winfo_screenheight())
        w = min(int(w), sw - 80)
        h = min(int(h), sh - 100)
        rx = max(20, min(sw - w - 20, parent.winfo_rootx() + max(40, (parent.winfo_width() - w) // 2)))
        ry = max(20, min(sh - h - 40, parent.winfo_rooty() + max(40, (parent.winfo_height() - h) // 2)))
        dlg.geometry(f"{w}x{h}+{rx}+{ry}")
    except Exception:
        dlg.geometry(f"{w}x{h}")
    apply_windows_dark_titlebar(dlg)

    # 1. 顶部横幅卡片（先 side=TOP 占位）
    hdr_card = tk.Frame(dlg, bg=c["bg_dark"], highlightbackground=c["border"], highlightthickness=1, padx=14, pady=10)
    hdr_card.pack(side=tk.TOP, fill=tk.X, padx=12, pady=(10, 6))
    hdr_lbl = tk.Label(
        hdr_card,
        text=header_text,
        bg=c["bg_dark"],
        fg=header_color,
        font=(c["font_family"], 10, "bold"),
        anchor="w",
        wraplength=max(480, w - 70),
        justify=tk.LEFT,
    )
    hdr_lbl.pack(fill=tk.X)

    # 2. 底部操作栏（必须在中间 expand=True 区域之前用 side=BOTTOM 锚定，彻底杜绝按钮被挤出窗外）
    btn_bar = tk.Frame(dlg, bg=c["bg_dark"], highlightbackground=c["border"], highlightthickness=1, pady=10, padx=12)
    btn_bar.pack(side=tk.BOTTOM, fill=tk.X, padx=12, pady=(6, 12))

    # 3. 中间自适应可滚动文本区
    box_wrap = tk.Frame(dlg, bg=c["surface_deep"], highlightbackground=c["border"], highlightthickness=1, padx=6, pady=6)
    box_wrap.pack(side=tk.TOP, fill=tk.BOTH, expand=True, padx=12)
    sb = ttk.Scrollbar(box_wrap, orient="vertical")
    txt = tk.Text(
        box_wrap,
        bg=c["surface_deep"],
        fg=c["text_main"],
        font=(c["font_family"], 10) if render_markdown else ("Consolas", 9),
        wrap=tk.WORD,
        yscrollcommand=sb.set,
        relief=tk.FLAT,
        padx=10,
        pady=8,
        selectbackground=c["input_bg"],
    )
    sb.config(command=txt.yview)
    txt.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
    sb.pack(side=tk.RIGHT, fill=tk.Y)

    if render_markdown:
        _insert_rich_markdown(txt, body_text, c["font_family"])
    else:
        txt.insert("1.0", body_text)
    txt.config(state=tk.DISABLED)

    # 优先用 side=RIGHT 锁定「关闭」按钮，防止左侧多按钮挤掉右侧关闭钮
    FlatButton(
        btn_bar,
        text="关闭",
        bg=c["accent_blue"],
        fg=c["on_accent"],
        font=(c["font_family"], 9, "bold"),
        padx=14,
        pady=5,
        command=dlg.destroy,
    ).pack(side=tk.RIGHT, padx=(8, 0))

    if copy_button:
        copy_btn = FlatButton(
            btn_bar,
            text="📋 复制全文",
            bg=c["input_bg"],
            fg=c["accent_green"],
            font=(c["font_family"], 9, "bold"),
            padx=10,
            pady=5,
        )

        def _do_copy():
            try:
                dlg.clipboard_clear()
                dlg.clipboard_append(body_text)
                copy_btn.configure(text="✓ 已复制")
                dlg.after(1400, lambda: copy_btn.configure(text="📋 复制全文") if copy_btn.winfo_exists() else None)
            except Exception:
                pass

        copy_btn.configure(command=_do_copy)
        copy_btn.pack(side=tk.LEFT, padx=(0, 6))

    for item in extra_buttons or ():
        if len(item) == 3:
            btn_text, btn_fg, btn_cmd = item
            btn_bg = c["input_bg"]
        elif len(item) >= 4:
            btn_text, btn_bg, btn_fg, btn_cmd = item[0], item[1], item[2], item[3]
        else:
            continue
        FlatButton(
            btn_bar,
            text=btn_text,
            bg=btn_bg,
            fg=btn_fg,
            font=(c["font_family"], 9, "bold"),
            padx=10,
            pady=5,
            command=(lambda fn=btn_cmd, d=dlg: fn(d)) if callable(btn_cmd) else None,
        ).pack(side=tk.LEFT, padx=(0, 6))

    # 根据底部按钮实际总需求宽度自适应撑开弹窗，避免任意 Windows DPI 下按钮相互挤压裁切
    try:
        dlg.update_idletasks()
        sw = max(800, dlg.winfo_screenwidth())
        sh = max(600, dlg.winfo_screenheight())
        req_bar_w = btn_bar.winfo_reqwidth() + 56
        final_w = min(sw - 60, max(w, req_bar_w))
        final_h = min(sh - 90, h)
        rx = max(20, min(sw - final_w - 20, parent.winfo_rootx() + max(20, (parent.winfo_width() - final_w) // 2)))
        ry = max(20, min(sh - final_h - 40, parent.winfo_rooty() + max(20, (parent.winfo_height() - final_h) // 2)))
        dlg.minsize(min(sw - 60, max(640, req_bar_w)), 420)
        dlg.geometry(f"{final_w}x{final_h}+{rx}+{ry}")
        hdr_lbl.configure(wraplength=max(480, final_w - 70))
    except Exception:
        pass

    dlg._btn_bar = btn_bar
    dlg._text_widget = txt
    return dlg


def create_busy_progress_dialog(parent, title: str, message: str, detail: str = ""):
    """弹出统一的深色流动进度等待窗，避免后台长耗时诊断/探针操作期间界面无响应。"""
    c = PALETTE
    dlg = tk.Toplevel(parent)
    dlg.title(title)
    dlg.configure(bg=c["card_bg"])
    dlg.transient(parent)
    dlg.resizable(False, False)
    icon_path = PROJECT_ROOT / "assets" / "moss_trainer.ico"
    if icon_path.exists():
        try:
            dlg.iconbitmap(str(icon_path))
        except Exception:
            pass
    apply_windows_dark_titlebar(dlg)

    body = tk.Frame(dlg, bg=c["card_bg"], padx=16, pady=14)
    body.pack(fill=tk.BOTH, expand=True)
    tk.Label(
        body,
        text=message,
        bg=c["card_bg"],
        fg=c["accent_blue"],
        font=(c["font_family"], 10, "bold"),
        anchor="w",
        wraplength=420,
        justify=tk.LEFT,
    ).pack(fill=tk.X, pady=(0, 6))
    if detail:
        tk.Label(
            body,
            text=detail,
            bg=c["card_bg"],
            fg=c["text_sub"],
            font=(c["font_family"], 8),
            anchor="w",
            wraplength=420,
            justify=tk.LEFT,
        ).pack(fill=tk.X, pady=(0, 8))

    pb = ttk.Progressbar(body, mode="indeterminate")
    pb.pack(fill=tk.X, pady=(4, 0))
    try:
        pb.start(12)
    except Exception:
        pass

    try:
        dlg.update_idletasks()
        w = max(460, dlg.winfo_reqwidth() + 24)
        h = max(156, dlg.winfo_reqheight() + 20)
        pw = max(1, parent.winfo_width())
        ph = max(1, parent.winfo_height())
        rx = parent.winfo_rootx() + max(40, (pw - w) // 2)
        ry = parent.winfo_rooty() + max(40, (ph - h) // 2)
        dlg.geometry(f"{w}x{h}+{rx}+{ry}")
    except Exception:
        dlg.geometry("460x168")

    def _close():
        try:
            pb.stop()
        except Exception:
            pass
        try:
            if dlg.winfo_exists():
                dlg.destroy()
        except Exception:
            pass

    dlg.protocol("WM_DELETE_WINDOW", _close)
    return dlg, _close


def _format_bytes_human(num_bytes: int) -> str:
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
    return f"{val:.2f} {units[idx]}"


def _format_duration_mmss(seconds: float) -> str:
    """将秒数格式化为 MM:SS 或 HH:MM:SS。"""
    if seconds < 0 or seconds == float("inf"):
        return "--:--"
    secs_int = int(seconds)
    mins, secs = divmod(secs_int, 60)
    hours, mins = divmod(mins, 60)
    if hours > 0:
        return f"{hours:02d}:{mins:02d}:{secs:02d}"
    return f"{mins:02d}:{secs:02d}"


class ExternalProgressDialog:
    """通用暗色外部下载/安装进度弹窗（非模态不锁死主窗口，支持确定百分比与流动状态自动切换、速率/ETA、隐藏与取消）。"""

    def __init__(
        self,
        parent,
        title: str,
        stage: str = "准备中...",
        detail: str = "",
        *,
        cancel_event=None,
        on_cancel=None,
        allow_hide: bool = True,
    ):
        self.parent = parent
        self.cancel_event = cancel_event
        self.on_cancel = on_cancel
        self._closed = False
        self._hidden = False
        self._is_determinate = False
        self._start_ts = time.monotonic()
        self._last_speed_ts = self._start_ts
        self._last_speed_bytes = 0
        self._speed_initialized = False
        self._last_stage_key = ""
        self._downloaded_bytes = 0
        self._total_bytes = 0
        self._speed_bps = 0.0
        self._tick_job = None
        self._byte_label = "已处理"
        self.dlg = None
        self.pb = None
        self.btn_cancel = None
        self.btn_hide = None
        self.var_stage = None
        self.var_detail = None
        self.var_metrics = None

        if parent is None:
            return

        c = PALETTE
        dlg = tk.Toplevel(parent)
        dlg.title(title)
        dlg.configure(bg=c["card_bg"])
        dlg.transient(parent)
        dlg.resizable(False, False)
        icon_path = PROJECT_ROOT / "assets" / "moss_trainer.ico"
        if icon_path.exists():
            try:
                dlg.iconbitmap(str(icon_path))
            except Exception:
                pass
        apply_windows_dark_titlebar(dlg)

        body = tk.Frame(dlg, bg=c["card_bg"], padx=16, pady=14)
        body.pack(fill=tk.BOTH, expand=True)

        self.var_stage = tk.StringVar(value=str(stage or "准备中..."))
        self.var_detail = tk.StringVar(value=str(detail or ""))
        self.var_metrics = tk.StringVar(value="已耗时 00:00")

        tk.Label(
            body,
            textvariable=self.var_stage,
            bg=c["card_bg"],
            fg=c["accent_blue"],
            font=(c["font_family"], 10, "bold"),
            anchor="w",
            wraplength=460,
            justify=tk.LEFT,
        ).pack(fill=tk.X, pady=(0, 4))

        tk.Label(
            body,
            textvariable=self.var_detail,
            bg=c["card_bg"],
            fg=c["text_sub"],
            font=(c["font_family"], 8),
            anchor="w",
            wraplength=460,
            justify=tk.LEFT,
        ).pack(fill=tk.X, pady=(0, 8))

        self.pb = ttk.Progressbar(body, mode="indeterminate", maximum=100)
        self.pb.pack(fill=tk.X, pady=(0, 6))
        try:
            self.pb.start(12)
        except Exception:
            pass

        tk.Label(
            body,
            textvariable=self.var_metrics,
            bg=c["card_bg"],
            fg=c["accent_yellow"],
            font=(c["font_family"], 8),
            anchor="w",
        ).pack(fill=tk.X, pady=(0, 10))

        btn_bar = tk.Frame(body, bg=c["card_bg"])
        btn_bar.pack(fill=tk.X)

        if allow_hide:
            self.btn_hide = FlatButton(
                btn_bar,
                text="隐藏到后台",
                bg=c["input_bg"],
                fg=c["text_sub"],
                font=(c["font_family"], 8),
                padx=10,
                pady=4,
                command=self.hide_to_background,
            )
            self.btn_hide.pack(side=tk.LEFT)

        if cancel_event is not None or on_cancel is not None:
            self.btn_cancel = FlatButton(
                btn_bar,
                text="取消下载",
                bg=c["input_bg"],
                fg=c["accent_red"],
                font=(c["font_family"], 8, "bold"),
                padx=12,
                pady=4,
                command=self.trigger_cancel,
            )
            self.btn_cancel.pack(side=tk.RIGHT)

        try:
            dlg.update_idletasks()
            w = max(500, dlg.winfo_reqwidth() + 24)
            h = max(204, dlg.winfo_reqheight() + 20)
            pw = max(1, parent.winfo_width())
            ph = max(1, parent.winfo_height())
            rx = parent.winfo_rootx() + max(30, (pw - w) // 2)
            ry = parent.winfo_rooty() + max(30, (ph - h) // 2)
            dlg.geometry(f"{w}x{h}+{rx}+{ry}")
        except Exception:
            dlg.geometry("500x216")

        self.dlg = dlg
        dlg.protocol("WM_DELETE_WINDOW", self.hide_to_background if allow_hide else self.trigger_cancel)
        self._schedule_tick()

    def _alive(self) -> bool:
        if self._closed or self.dlg is None:
            return False
        try:
            return bool(self.dlg.winfo_exists())
        except Exception:
            return False

    def _schedule_tick(self):
        if not self._alive():
            return
        self._refresh_metrics_label()
        try:
            self._tick_job = self.dlg.after(1000, self._schedule_tick)
        except Exception:
            self._tick_job = None

    def _refresh_metrics_label(self):
        if not self._alive() or self.var_metrics is None:
            return
        elapsed = max(0.0, time.monotonic() - self._start_ts)
        parts = []
        got = self._downloaded_bytes
        tot = self._total_bytes
        if tot > 0:
            pct = min(100.0, max(0.0, got * 100.0 / tot))
            parts.append(f"{self._byte_label} {_format_bytes_human(got)} / {_format_bytes_human(tot)} ({pct:.1f}%)")
        elif got > 0:
            parts.append(f"{self._byte_label} {_format_bytes_human(got)}")

        if self._speed_bps > 1.0:
            parts.append(f"速度 {_format_bytes_human(int(self._speed_bps))}/s")
        parts.append(f"已耗时 {_format_duration_mmss(elapsed)}")
        if tot > 0 and self._speed_bps > 1.0 and got < tot:
            eta_sec = (tot - got) / self._speed_bps
            parts.append(f"剩余约 {_format_duration_mmss(eta_sec)}")
        self.var_metrics.set("  |  ".join(parts))

    def set_stage(self, stage: str):
        if not self._alive() or self.var_stage is None:
            return
        self.var_stage.set(str(stage or ""))

    def set_detail(self, detail: str):
        if not self._alive() or self.var_detail is None:
            return
        text = str(detail or "").strip()
        if len(text) > 150:
            text = text[:147] + "..."
        self.var_detail.set(text)

    def set_progress(
        self,
        downloaded: int = 0,
        total: int = 0,
        *,
        stage: str = None,
        detail: str = None,
        byte_label: str = None,
    ):
        """更新外部进度条（total > 0 自动切换确定百分比模式，断点续传首帧平滑重置速率基线）。"""
        if not self._alive():
            return
        if stage is not None:
            self.set_stage(stage)
        if detail is not None:
            self.set_detail(detail)
        if byte_label:
            self._byte_label = str(byte_label)

        now = time.monotonic()
        got_val = max(0, int(downloaded or 0))
        tot_val = max(0, int(total or 0))
        stage_changed = (stage is not None) and (str(stage) != self._last_stage_key)
        if stage is not None:
            self._last_stage_key = str(stage)
        if not self._speed_initialized or stage_changed or got_val < self._last_speed_bytes:
            # 断点续传从非零偏移起步或切换到新阶段时仅设基线，避免瞬时速率虚高跳变
            self._last_speed_bytes = got_val
            self._last_speed_ts = now
            self._speed_bps = 0.0
            self._speed_initialized = True
        else:
            dt = now - self._last_speed_ts
            if dt >= 0.3 and got_val >= self._last_speed_bytes:
                inst = (got_val - self._last_speed_bytes) / dt
                self._speed_bps = inst if self._speed_bps <= 0 else (0.35 * inst + 0.65 * self._speed_bps)
                self._last_speed_bytes = got_val
                self._last_speed_ts = now

        self._downloaded_bytes = got_val
        self._total_bytes = tot_val

        if self.pb is not None:
            try:
                if tot_val > 0:
                    if not self._is_determinate:
                        self.pb.stop()
                        self.pb.configure(mode="determinate", maximum=100)
                        self._is_determinate = True
                    pct = min(100.0, max(0.0, got_val * 100.0 / tot_val))
                    self.pb.configure(value=pct)
                else:
                    if self._is_determinate:
                        self.pb.configure(mode="indeterminate", value=0)
                        self.pb.start(12)
                        self._is_determinate = False
            except Exception:
                pass
        self._refresh_metrics_label()

    def hide_to_background(self):
        if not self._alive():
            return
        self._hidden = True
        try:
            self.dlg.withdraw()
        except Exception:
            pass

    def trigger_cancel(self):
        if self.cancel_event is not None:
            try:
                self.cancel_event.set()
            except Exception:
                pass
        if self.on_cancel is not None:
            try:
                self.on_cancel()
            except Exception:
                pass
        if self._alive():
            if self.btn_cancel is not None:
                try:
                    self.btn_cancel.configure(state=tk.DISABLED, text="⏳ 正在中止...")
                except Exception:
                    pass
            self.set_stage("⏳ 正在中止当前下载/安装，请稍候...")

    def close(self):
        if self._closed:
            return
        self._closed = True
        if self.dlg is not None and self._tick_job is not None:
            try:
                self.dlg.after_cancel(self._tick_job)
            except Exception:
                pass
            self._tick_job = None
        if self.pb is not None:
            try:
                self.pb.stop()
            except Exception:
                pass
        if self.dlg is not None:
            try:
                if self.dlg.winfo_exists():
                    self.dlg.destroy()
            except Exception:
                pass
            self.dlg = None


def create_download_progress_dialog(
    parent,
    title: str,
    stage: str = "准备中...",
    detail: str = "",
    *,
    cancel_event=None,
    on_cancel=None,
    allow_hide: bool = True,
) -> ExternalProgressDialog:
    """创建统一的外部下载/安装进度窗。"""
    return ExternalProgressDialog(
        parent,
        title=title,
        stage=stage,
        detail=detail,
        cancel_event=cancel_event,
        on_cancel=on_cancel,
        allow_hide=allow_hide,
    )


def show_error_report_dialog(
    parent,
    title: str,
    summary: str,
    traceback_text: str,
    *,
    on_export_bundle=None,
    crash_path: str = "",
):
    """弹出带完整可滚动堆栈、崩溃文件路径提示与一键导出排障包 (.zip) 的暗色报错窗（底部操作栏恒定锚定）。"""
    c = PALETTE
    dlg = tk.Toplevel(parent)
    dlg.title(title or "发生异常错误")
    dlg.configure(bg=c["card_bg"])
    dlg.transient(parent)
    dlg.minsize(640, 400)
    icon_path = PROJECT_ROOT / "assets" / "moss_trainer.ico"
    if icon_path.exists():
        try:
            dlg.iconbitmap(str(icon_path))
        except Exception:
            pass
    w, h = 760, 500
    try:
        sw = max(800, dlg.winfo_screenwidth())
        sh = max(600, dlg.winfo_screenheight())
        w = min(w, sw - 80)
        h = min(h, sh - 100)
        rx = max(20, min(sw - w - 20, parent.winfo_rootx() + max(40, (parent.winfo_width() - w) // 2)))
        ry = max(20, min(sh - h - 40, parent.winfo_rooty() + max(40, (parent.winfo_height() - h) // 2)))
        dlg.geometry(f"{w}x{h}+{rx}+{ry}")
    except Exception:
        dlg.geometry(f"{w}x{h}")
    apply_windows_dark_titlebar(dlg)

    hdr_card = tk.Frame(dlg, bg=c["bg_dark"], highlightbackground=c["border"], highlightthickness=1, padx=14, pady=10)
    hdr_card.pack(side=tk.TOP, fill=tk.X, padx=14, pady=(10, 6))
    tk.Label(
        hdr_card,
        text=f"❌ {summary or '程序运行遇到异常'}",
        bg=c["bg_dark"],
        fg=c["accent_red"],
        font=(c["font_family"], 10, "bold"),
        anchor="w",
        wraplength=max(480, w - 70),
        justify=tk.LEFT,
    ).pack(fill=tk.X)

    if crash_path:
        tk.Label(
            hdr_card,
            text=f"📄 已自动记录崩溃报告：{crash_path}",
            bg=c["bg_dark"],
            fg=c["accent_yellow"],
            font=(c["font_family"], 8),
            anchor="w",
            wraplength=max(480, w - 70),
            justify=tk.LEFT,
        ).pack(fill=tk.X, pady=(4, 0))

    btn_bar = tk.Frame(dlg, bg=c["bg_dark"], highlightbackground=c["border"], highlightthickness=1, pady=10, padx=14)
    btn_bar.pack(side=tk.BOTTOM, fill=tk.X, padx=14, pady=(6, 12))

    box_wrap = tk.Frame(dlg, bg=c["surface_deep"], highlightbackground=c["border"], highlightthickness=1, padx=8, pady=4)
    box_wrap.pack(side=tk.TOP, fill=tk.BOTH, expand=True, padx=14)
    sb = ttk.Scrollbar(box_wrap, orient="vertical")
    txt = tk.Text(
        box_wrap,
        bg=c["surface_deep"],
        fg=c["text_main"],
        font=("Consolas", 9),
        wrap=tk.WORD,
        yscrollcommand=sb.set,
        relief=tk.FLAT,
        padx=8,
        pady=8,
    )
    sb.config(command=txt.yview)
    txt.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
    sb.pack(side=tk.RIGHT, fill=tk.Y)
    full_err = f"{summary}\n\n{traceback_text}".strip()
    txt.insert("1.0", full_err)
    txt.config(state=tk.DISABLED)

    FlatButton(
        btn_bar,
        text="关闭",
        bg=c["accent_blue"],
        fg=c["on_accent"],
        font=(c["font_family"], 9, "bold"),
        padx=14,
        pady=5,
        command=dlg.destroy,
    ).pack(side=tk.RIGHT, padx=(8, 0))

    copy_btn = FlatButton(
        btn_bar,
        text="📋 复制报错",
        bg=c["input_bg"],
        fg=c["accent_green"],
        font=(c["font_family"], 9, "bold"),
        padx=10,
        pady=5,
    )

    def _do_copy():
        try:
            dlg.clipboard_clear()
            dlg.clipboard_append(full_err)
            copy_btn.configure(text="✓ 已复制")
            dlg.after(1400, lambda: copy_btn.configure(text="📋 复制报错") if copy_btn.winfo_exists() else None)
        except Exception:
            pass

    copy_btn.configure(command=_do_copy)
    copy_btn.pack(side=tk.LEFT, padx=(0, 8))

    if callable(on_export_bundle):
        FlatButton(
            btn_bar,
            text="📦 导出报错排障包 (.zip)",
            bg=c["accent_yellow"],
            fg=c["on_accent"],
            font=(c["font_family"], 9, "bold"),
            padx=10,
            pady=5,
            command=lambda: on_export_bundle(extra_error_text=full_err, parent_dlg=dlg),
        ).pack(side=tk.LEFT)

    try:
        dlg.update_idletasks()
        sw = max(800, dlg.winfo_screenwidth())
        sh = max(600, dlg.winfo_screenheight())
        req_bar_w = btn_bar.winfo_reqwidth() + 56
        final_w = min(sw - 60, max(w, req_bar_w))
        final_h = min(sh - 90, h)
        rx = max(20, min(sw - final_w - 20, parent.winfo_rootx() + max(20, (parent.winfo_width() - final_w) // 2)))
        ry = max(20, min(sh - final_h - 40, parent.winfo_rooty() + max(20, (parent.winfo_height() - final_h) // 2)))
        dlg.minsize(min(sw - 60, max(640, req_bar_w)), 400)
        dlg.geometry(f"{final_w}x{final_h}+{rx}+{ry}")
    except Exception:
        pass
    dlg._btn_bar = btn_bar
    return dlg
