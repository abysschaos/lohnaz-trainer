"""Controller handling application and engine update checks, verification, and atomic relaunch."""

import os
import subprocess
import sys
import threading
import tkinter as tk
import webbrowser
from tkinter import ttk

from core import (
    APP_EXE_NAME,
    FIZGIG_DEFAULT_REF,
    LEGACY_APP_EXE_NAME,
    NO_WINDOW,
    PROJECT_ROOT,
    check_app_update,
    check_fizgig_update,
    check_trainer_update,
    download_and_verify_release_zip,
    format_bytes_human,
    generate_apply_update_script,
    update_fizgig_engine_clean,
    update_trainer_engine_clean,
)
from ..theme import apply_windows_dark_titlebar
from ..widgets import FlatButton, _insert_rich_markdown, create_download_progress_dialog


def _app_mod():
    return sys.modules["ui.app"]


class UpdateController:
    """Manages update discovery and safe atomic rollback-protected replacement."""

    def __init__(self, app):
        self.app = app

    def check_for_updates(self, silent: bool = False) -> None:
        """检查主程序与当前激活引擎（Kohaku 或 Fizgig）更新；silent=True 仅高亮提示。"""
        app = self.app
        mod = _app_mod()
        app_ver = getattr(mod, "APP_VERSION", "")
        if not silent:
            app.btn_check_update.configure(text="⏳ 正在检测...")

        adapter = app.active_adapter
        eng_id = getattr(adapter, "engine_id", "kohaku")
        trainer_dir = adapter.get_trainer_dir(PROJECT_ROOT)

        def _worker():
            app_info = check_app_update(app_ver)
            if eng_id == "fizgig":
                trn_info = check_fizgig_update(trainer_dir)
                if isinstance(trn_info, dict):
                    trn_info.setdefault("engine_id", "fizgig")
                    trn_info.setdefault("local_sha", trn_info.get("local_version", "未知"))
                    trn_info.setdefault("remote_sha", trn_info.get("remote_version", "?"))
            else:
                trn_info = check_trainer_update(trainer_dir)
                if isinstance(trn_info, dict):
                    trn_info.setdefault("engine_id", "kohaku")

            def _apply():
                app._latest_update_info = app_info
                app._latest_trainer_update_info = trn_info
                has_app = bool(app_info.get("ok") and app_info.get("has_update"))
                has_trn = bool(trn_info.get("ok") and trn_info.get("has_update"))
                rver = str(app_info.get("remote_version") or "")

                if has_app:
                    app.btn_check_update.configure(
                        text=f"⬆️ 新版本 v{rver}",
                        fg=app.on_accent,
                        bg=app.accent_peach,
                    )
                elif has_trn:
                    app.btn_check_update.configure(
                        text="⬆️ 引擎可更新",
                        fg=app.on_accent,
                        bg=app.accent_yellow,
                    )
                else:
                    app.btn_check_update.configure(
                        text="🔄 检查更新",
                        fg=app.text_sub,
                        bg=app.input_bg,
                    )

                if silent:
                    if has_app and rver == app._skipped_update_version:
                        app.btn_check_update.configure(text="🔄 检查更新", fg=app.text_sub, bg=app.input_bg)
                    return

                if not app_info.get("ok") and not trn_info.get("ok"):
                    mod.messagebox.showwarning("检索失败", f"未能连接 GitHub 检查更新：\n{app_info.get('error') or trn_info.get('error')}")
                    return

                if not has_app and not has_trn:
                    cur_eng_ver = trn_info.get("local_version") or trn_info.get("local_sha") or "未知"
                    mod.messagebox.showinfo(
                        "已是最新版本",
                        f"主程序当前版本：v{app_ver}（已是最新）\n"
                        f"{adapter.display_name} 当前版本：{cur_eng_ver}",
                    )
                    return

                self.open_update_confirm_dialog(app_info, trn_info)

            app._enqueue_ui(_apply)

        threading.Thread(target=_worker, daemon=True).start()

    def open_update_confirm_dialog(self, app_info: dict, trn_info: dict) -> None:
        """弹出更新确认窗：按引擎路由正确更新、富文本渲染变更日志，并适配高 DPI 底部锚定。"""
        app = self.app
        mod = _app_mod()
        app_ver = getattr(mod, "APP_VERSION", "")
        has_app = bool(app_info.get("ok") and app_info.get("has_update"))
        has_trn = bool(trn_info.get("ok") and trn_info.get("has_update"))
        rver = str(app_info.get("remote_version") or app_ver)
        adapter = app.active_adapter
        eng_id = str((trn_info or {}).get("engine_id") or getattr(adapter, "engine_id", "kohaku")).strip().lower()
        eng_label = "Fizgig 引擎" if eng_id == "fizgig" else "KohakuMossTrainer 引擎"
        trainer_dir = adapter.get_trainer_dir(PROJECT_ROOT)

        dlg = tk.Toplevel(app.root)
        dlg.title("发现新版本 - 确认更新安装")
        dlg.configure(bg=app.bg_dark)
        dlg.transient(app.root)
        dlg.grab_set()
        apply_windows_dark_titlebar(dlg)

        wrap = tk.Frame(dlg, bg=app.bg_dark, padx=14, pady=12)
        wrap.pack(fill=tk.BOTH, expand=True)

        cancel_evt = threading.Event()
        btn_row = tk.Frame(wrap, bg=app.bg_dark)
        btn_row.pack(side=tk.BOTTOM, fill=tk.X, pady=(6, 0))

        pb = ttk.Progressbar(wrap, mode="determinate", maximum=100)
        pb.pack(side=tk.BOTTOM, fill=tk.X, pady=(2, 4))
        var_prog_stat = tk.StringVar(value="就绪：等待您的确认")
        tk.Label(wrap, textvariable=var_prog_stat, bg=app.bg_dark, fg=app.accent_yellow, font=(app.font_family, 8), anchor="w").pack(side=tk.BOTTOM, fill=tk.X)

        tk.Label(
            wrap,
            text="⬆️ 检测到可用更新，请核对变更内容后决定是否安装：",
            bg=app.bg_dark,
            fg=app.accent_blue,
            font=(app.font_family, 11, "bold"),
            anchor="w",
        ).pack(fill=tk.X, pady=(0, 8))

        opt_card = tk.Frame(wrap, bg=app.card_bg, padx=10, pady=8)
        opt_card.pack(fill=tk.X, pady=(0, 8))

        var_upd_app = tk.BooleanVar(value=has_app)
        var_upd_trn = tk.BooleanVar(value=has_trn and not has_app)
        zip_name = str(app_info.get("zip_name") or f"{app_info.get('tag') or 'release'}.zip")
        zip_size = int(app_info.get("zip_size") or 0)
        part_file = PROJECT_ROOT / "workspace" / "_update_stage" / f"{zip_name}.part"
        part_sz = part_file.stat().st_size if part_file.is_file() else 0
        size_hint = f" ({format_bytes_human(zip_size)})" if zip_size > 0 else ""
        resume_hint = f" [可断点续传: 已下 {format_bytes_human(part_sz)}]" if (has_app and part_sz > 0) else ""
        ttk.Checkbutton(
            opt_card,
            text=f"更新主控台 (v{app_ver} -> v{rver}){size_hint}{resume_hint}" + ("" if has_app else " [当前已是最新]"),
            variable=var_upd_app,
            state=("normal" if has_app else "disabled"),
        ).pack(anchor="w")

        trn_cur = trn_info.get("local_version") or trn_info.get("local_sha") or "?"
        trn_new = trn_info.get("remote_version") or trn_info.get("remote_sha") or "?"
        ttk.Checkbutton(
            opt_card,
            text=(f"同步 {eng_label} ({trn_cur} -> {trn_new})" if trn_info.get("ok") else f"同步 {eng_label}"),
            variable=var_upd_trn,
        ).pack(anchor="w", pady=(4, 0))

        tk.Label(
            wrap,
            text="🛡️ 安全承诺：更新绝不覆盖或删除 local_config.json、task_profiles/、models/、dataset/、output/、venv/、runtime/ 与 runs/ 断点。",
            bg=app.bg_dark,
            fg=app.accent_green,
            font=(app.font_family, 8, "bold"),
            anchor="w",
            wraplength=640,
            justify=tk.LEFT,
        ).pack(fill=tk.X, pady=(0, 6))

        txt_box = tk.Text(
            wrap,
            bg=app.card_bg,
            fg=app.text_main,
            font=(app.font_family, 9),
            wrap=tk.WORD,
            height=12,
            relief=tk.FLAT,
            padx=10,
            pady=8,
        )
        txt_box.pack(fill=tk.BOTH, expand=True, pady=(0, 6))
        notes_sections = []
        if has_app:
            notes_sections.append(f"## 主程序 {app_info.get('title') or ('v' + rver)}\n{app_info.get('notes') or '详见发行页。'}")
        if has_trn:
            detail_msg = trn_info.get("commit_message") or trn_info.get("title") or f"目标版本 {trn_new}"
            notes_sections.append(f"## {eng_label} 最新提交 ({trn_new})\n{detail_msg}")
        _insert_rich_markdown(txt_box, "\n\n".join(notes_sections) or "暂无更新说明。", app.font_family)
        txt_box.configure(state=tk.DISABLED)

        def _on_skip():
            if has_app:
                app._skipped_update_version = rver
                app.save_local_config()
                app.btn_check_update.configure(text="🔄 检查更新", fg=app.text_sub, bg=app.input_bg)
            dlg.destroy()

        def _on_confirm():
            if app.is_training or app._cloud_busy:
                mod.messagebox.showwarning("任务运行中", "请先暂停或结束当前的本地训练与云端上传任务后再执行更新！", parent=dlg)
                return
            if not var_upd_app.get() and not var_upd_trn.get():
                mod.messagebox.showinfo("提示", "请至少勾选一项要更新的组件。", parent=dlg)
                return

            btn_confirm.configure(state=tk.DISABLED)
            try:
                dlg.grab_release()
            except Exception:
                pass
            prog = create_download_progress_dialog(
                app.root,
                title=f"⬇️ 同步与更新下载 (v{rver})",
                stage="正在准备断点下载通道...",
                detail="支持 HTTP Range (.part) 断点续传、取消与隐藏到后台",
                cancel_event=cancel_evt,
            )

            def _update_prog_ui(got: int, tot: int, fn: str, stage_txt: str):
                pct = int(min(100, got * 100 / tot)) if tot > 0 else 0
                got_h = format_bytes_human(got)
                if tot > 0:
                    stat_txt = f"{stage_txt}: {got_h} / {format_bytes_human(tot)} ({pct}%)"
                elif got > 0:
                    stat_txt = f"{stage_txt}: {got_h}"
                else:
                    stat_txt = str(fn or stage_txt)

                def _ui():
                    if tot > 0:
                        pb.configure(mode="determinate", value=pct)
                    elif str(fn or "").startswith("正在"):
                        pb.configure(mode="indeterminate")
                    var_prog_stat.set(stat_txt)
                    prog.set_progress(got, tot, stage=stage_txt, detail=fn, byte_label="已下载")

                app._enqueue_ui(_ui)

            def _install_worker():
                try:
                    if var_upd_trn.get():
                        app._enqueue_ui(lambda: var_prog_stat.set(f"⏳ 正在同步 {eng_label}..."))

                        def _trn_prog(got, tot, fname):
                            _update_prog_ui(got, tot, str(fname or ""), f"同步 {eng_label}")

                        if eng_id == "fizgig":
                            target_tag = str((trn_info or {}).get("tag") or FIZGIG_DEFAULT_REF)
                            tres = update_fizgig_engine_clean(
                                trainer_dir,
                                PROJECT_ROOT,
                                ref=target_tag,
                                on_log=lambda s: app._enqueue_ui(lambda t=s: app.monitor.log(t)),
                                on_progress=_trn_prog,
                                cancel_event=cancel_evt,
                            )
                        else:
                            tres = update_trainer_engine_clean(
                                trainer_dir,
                                PROJECT_ROOT,
                                on_log=lambda s: app._enqueue_ui(lambda t=s: app.monitor.log(t)),
                                on_progress=_trn_prog,
                                cancel_event=cancel_evt,
                            )
                        if tres.get("cancelled"):
                            raise RuntimeError(tres.get("error") or "已取消引擎同步（已保留 .part 断点，下次将自动续传）。")
                        if not tres.get("ok"):
                            raise RuntimeError(tres.get("error") or "引擎同步失败")
                        app._enqueue_ui(app.check_trainer_status)

                    if var_upd_app.get():
                        app._enqueue_ui(lambda: var_prog_stat.set(f"⏳ 正在断点下载并校验主程序 v{rver}..."))

                        def _prog(got, tot, fname):
                            _update_prog_ui(got, tot, str(fname or ""), f"下载主程序 v{rver}")

                        unpacked = download_and_verify_release_zip(
                            app_info,
                            PROJECT_ROOT / "workspace" / "_update_stage",
                            on_progress=_prog,
                            on_log=lambda s: app._enqueue_ui(lambda t=s: app.monitor.log(t)),
                            cancel_event=cancel_evt,
                        )
                        relaunch_cmd = [sys.executable, str((PROJECT_ROOT / "gui_local.py").resolve())]
                        new_exe = PROJECT_ROOT / APP_EXE_NAME
                        legacy_exe = PROJECT_ROOT / LEGACY_APP_EXE_NAME
                        if (unpacked / APP_EXE_NAME).is_file() or new_exe.is_file():
                            relaunch_cmd = [str(new_exe.resolve())]
                        elif (unpacked / LEGACY_APP_EXE_NAME).is_file() or legacy_exe.is_file():
                            relaunch_cmd = [str(legacy_exe.resolve())]
                        ps_script = generate_apply_update_script(
                            unpacked,
                            PROJECT_ROOT,
                            app_ver,
                            rver,
                            os.getpid(),
                            relaunch_cmd=relaunch_cmd,
                        )

                        def _trigger_restart():
                            prog.close()
                            dlg.destroy()
                            app.save_local_config()
                            mod.messagebox.showinfo(
                                "准备切换新版并重启",
                                f"新版 v{rver} 已验真就绪！点击确定后控制台将自动关闭、切换新版并重启。\n"
                                "（如果您在 Tab 4 使用免 API 手动上传 .ipynb，建议重启后重新导出一次 Notebook 包。）",
                            )
                            subprocess.Popen(
                                ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-WindowStyle", "Hidden", "-File", str(ps_script)],
                                cwd=str(PROJECT_ROOT),
                                creationflags=NO_WINDOW,
                                close_fds=True,
                            )
                            app.on_closing()

                        app._enqueue_ui(_trigger_restart)
                        return

                    def _finish_trn_only():
                        prog.close()
                        pb.configure(mode="determinate", value=100)
                        var_prog_stat.set("✅ 更新同步完成！")
                        mod.messagebox.showinfo("更新完成", f"已成功同步 {eng_label} 更新！", parent=dlg)
                        dlg.destroy()

                    app._enqueue_ui(_finish_trn_only)
                except Exception as err:
                    def _on_err(e=err):
                        prog.close()
                        if cancel_evt.is_set():
                            var_prog_stat.set("🟡 已取消下载（已保留 .part 断点，下次将自动续传）")
                            btn_confirm.configure(state=tk.NORMAL)
                            if dlg.winfo_exists():
                                mod.messagebox.showinfo("已取消下载", str(e), parent=dlg)
                        else:
                            var_prog_stat.set(f"❌ 更新异常: {e}")
                            btn_confirm.configure(state=tk.NORMAL)
                            if dlg.winfo_exists():
                                mod.messagebox.showerror("更新失败", str(e), parent=dlg)

                    app._enqueue_ui(_on_err)

            threading.Thread(target=_install_worker, daemon=True).start()

        btn_confirm = FlatButton(btn_row, text="确认下载并安装", bg=app.accent_green, fg=app.on_accent, font=(app.font_family, 9, "bold"), padx=12, pady=5, command=_on_confirm)
        btn_confirm.pack(side=tk.RIGHT, padx=(6, 0))
        FlatButton(btn_row, text="稍后再说", bg=app.input_bg, fg=app.text_main, font=(app.font_family, 9), padx=10, pady=5, command=lambda: (cancel_evt.set(), dlg.destroy())).pack(side=tk.RIGHT, padx=4)
        if has_app:
            FlatButton(btn_row, text="跳过此版本", bg=app.input_bg, fg=app.text_sub, font=(app.font_family, 9), padx=10, pady=5, command=_on_skip).pack(side=tk.LEFT)
        if app_info.get("html_url") or trn_info.get("html_url"):
            rel_link = app_info.get("html_url") if has_app else trn_info.get("html_url")
            FlatButton(btn_row, text="🌐 查看发行说明", bg=app.input_bg, fg=app.accent_blue, font=(app.font_family, 9), padx=10, pady=5, command=lambda u=rel_link: webbrowser.open(u)).pack(side=tk.LEFT, padx=4)

        dlg._btn_bar = btn_row
        try:
            dlg.update_idletasks()
            req_w = max(700, btn_row.winfo_reqwidth() + 48)
            req_h = max(540, dlg.winfo_reqheight() + 24)
            sw = max(800, dlg.winfo_screenwidth())
            sh = max(600, dlg.winfo_screenheight())
            fw = min(sw - 60, req_w)
            fh = min(sh - 80, req_h)
            dlg.minsize(min(sw - 60, req_w), 460)
            dlg.geometry(f"{fw}x{fh}")
        except Exception:
            dlg.geometry("720x560")
