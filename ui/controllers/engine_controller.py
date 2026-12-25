"""Controller managing 2D (model_family, engine_id) switching, slot state snapshots, and engine actions."""

import os
import shutil
import stat
import subprocess
import sys
import threading
import webbrowser
from pathlib import Path

from core import (
    DEFAULT_ENGINE_ID,
    DEFAULT_MODEL_FAMILY,
    ENGINE_CATALOG,
    FIZGIG_DEFAULT_REF,
    PROJECT_ROOT,
    get_adapter,
    get_local_fizgig_version,
    install_fizgig_web_deps,
    list_engines_for_family,
    list_model_families,
    list_task_profiles,
    open_in_explorer,
    resolve_compatible_target,
    resolve_train_python,
    update_fizgig_engine_clean,
    update_trainer_engine_clean,
    validate_profile_engine_binding,
)
from ui.widgets import create_download_progress_dialog


def _app_mod():
    return sys.modules["ui.app"]


class EngineController:
    """Orchestrates active (model_family, engine_id) selection, slot snapshots, and engine management."""

    def __init__(self, app):
        self.app = app

    @staticmethod
    def extract_code(raw_val: str, fallback: str = "") -> str:
        s = str(raw_val or "").strip()
        if not s:
            return fallback
        if "|" in s:
            s = s.split("|", 1)[0].strip()
        if " " in s:
            s = s.split(" ", 1)[0].strip()
        return s.lower() or fallback

    def resolve_active_adapter(self, model_family: str = DEFAULT_MODEL_FAMILY, engine_id: str = None):
        """Resolve an active adapter, falling back cleanly to (moss, kohaku) if planned/unregistered."""
        try:
            return get_adapter(model_family, engine_id)
        except Exception:
            return get_adapter(DEFAULT_MODEL_FAMILY, DEFAULT_ENGINE_ID)

    def get_family_display_options(self) -> list:
        """Return display labels for all registered/planned model families."""
        active_fams = {spec.family_id for spec in list_model_families(active_only=True)}
        opts = []
        for spec in list_model_families(active_only=False):
            tag = "" if spec.family_id in active_fams else " [规划中]"
            opts.append(f"{spec.family_id} | {spec.display_name}{tag}")
        return opts

    def get_engine_display_options(self, model_family: str = None) -> list:
        """Return display labels for all supported trainer engines with ecosystem scope hints."""
        opts = []
        for eid, meta in ENGINE_CATALOG.items():
            opts.append(str(meta.get("display_name") or eid))
        return opts

    def format_family_value(self, family_id: str) -> str:
        fam = self.extract_code(family_id, DEFAULT_MODEL_FAMILY)
        for item in self.get_family_display_options():
            if self.extract_code(item) == fam:
                return item
        return fam

    def format_engine_value(self, model_family: str, engine_id: str) -> str:
        eng = self.extract_code(engine_id, DEFAULT_ENGINE_ID)
        for item in self.get_engine_display_options(model_family):
            if self.extract_code(item) == eng:
                return item
        return eng

    def snapshot_active_engine_slots(self) -> None:
        """Persist current model slot paths and train_python into per-family / per-engine caches."""
        app = self.app
        adapter = getattr(app, "active_adapter", None)
        if adapter is None:
            return
        fam = adapter.model_family
        eng = adapter.engine_id

        models_map = getattr(app, "_engine_models", None)
        if not isinstance(models_map, dict):
            models_map = {}
            app._engine_models = models_map
        fam_slots = dict(models_map.get(fam) or {})
        for slot in adapter.get_model_slots():
            var = app.get_model_slot_var(slot.config_key, create=False)
            if var is not None:
                fam_slots[slot.config_key] = var.get().strip()
        models_map[fam] = fam_slots

        rt_map = getattr(app, "_engine_runtimes", None)
        if not isinstance(rt_map, dict):
            rt_map = {}
            app._engine_runtimes = rt_map
        eng_rt = dict(rt_map.get(eng) or {})
        if hasattr(app, "var_train_python"):
            eng_rt["train_python"] = app.var_train_python.get().strip()
        rt_map[eng] = eng_rt

    def restore_engine_slots(self, model_family: str, engine_id: str) -> None:
        """Load saved model paths and train_python for the target (model_family, engine_id)."""
        app = self.app
        adapter = app.active_adapter
        models_map = getattr(app, "_engine_models", None) or {}
        fam_slots = models_map.get(model_family) if isinstance(models_map, dict) else {}
        if not isinstance(fam_slots, dict):
            fam_slots = {}

        prev_suppress = getattr(app, "_suppress_var_traces", False)
        app._suppress_var_traces = True
        try:
            for slot in adapter.get_model_slots():
                var = app.get_model_slot_var(slot.config_key, create=True)
                var.set(str(fam_slots.get(slot.config_key, "") or "").strip())

            rt_map = getattr(app, "_engine_runtimes", None) or {}
            eng_rt = rt_map.get(engine_id) if isinstance(rt_map, dict) else {}
            if isinstance(eng_rt, dict) and hasattr(app, "var_train_python"):
                app.var_train_python.set(str(eng_rt.get("train_python", "") or "").strip())
        finally:
            app._suppress_var_traces = prev_suppress

    def switch_engine(
        self,
        target_family: str,
        target_engine: str = None,
        *,
        silent: bool = False,
        changed_by: str = "family",
        skip_profile_guard: bool = False,
    ) -> bool:
        """Switch (model_family, engine_id) with bidirectional compatibility, busy lock, and profile unbind guards."""
        app = self.app
        mod = _app_mod()
        fam_code = self.extract_code(target_family, DEFAULT_MODEL_FAMILY)
        eng_code = self.extract_code(target_engine, "") if target_engine else None

        cur_adapter = getattr(app, "active_adapter", None)
        cur_fam = cur_adapter.model_family if cur_adapter else DEFAULT_MODEL_FAMILY
        cur_eng = cur_adapter.engine_id if cur_adapter else DEFAULT_ENGINE_ID

        if getattr(app, "is_training", False) or getattr(app, "_cloud_busy", False):
            if not silent:
                mod.messagebox.showwarning("任务正在运行", "当前本地训练或云端操作正在进行中，请结束后再切换模型/引擎。")
            app.sync_engine_selector_widgets()
            return False

        try:
            resolved_fam, resolved_eng, adjust_note = resolve_compatible_target(
                fam_code,
                eng_code,
                changed_by=changed_by,
            )
            new_adapter = get_adapter(resolved_fam, resolved_eng)
        except Exception as err:
            if not silent:
                mod.messagebox.showinfo("模型/引擎暂未接入", str(err))
            app.sync_engine_selector_widgets()
            return False

        if new_adapter.model_family == cur_fam and new_adapter.engine_id == cur_eng:
            app.sync_engine_selector_widgets()
            return True

        # 防呆解绑：切换至不同 (model_family, engine_id) 时检查并解绑旧任务档案，防止误保存覆盖
        unbound_old_name = ""
        if not skip_profile_guard and getattr(app, "active_profile_id", ""):
            cur_rec = getattr(app, "_active_profile_record", None) or {"id": app.active_profile_id}
            is_match, _reason = validate_profile_engine_binding(
                cur_rec,
                new_adapter.model_family,
                new_adapter.engine_id,
            )
            if not is_match:
                if not silent and hasattr(app, "profile_ctrl"):
                    if not app.profile_ctrl.confirm_unsaved_profile_before_switch():
                        app.sync_engine_selector_widgets()
                        return False
                unbound_old_name = (cur_rec or {}).get("name") or app.active_profile_id
                app.active_profile_id = ""
                app._active_profile_record = None
                app._active_profile_snapshot = None

        self.snapshot_active_engine_slots()
        app.active_adapter = new_adapter
        app._active_preset_id = None
        if hasattr(app, "var_model_family"):
            app.var_model_family.set(new_adapter.model_family)
        if hasattr(app, "var_engine_id"):
            app.var_engine_id.set(new_adapter.engine_id)

        self.restore_engine_slots(new_adapter.model_family, new_adapter.engine_id)
        app.refresh_engine_driven_ui(rebuild_widgets=True)
        if hasattr(app, "refresh_model_scan_summary"):
            app.refresh_model_scan_summary()

        if hasattr(app, "profile_ctrl"):
            try:
                pdir = getattr(app, "profiles_dir", None)
                if pdir and Path(pdir).is_dir():
                    app.profile_ctrl.sync_quick_profile_combobox(list_task_profiles(pdir))
            except Exception:
                pass
            app.profile_ctrl.update_active_profile_bar()

        if not silent:
            if adjust_note and hasattr(app, "monitor"):
                app.monitor.log(f"[防呆联动] {adjust_note}\n")
            if unbound_old_name and hasattr(app, "monitor"):
                app.monitor.log(
                    f"[档案解绑] 已切换至 [{new_adapter.model_family} / {new_adapter.engine_id}]，"
                    f"自动解绑旧任务档案「{unbound_old_name}」（防跨模型误覆盖）。\n"
                )
            has_empty_req = any(
                s.required and not app.get_model_slot_var(s.config_key, create=True).get().strip()
                for s in new_adapter.get_model_slots()
            )
            if has_empty_req and hasattr(app, "auto_scan_models"):
                app.auto_scan_models(silent=True, prune_missing=False)
            if hasattr(app, "refresh_train_env_status"):
                app.refresh_train_env_status()
        return True

    def check_trainer_status(self) -> None:
        app = self.app
        adapter = app.active_adapter
        trainer_dir = adapter.get_trainer_dir(PROJECT_ROOT)
        if adapter.is_installed(PROJECT_ROOT):
            ver_suffix = ""
            if adapter.engine_id == "fizgig":
                ver = get_local_fizgig_version(trainer_dir)
                if ver:
                    ver_suffix = f" [v{ver}]"
            app.var_trainer_status.set(f"✅ 已就绪：{adapter.display_name}{ver_suffix} 引擎完整存在（可直接启动）")
        elif trainer_dir.exists():
            app.var_trainer_status.set(f"⚠️ 目录存在但引擎文件不完整 ({trainer_dir.name})，请点击右方【一键安装 / 同步引擎】修复")
        else:
            app.var_trainer_status.set(f"❌ 未安装：尚未拉取 {adapter.display_name} 引擎，请点击右方【⬇️ 一键安装 / 同步引擎】从官方仓库自动拉取")
        if hasattr(app, "refresh_onboarding_checklist"):
            app.refresh_onboarding_checklist()

    def open_trainer_folder(self) -> None:
        mod = _app_mod()
        trainer_dir = self.app.active_adapter.get_trainer_dir(PROJECT_ROOT)
        try:
            open_in_explorer(str(trainer_dir))
        except Exception as err:
            mod.messagebox.showerror("打开失败", str(err))

    def open_trainer_github(self) -> None:
        slug = self.app.active_adapter.repo_slug
        webbrowser.open(f"https://github.com/{slug}")

    def open_native_workbench(self) -> None:
        """Open native workbench (e.g. Fizgig Repair Studio / LoRA Royale) when supported by active adapter."""
        app = self.app
        mod = _app_mod()
        adapter = app.active_adapter
        if not adapter.capabilities.supports_repair_studio:
            mod.messagebox.showinfo("提示", f"{adapter.display_name} 当前不包含独立的外部原生工作台。")
            return
        trainer_dir = adapter.get_trainer_dir(PROJECT_ROOT)
        if not adapter.is_installed(PROJECT_ROOT):
            mod.messagebox.showwarning("引擎未安装", f"请先在【📦 底模与框架】点击【一键安装 / 同步引擎】安装 {adapter.display_name}。")
            return
        py_exe = app.var_train_python.get().strip() or resolve_train_python(
            "",
            app.var_comfy_dir.get().strip(),
            engine_id=adapter.engine_id,
            engine_runtimes=getattr(app, "_engine_runtimes", None),
        )
        if not py_exe or not Path(py_exe).is_file():
            mod.messagebox.showwarning("环境未配置", "请先在【📦 底模与框架】点击【⚡ 一键安装独立环境】部署 Fizgig 独立 Python 环境。")
            return

        chk = subprocess.run(
            [py_exe, "-c", "import fastapi, uvicorn"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if chk.returncode != 0:
            if not mod.messagebox.askyesno(
                "一键补装 Web 工作台组件",
                "当前 Fizgig 独立环境尚未安装 fastapi / uvicorn（原生 Web 工作台所需依赖）。\n\n是否立即一键自动补装并在完成后启动工作台？",
            ):
                return
            cancel_evt = threading.Event()
            prog = create_download_progress_dialog(
                getattr(app, "root", None),
                title="⚡ 补装 Fizgig Web 工作台组件",
                stage="正在安装 fastapi / uvicorn / jinja2 / python-multipart...",
                detail="后台使用 uv 快速安装，支持取消或隐藏到后台",
                cancel_event=cancel_evt,
            )

            def _web_prog(info):
                if isinstance(info, dict):
                    blabel = info.get("byte_label") or "已下载/写入"
                    app._enqueue_ui(
                        lambda s=info.get("stage"), d=info.get("detail"), g=int(info.get("downloaded", 0) or 0), t=int(info.get("total", 0) or 0), bl=blabel: prog.set_progress(
                            g, t, stage=s, detail=d, byte_label=bl
                        )
                    )

            def _web_worker():
                try:
                    install_fizgig_web_deps(
                        py_exe,
                        PROJECT_ROOT,
                        on_log=lambda txt: app._enqueue_ui(lambda t=txt: app.monitor.log(t)),
                        on_progress=_web_prog,
                        cancel_event=cancel_evt,
                    )
                    app._enqueue_ui(lambda: (prog.close(), self.open_native_workbench()))
                except Exception as err:
                    app._enqueue_ui(lambda e=err: (prog.close(), mod.messagebox.showerror("补装失败", str(e))))

            threading.Thread(target=_web_worker, daemon=True).start()
            return

        env = os.environ.copy()
        env["PYTHONUTF8"] = "1"
        env["PYTHONPATH"] = str((trainer_dir / "src").resolve())
        try:
            subprocess.Popen(
                [
                    py_exe,
                    "-c",
                    "import runpy, sys; sys.path.insert(0, sys.argv.pop(1)); runpy.run_module('fizgig.web', run_name='__main__')",
                    str((trainer_dir / "src").resolve()),
                ],
                cwd=str(trainer_dir),
                env=env,
            )
            webbrowser.open("http://127.0.0.1:8081")
            app.monitor.log("[原生工作台] 已后台启动 Fizgig Web 工作台 (http://127.0.0.1:8081)。\n")
        except Exception as err:
            mod.messagebox.showerror("启动工作台失败", str(err))

    def patch_trainer_manually(self) -> None:
        app = self.app
        mod = _app_mod()
        adapter = app.active_adapter
        trainer_dir = adapter.get_trainer_dir(PROJECT_ROOT)
        if adapter.engine_id == "fizgig":
            if not adapter.is_installed(PROJECT_ROOT):
                mod.messagebox.showwarning("引擎未找到", f"未发现完整的 {adapter.display_name}，请先点击【一键安装 / 同步引擎】。")
                return
            try:
                import train_fizgig_local

                res = train_fizgig_local.apply_fizgig_compatibility_patches(trainer_dir)
                self.check_trainer_status()
                patched_list = res.get("patched") or []
                if patched_list:
                    detail = f"已修补模块：{', '.join(patched_list)}"
                else:
                    detail = "已核查：Fizgig 兼容补丁已处于最新就绪状态。"
                app.monitor.log(f"[系统] {detail}\n")
                mod.messagebox.showinfo("Fizgig 兼容补丁", detail)
            except Exception as err:
                mod.messagebox.showerror("修补失败", str(err))
            return
        if adapter.engine_id != "kohaku":
            mod.messagebox.showinfo("无需手动补丁", f"{adapter.display_name} 当前无需注入兼容补丁。")
            return
        if not adapter.is_installed(PROJECT_ROOT):
            mod.messagebox.showwarning("引擎未找到", "未发现完整的 KohakuMossTrainer（缺少 pyproject.toml 或 src/kohakumoss），请先点击【一键安装 / 同步引擎】。")
            return
        try:
            import train_local

            train_local.apply_compatibility_patches(trainer_dir)
            self.check_trainer_status()
            app.monitor.log("[系统] 已完成 KohakuMossTrainer 全套兼容补丁修复。\n")
            mod.messagebox.showinfo("修复完成", "已注入 PyTorch 兼容补丁与调度器防护！")
        except Exception as err:
            mod.messagebox.showerror("修补失败", str(err))

    @staticmethod
    def force_rmtree(target: Path) -> None:
        """清除只读属性后安全删除临时或残缺目录（兼容 Windows .git pack 只读文件）。"""
        if not target.exists():
            return
        for item in target.rglob("*"):
            try:
                os.chmod(item, stat.S_IWRITE)
            except Exception:
                pass
        try:
            os.chmod(target, stat.S_IWRITE)
        except Exception:
            pass
        shutil.rmtree(target, ignore_errors=True)

    @staticmethod
    def backup_trainer_user_data(trainer_dir: Path, backup_dir: Path) -> None:
        if backup_dir.exists():
            EngineController.force_rmtree(backup_dir)
        for rel in ("runs", os.path.join("configs", "user")):
            src = trainer_dir / rel
            if src.exists():
                dst = backup_dir / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copytree(src, dst, dirs_exist_ok=True)

    @staticmethod
    def restore_trainer_user_data(backup_dir: Path, trainer_dir: Path) -> None:
        if not backup_dir.exists():
            return
        for rel in ("runs", os.path.join("configs", "user")):
            src = backup_dir / rel
            if src.exists():
                dst = trainer_dir / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copytree(src, dst, dirs_exist_ok=True)

    def download_or_clone_trainer(self) -> None:
        app = self.app
        mod = _app_mod()
        adapter = app.active_adapter
        trainer_dir = adapter.get_trainer_dir(PROJECT_ROOT)
        already_ready = adapter.is_installed(PROJECT_ROOT)

        if adapter.engine_id == "fizgig":
            if already_ready:
                proceed = mod.messagebox.askyesno(
                    "Fizgig 引擎已就绪",
                    f"检测到 {trainer_dir.name} 已存在 (当前版本：{get_local_fizgig_version(trainer_dir) or '未知'})。\n"
                    f"是否从官方 GitHub 仓库重新拉取 {FIZGIG_DEFAULT_REF} 同步更新？（将自动保留 user_data/ 与 runs/）",
                )
                if not proceed:
                    return

            cancel_evt = threading.Event()
            prog = create_download_progress_dialog(
                getattr(app, "root", None),
                title="⬇️ 同步 Fizgig 训练引擎源码",
                stage=f"正在从官方 GitHub 仓库拉取 Fizgig ({FIZGIG_DEFAULT_REF})...",
                detail="保留现有 user_data/ 与 runs/，支持 .part 断点续传与隐藏到后台",
                cancel_event=cancel_evt,
            )

            def _on_fiz_prog(got, tot, label):
                app._enqueue_ui(
                    lambda g=got, t=tot, lb=label: prog.set_progress(
                        g,
                        t,
                        stage=f"正在下载/同步 Fizgig ({FIZGIG_DEFAULT_REF})",
                        detail=lb,
                        byte_label="已下载",
                    )
                )

            def _fiz_worker():
                app._enqueue_ui(lambda: app.var_trainer_status.set("⏳ 正在从官方仓库拉取 Fizgig 引擎，请稍候..."))
                app._enqueue_ui(lambda: app.monitor.log(f"[Fizgig] 开始从官方 GitHub 仓库拉取 {FIZGIG_DEFAULT_REF}...\n"))
                try:
                    res = update_fizgig_engine_clean(
                        trainer_dir,
                        PROJECT_ROOT,
                        ref=FIZGIG_DEFAULT_REF,
                        on_log=lambda txt: app._enqueue_ui(lambda t=txt: app.monitor.log(t)),
                        on_progress=_on_fiz_prog,
                        cancel_event=cancel_evt,
                    )
                finally:
                    app._enqueue_ui(prog.close)
                app._enqueue_ui(app.check_trainer_status)
                if res.get("cancelled"):
                    app._enqueue_ui(lambda: app.monitor.log("🟡 [Fizgig] 用户已取消引擎拉取（已保留 .part 断点，下次将自动续传）。\n"))
                    return
                if res.get("ok"):
                    ver_tag = res.get("version") or FIZGIG_DEFAULT_REF
                    app._enqueue_ui(lambda v=ver_tag: mod.messagebox.showinfo("Fizgig 就绪", f"Fizgig (v{v}) 已从仓库拉取完成！"))
                else:
                    err_msg = res.get("error") or "同步失败"
                    app._enqueue_ui(lambda e=err_msg: app.monitor.log(f"❌ [Fizgig] {e}\n"))
                    app._enqueue_ui(lambda e=err_msg: mod.messagebox.showerror("Fizgig 拉取失败", e))

            threading.Thread(target=_fiz_worker, daemon=True).start()
            return

        if adapter.engine_id != "kohaku":
            mod.messagebox.showinfo("敬请期待", f"{adapter.display_name} 一键安装将在后续版本启用。")
            return

        if already_ready:
            proceed = mod.messagebox.askyesno(
                "引擎已就绪",
                "检测到 KohakuMossTrainer 已完整安装！\n"
                "是否拉取官方仓库最新提交并自动重打兼容补丁？（全程保留 runs/ 断点与 configs/user/ 配置）",
            )
            if not proceed:
                return

        cancel_evt = threading.Event()
        prog = create_download_progress_dialog(
            getattr(app, "root", None),
            title="⬇️ 同步 KohakuMossTrainer 源码",
            stage="正在从官方 GitHub 仓库同步 KohakuMossTrainer...",
            detail="保留 runs/ 与 configs/user/，支持 .part 断点续传与兼容补丁修复",
            cancel_event=cancel_evt,
        )

        def _on_kohaku_prog(got, tot, label):
            app._enqueue_ui(
                lambda g=got, t=tot, lb=label: prog.set_progress(
                    g,
                    t,
                    stage="正在下载/同步 KohakuMossTrainer 源码",
                    detail=lb,
                    byte_label="已下载",
                )
            )

        def _worker():
            app._enqueue_ui(lambda: app.var_trainer_status.set("⏳ 正在无损安装/同步 KohakuMossTrainer，请稍候..."))
            app._enqueue_ui(lambda: app.monitor.log("[引擎] 开始执行无损检查与 KohakuMossTrainer 同步...\n"))
            try:
                res = update_trainer_engine_clean(
                    trainer_dir,
                    PROJECT_ROOT,
                    on_log=lambda txt: app._enqueue_ui(lambda t=txt: app.monitor.log(t)),
                    on_progress=_on_kohaku_prog,
                    cancel_event=cancel_evt,
                )
            finally:
                app._enqueue_ui(prog.close)
            app._enqueue_ui(app.check_trainer_status)
            if res.get("cancelled"):
                app._enqueue_ui(lambda: app.monitor.log("🟡 [引擎] 用户已取消 KohakuMossTrainer 同步（已保留 .part 断点，下次将自动续传）。\n"))
                return
            if res.get("ok"):
                app._enqueue_ui(lambda: app.monitor.log("[引擎] KohakuMossTrainer 已同步并完成兼容修补！\n"))
                app._enqueue_ui(lambda: mod.messagebox.showinfo("同步成功", "KohakuMossTrainer 核心引擎已同步至最新提交并完成兼容修补！"))
            else:
                err_msg = res.get("error") or "同步失败"
                app._enqueue_ui(lambda e=err_msg: app.monitor.log(f"❌ [引擎] {e}\n"))
                app._enqueue_ui(lambda e=err_msg: mod.messagebox.showerror("同步失败", e))

        threading.Thread(target=_worker, daemon=True).start()
