"""Controller handling per-LoRA task profiles, filtering, import/export, and Kaggle project links."""

import json
import sys
import tkinter as tk
import webbrowser
from pathlib import Path
from tkinter import ttk

from core import (
    PROFILE_CATEGORIES,
    audit_profile_privacy,
    build_config_from_preset,
    compute_profile_diff,
    create_continue_task_profile,
    delete_kaggle_kernel,
    delete_task_profile,
    duplicate_task_profile,
    export_task_profile_to_file,
    format_profile_summary,
    get_adapter,
    import_task_profile_from_file,
    list_task_profiles,
    load_task_profile,
    open_in_explorer,
    read_kaggle_credentials,
    record_profile_kaggle_project,
    remove_profile_kaggle_project,
    rename_task_profile,
    sanitize_kaggle_slug,
    sanitize_profile_config,
    sanitize_profile_id,
    save_task_profile,
    toggle_pin_task_profile,
    touch_profile_loaded,
    validate_profile_engine_binding,
)
from ..widgets import FlatButton, SegmentedSelector, show_text_viewer_dialog


def _app_mod():
    return sys.modules["ui.app"]


class ProfileController:
    """Manages task profile CRUD, dirty tracking, import/export, and Kaggle project linking."""

    def __init__(self, app):
        self.app = app

    def has_unsaved_profile_changes(self) -> bool:
        app = self.app
        if not app.active_profile_id or app._active_profile_snapshot is None:
            return False
        return bool(compute_profile_diff(app._active_profile_snapshot, app._collect_raw_params()))

    def confirm_unsaved_profile_before_switch(self) -> bool:
        app = self.app
        mod = _app_mod()
        if not self.has_unsaved_profile_changes():
            return True
        name = (app._active_profile_record or {}).get("name") or app.active_profile_id
        ans = mod.messagebox.askyesnocancel(
            "当前任务档案有未保存修改",
            f"当前任务档案「{name}」的参数已被修改但尚未保存。\n\n"
            "• 点击【是】：先保存修改到当前档案，再切换\n"
            "• 点击【否】：放弃当前修改，直接切换\n"
            "• 点击【取消】：留在本任务继续编辑",
            icon="warning",
        )
        if ans is None:
            return False
        if ans is True:
            return bool(self.save_active_profile(silent=True))
        return True

    @staticmethod
    def _family_short_tag(fam: str, eng: str) -> str:
        f_clean = str(fam or "moss").strip().lower() or "moss"
        e_clean = str(eng or "kohaku").strip().lower() or "kohaku"
        f_disp = {"moss": "MOSS", "anima": "Anima", "krea2": "Krea2", "qwen21": "Qwen21"}.get(f_clean, f_clean)
        return f"[{f_disp}/{e_clean}]"

    def update_active_profile_bar(self) -> None:
        app = self.app
        app._dirty_check_job = None
        ad = app._get_active_adapter() if hasattr(app, "_get_active_adapter") else getattr(app, "active_adapter", None)
        cur_fam = ad.model_family if ad else "moss"
        cur_eng = ad.engine_id if ad else "kohaku"
        cur_tag = self._family_short_tag(cur_fam, cur_eng)
        if app.active_profile_id and app._active_profile_record:
            rec = app._active_profile_record
            name = rec.get("name", app.active_profile_id)
            rec_fam = rec.get("model_family") or (rec.get("config") or {}).get("model_family", cur_fam)
            rec_eng = rec.get("engine") or (rec.get("config") or {}).get("engine", cur_eng)
            rec_tag = self._family_short_tag(rec_fam, rec_eng)
            dirty = self.has_unsaved_profile_changes()
            dirty_suffix = "  *未保存" if dirty else ""
            app.var_active_profile_badge.set(f"📌 {rec_tag} {name}{dirty_suffix}")
            target_display = self.format_quick_choice_label(rec)
            if app.var_quick_profile_select.get() != target_display:
                app.var_quick_profile_select.set(target_display)
        else:
            app.var_active_profile_badge.set(f"📌 {cur_tag} 未绑定草稿（点右方【➕ 另存】保存）")
            if app.var_quick_profile_select.get() != "（未绑定任务档案）":
                app.var_quick_profile_select.set("（未绑定任务档案）")
        if hasattr(app, "refresh_onboarding_checklist"):
            app.refresh_onboarding_checklist()

    @classmethod
    def format_quick_choice_label(cls, record: dict) -> str:
        prefix = "⭐ " if record.get("pinned") else ""
        cfg = record.get("config") or {}
        tc = cfg.get("target_compute", "local")
        badge = {"local": "💻", "kaggle_t4x2": "☁️", "kaggle_t4x1": "⚡"}.get(tc, "🧩")
        fam = record.get("model_family") or cfg.get("model_family") or "moss"
        eng = record.get("engine") or cfg.get("engine") or "kohaku"
        ftag = cls._family_short_tag(fam, eng)
        return f"{prefix}{badge} {ftag} {record.get('name', record.get('id', 'task'))} [{record.get('id', '')}]"

    def sync_quick_profile_combobox(self, all_records: list) -> None:
        app = self.app
        ad = app._get_active_adapter() if hasattr(app, "_get_active_adapter") else getattr(app, "active_adapter", None)
        cur_fam = (ad.model_family if ad else "moss").lower()
        cur_eng = (ad.engine_id if ad else "kohaku").lower()

        same_engine_recs = []
        other_engine_recs = []
        for rec in all_records:
            cfg = rec.get("config") or {}
            rf = str(rec.get("model_family") or cfg.get("model_family") or "moss").strip().lower()
            re_ = str(rec.get("engine") or cfg.get("engine") or "kohaku").strip().lower()
            if (rf, re_) == (cur_fam, cur_eng):
                same_engine_recs.append(rec)
            else:
                other_engine_recs.append(rec)

        choices = ["（未绑定任务档案）"]
        mapping = {}
        for rec in (*same_engine_recs, *other_engine_recs):
            label = self.format_quick_choice_label(rec)
            choices.append(label)
            mapping[label] = rec["id"]
        app._profile_quick_choices = mapping
        if hasattr(app, "cb_quick_profile"):
            app.cb_quick_profile.configure(values=choices)
        if app.active_profile_id and app._active_profile_record:
            cur_lbl = self.format_quick_choice_label(app._active_profile_record)
            if cur_lbl in mapping:
                app.var_quick_profile_select.set(cur_lbl)
                return
        app.var_quick_profile_select.set("（未绑定任务档案）")

    def restore_active_profile_state(self) -> None:
        app = self.app
        if not app.active_profile_id:
            app._active_profile_record = None
            app._active_profile_snapshot = None
            return
        try:
            rec = load_task_profile(app.active_profile_id, app.profiles_dir)
            app._active_profile_record = rec
            app._active_profile_snapshot = sanitize_profile_config(rec.get("config", {}))
        except Exception:
            app.active_profile_id = ""
            app._active_profile_record = None
            app._active_profile_snapshot = None

    def resolve_profile_category_filter_key(self) -> str:
        label = (self.app.var_profile_cat_filter.get() or "全部类型").strip()
        for key, txt in PROFILE_CATEGORIES:
            if txt == label or key == label:
                return key
        return "all"

    def resolve_profile_family_filter_key(self) -> str:
        raw = str(self.app.var_profile_family_filter.get() or "全部模型").strip()
        if not raw or raw == "全部模型":
            return "all"
        return self.app.engine_ctrl.extract_code(raw, "all")

    def refresh_profile_list(self, select_id: str = None) -> None:
        app = self.app
        warnings = []
        all_records = list_task_profiles(app.profiles_dir, warnings=warnings)
        if warnings:
            app.monitor.log(f"⚠️ [任务档案] 跳过 {len(warnings)} 个损坏 JSON 文件：{'; '.join(warnings)}\n")

        self.sync_quick_profile_combobox(all_records)
        filtered = list_task_profiles(
            app.profiles_dir,
            query=app.var_profile_search.get().strip(),
            compute_filter=app.var_profile_compute_filter.get().strip() or "all",
            category_filter=self.resolve_profile_category_filter_key(),
            model_family_filter=self.resolve_profile_family_filter_key(),
        )
        app._profile_records_cache = filtered
        app.var_profile_count_stat.set(f"显示 {len(filtered)} / 共 {len(all_records)} 份档案")

        if not hasattr(app, "profile_tree"):
            return

        cur_sel = select_id or (app.profile_tree.selection()[0] if app.profile_tree.selection() else None)
        for iid in app.profile_tree.get_children():
            app.profile_tree.delete(iid)

        for rec in filtered:
            sm = format_profile_summary(rec)
            name_disp = rec["name"]
            if rec["id"] == app.active_profile_id:
                name_disp = f"▶ {name_disp}"
            app.profile_tree.insert(
                "",
                tk.END,
                iid=rec["id"],
                values=(
                    sm["pinned_icon"],
                    name_disp,
                    sm["compute_label"],
                    sm["algo_spec"],
                    sm["steps_lr"],
                    sm["cloud_src"],
                    sm["updated_short"],
                ),
            )

        target_iid = None
        if cur_sel and app.profile_tree.exists(cur_sel):
            target_iid = cur_sel
        elif app.active_profile_id and app.profile_tree.exists(app.active_profile_id):
            target_iid = app.active_profile_id
        elif filtered:
            target_iid = filtered[0]["id"]

        if target_iid:
            app.profile_tree.selection_set(target_iid)
            app.profile_tree.focus(target_iid)
            self.on_profile_tree_select()
        else:
            self.render_profile_detail(None)

    def reset_profile_filters(self) -> None:
        app = self.app
        app.var_profile_search.set("")
        app.var_profile_compute_filter.set("all")
        app.var_profile_cat_filter.set("全部类型")
        if hasattr(app, "var_profile_family_filter"):
            app.var_profile_family_filter.set("全部模型")
        self.refresh_profile_list()

    def get_selected_profile_id(self) -> str:
        app = self.app
        if not hasattr(app, "profile_tree"):
            return ""
        sel = app.profile_tree.selection()
        return str(sel[0]) if sel else ""

    def find_cached_profile(self, profile_id: str):
        for rec in self.app._profile_records_cache:
            if rec.get("id") == profile_id:
                return rec
        return None

    def render_profile_kaggle_projects(self, record) -> None:
        app = self.app
        if not hasattr(app, "profile_kproj_tree"):
            return
        app._profile_kproj_rows = {}
        for iid in app.profile_kproj_tree.get_children():
            app.profile_kproj_tree.delete(iid)

        if not record:
            app.var_profile_kproj_title.set("☁️ 关联 Kaggle 训练项目页面（请先选中一份任务档案）")
            return

        kprojs = list(record.get("kaggle_projects") or [])
        app.var_profile_kproj_title.set(
            f"☁️ 档案「{record.get('name', '')}」关联的 Kaggle 训练项目页面（共 {len(kprojs)} 个）"
        )
        for idx, kp in enumerate(kprojs):
            kid = str(kp.get("kernel_id", "") or "").strip()
            if not kid:
                continue
            mode_lbl = "⚡ 交互Notebook" if kp.get("mode") == "interactive" else "🚀 后台批处理"
            t_lbl = str(kp.get("pushed_at") or "").replace("T", " ").rstrip("Z")[:16] or "-"
            iid = f"{record.get('id', 'p')}::{idx}::{kid}"
            app._profile_kproj_rows[iid] = dict(kp)
            app.profile_kproj_tree.insert(
                "",
                tk.END,
                iid=iid,
                values=(
                    kid,
                    kp.get("lora_name", "") or "-",
                    mode_lbl,
                    t_lbl,
                    kp.get("url", ""),
                ),
            )
        kids = app.profile_kproj_tree.get_children()
        if kids:
            app.profile_kproj_tree.selection_set(kids[0])
            app.profile_kproj_tree.focus(kids[0])

    def render_profile_detail(self, record) -> None:
        app = self.app
        self.render_profile_kaggle_projects(record)
        if not hasattr(app, "profile_detail_text"):
            return
        preset_cnt = len(app.active_adapter.get_presets())
        app.profile_detail_text.config(state=tk.NORMAL)
        app.profile_detail_text.delete("1.0", tk.END)
        if not record:
            app.var_profile_detail_title.set("📄 档案详情透视")
            app.profile_detail_text.insert(
                "1.0",
                f"当前暂无选中档案。点击上方【➕ 新建任务档案】可将当前配置保存为独立任务，或基于 {preset_cnt} 套黄金预设快速创建新模板。",
            )
        else:
            sm = format_profile_summary(record)
            active_tag = " [当前激活]" if record.get("id") == app.active_profile_id else ""
            app.var_profile_detail_title.set(f"📄 档案详情：{record.get('name', '')}{active_tag}")
            app.profile_detail_text.insert("1.0", sm["detail_text"])
        app.profile_detail_text.config(state=tk.DISABLED)

    def on_profile_tree_select(self) -> None:
        pid = self.get_selected_profile_id()
        rec = self.find_cached_profile(pid)
        if rec is None and pid:
            try:
                rec = load_task_profile(pid, self.app.profiles_dir)
            except Exception:
                rec = None
        self.render_profile_detail(rec)

    def load_profile_by_id(self, profile_id: str, *, switch_to_tab=None, skip_dirty_check: bool = False) -> bool:
        app = self.app
        mod = _app_mod()
        if app.is_training or app._cloud_busy:
            mod.messagebox.showwarning("任务正在运行", "当前本地训练或云端操作正在进行中，请结束后再切换任务档案。")
            self.update_active_profile_bar()
            return False

        if not skip_dirty_check and not self.confirm_unsaved_profile_before_switch():
            self.update_active_profile_bar()
            return False

        try:
            rec = load_task_profile(profile_id, app.profiles_dir)
            rec_cfg = rec.get("config") or {}
            rec_fam = rec.get("model_family") or rec_cfg.get("model_family", "moss")
            rec_eng = rec.get("engine") or rec_cfg.get("engine", "kohaku")
            try:
                get_adapter(rec_fam, rec_eng)
            except Exception as eng_err:
                mod.messagebox.showwarning(
                    "任务所属引擎暂未接入",
                    f"任务档案「{rec.get('name', profile_id)}」绑定于 [{rec_fam} / {rec_eng}]：\n{eng_err}\n\n已安全拦截载入，当前控制台参数未做修改。",
                )
                self.update_active_profile_bar()
                return False
            rec = touch_profile_loaded(rec["id"], app.profiles_dir)
        except Exception as err:
            mod.messagebox.showerror("载入档案失败", f"无法读取任务档案 [{profile_id}]：\n{err}")
            self.refresh_profile_list()
            return False

        cur_ad = app._get_active_adapter() if hasattr(app, "_get_active_adapter") else app.active_adapter
        prev_pair = (cur_ad.model_family, cur_ad.engine_id)
        app.apply_config_dict(
            rec["config"],
            preserve_missing_env_paths=True,
            preset_id=rec.get("preset_id") or None,
            clear_ephemeral_r2_url=True,
        )
        new_ad = app._get_active_adapter() if hasattr(app, "_get_active_adapter") else app.active_adapter
        app.active_profile_id = rec["id"]
        app._active_profile_record = rec
        app._active_profile_snapshot = sanitize_profile_config(app._collect_raw_params())
        app.save_local_config()
        self.refresh_profile_list(select_id=rec["id"])
        self.update_active_profile_bar()
        if (new_ad.model_family, new_ad.engine_id) != prev_pair:
            app.monitor.log(
                f"[联动切换] 载入任务「{rec['name']}」，已自动切换模型与引擎："
                f"[{prev_pair[0]}/{prev_pair[1]}] -> [{new_ad.model_family}/{new_ad.engine_id}]\n"
            )
        app.monitor.log(f"[任务档案] 已载入「{rec['name']}」(ID={rec['id']}, 算力={rec['config'].get('target_compute')})\n")
        if switch_to_tab is not None:
            app.select_tab(switch_to_tab)
        return True

    def load_selected_profile(self, switch_to_tab=None) -> None:
        mod = _app_mod()
        pid = self.get_selected_profile_id()
        if not pid:
            mod.messagebox.showinfo("提示", "请先在列表中选中要载入的任务档案。")
            return
        self.load_profile_by_id(pid, switch_to_tab=switch_to_tab)

    def on_quick_profile_selected(self, _event=None) -> None:
        app = self.app
        sel_label = app.var_quick_profile_select.get()
        pid = app._profile_quick_choices.get(sel_label)
        if not pid:
            if not app.active_profile_id:
                return
            if not self.confirm_unsaved_profile_before_switch():
                self.update_active_profile_bar()
                return
            app.active_profile_id = ""
            app._active_profile_record = None
            app._active_profile_snapshot = None
            app.save_local_config()
            self.refresh_profile_list()
            self.update_active_profile_bar()
            return
        if pid == app.active_profile_id:
            return
        self.load_profile_by_id(pid)

    def save_active_profile(self, silent: bool = False) -> bool:
        app = self.app
        mod = _app_mod()
        if not app.active_profile_id or not app._active_profile_record:
            if silent:
                return False
            self.open_create_profile_dialog("current")
            return False

        cur = app._active_profile_record
        ad = app._get_active_adapter() if hasattr(app, "_get_active_adapter") else app.active_adapter
        is_match, mismatch_reason = validate_profile_engine_binding(cur, ad.model_family, ad.engine_id)
        if not is_match:
            if not silent:
                mod.messagebox.showwarning(
                    "跨模型/引擎覆盖已拦截",
                    f"{mismatch_reason}\n\n请点击【➕ 另存】创建新任务档案，或先切回该任务对应的模型与引擎。",
                )
            return False
        preset_id = getattr(app, "_active_preset_id", None) or cur.get("preset_id", "")
        try:
            updated = save_task_profile(
                name=cur["name"],
                config=app._collect_raw_params(),
                profiles_dir=app.profiles_dir,
                profile_id=cur["id"],
                category=cur.get("category", "custom"),
                tags=cur.get("tags", []),
                notes=cur.get("notes", ""),
                preset_id=preset_id or "",
                pinned=bool(cur.get("pinned", False)),
                overwrite=True,
            )
            app._active_profile_record = updated
            app._active_profile_snapshot = sanitize_profile_config(app._collect_raw_params())
            app.save_local_config()
            self.refresh_profile_list(select_id=updated["id"])
            self.update_active_profile_bar()
            app.monitor.log(f"[任务档案] 已保存当前参数到「{updated['name']}」\n")
            if not silent:
                mod.messagebox.showinfo("保存成功", f"已将当前本地与云端参数保存至任务档案「{updated['name']}」。")
            return True
        except Exception as err:
            mod.messagebox.showerror("保存失败", str(err))
            return False

    def save_current_to_selected_profile(self) -> None:
        app = self.app
        mod = _app_mod()
        pid = self.get_selected_profile_id()
        if not pid:
            mod.messagebox.showinfo("提示", "请先在列表中选中一个目标档案。")
            return
        rec = self.find_cached_profile(pid) or load_task_profile(pid, app.profiles_dir)
        ad = app._get_active_adapter() if hasattr(app, "_get_active_adapter") else app.active_adapter
        is_match, mismatch_reason = validate_profile_engine_binding(rec, ad.model_family, ad.engine_id)
        if not is_match:
            mod.messagebox.showwarning(
                "跨模型/引擎覆盖已拦截",
                f"{mismatch_reason}\n\n为防止不同模型架构的底模路径和超参互相污染，已禁止跨引擎覆盖保存。请使用【➕ 另存】新建档案。",
            )
            return
        if pid != app.active_profile_id:
            if not mod.messagebox.askyesno(
                "确认覆盖保存",
                f"确定将当前控制台的全部参数覆盖保存到档案「{rec['name']}」吗？",
            ):
                return
        preset_id = getattr(app, "_active_preset_id", None) or rec.get("preset_id", "")
        updated = save_task_profile(
            name=rec["name"],
            config=app._collect_raw_params(),
            profiles_dir=app.profiles_dir,
            profile_id=rec["id"],
            category=rec.get("category", "custom"),
            tags=rec.get("tags", []),
            notes=rec.get("notes", ""),
            preset_id=preset_id or "",
            pinned=bool(rec.get("pinned", False)),
            overwrite=True,
        )
        app.active_profile_id = updated["id"]
        app._active_profile_record = updated
        app._active_profile_snapshot = sanitize_profile_config(app._collect_raw_params())
        app.save_local_config()
        self.refresh_profile_list(select_id=updated["id"])
        self.update_active_profile_bar()
        app.monitor.log(f"[任务档案] 已覆盖保存至「{updated['name']}」\n")
        mod.messagebox.showinfo("保存成功", f"已将当前参数保存至档案「{updated['name']}」并设为当前激活任务。")

    def open_create_profile_dialog(self, default_source: str = "current") -> None:
        app = self.app
        mod = _app_mod()
        ad = app._get_active_adapter() if hasattr(app, "_get_active_adapter") else app.active_adapter
        dlg = app._create_themed_dialog("➕ 新建 / 另存任务档案", "660x520")
        dlg.minsize(640, 490)
        body = tk.Frame(dlg, bg=app.card_bg, padx=14, pady=12)
        body.pack(fill=tk.BOTH, expand=True)
        body.columnconfigure(1, weight=1)

        cur_lora = app.var_lora_name.get().strip() or f"my_{ad.model_family}_lora"
        v_name = tk.StringVar(value=f"{cur_lora}_{app.var_target_compute.get().strip() or 'local'}")
        cat_choices = [(k, lbl) for k, lbl in PROFILE_CATEGORIES if k != "all"]
        v_cat = tk.StringVar(value=cat_choices[-1][1])
        v_tags = tk.StringVar(value="")
        v_notes = tk.StringVar(value="")
        v_source = tk.StringVar(value=default_source if default_source in ("current", "preset", "copy") else "current")
        presets = ad.get_presets()
        preset_choices = [f"{p['id']} | {p['label']}" for p in presets] or ["style | 默认预设"]
        v_preset = tk.StringVar(value=preset_choices[0])
        v_preset_compute = tk.StringVar(value=app.var_target_compute.get().strip() or "local")
        all_existing = list_task_profiles(app.profiles_dir)
        copy_choices = [
            f"{r['id']} | {self._family_short_tag(r.get('model_family') or (r.get('config') or {}).get('model_family', 'moss'), r.get('engine') or (r.get('config') or {}).get('engine', 'kohaku'))} {r['name']}"
            for r in all_existing
        ] or ["（暂无现有档案）"]
        v_copy_src = tk.StringVar(value=copy_choices[0])
        v_sync_lora = tk.BooleanVar(value=True)
        v_load_now = tk.BooleanVar(value=True)

        tk.Label(
            body,
            text=f"🔗 新任务将绑定至当前控制台：{ad.display_name}  [{ad.model_family} / {ad.engine_id}]",
            bg=app.input_bg,
            fg=app.accent_blue,
            font=(app.font_family, 9, "bold"),
            anchor="w",
            padx=8,
            pady=5,
        ).grid(row=0, column=0, columnspan=2, sticky="ew", pady=(0, 8))

        tk.Label(body, text="档案名称:", bg=app.card_bg, fg=app.text_main, font=(app.font_family, 9, "bold")).grid(row=1, column=0, sticky="w", pady=4)
        tk.Entry(body, textvariable=v_name, bg=app.input_bg, fg=app.text_main, insertbackground=app.text_main, relief=tk.FLAT).grid(row=1, column=1, sticky="ew", padx=(8, 0), pady=4)

        tk.Label(body, text="任务分类:", bg=app.card_bg, fg=app.text_main, font=(app.font_family, 9)).grid(row=2, column=0, sticky="w", pady=4)
        ttk.Combobox(body, textvariable=v_cat, values=[lbl for _k, lbl in cat_choices], state="readonly").grid(row=2, column=1, sticky="ew", padx=(8, 0), pady=4)

        tk.Label(body, text="标签 (逗号隔开):", bg=app.card_bg, fg=app.text_main, font=(app.font_family, 9)).grid(row=3, column=0, sticky="w", pady=4)
        tk.Entry(body, textvariable=v_tags, bg=app.input_bg, fg=app.text_main, insertbackground=app.text_main, relief=tk.FLAT).grid(row=3, column=1, sticky="ew", padx=(8, 0), pady=4)

        tk.Label(body, text="初始化来源:", bg=app.card_bg, fg=app.text_main, font=(app.font_family, 9, "bold")).grid(row=4, column=0, sticky="w", pady=6)
        src_frame = tk.Frame(body, bg=app.card_bg)
        src_frame.grid(row=4, column=1, sticky="ew", padx=(8, 0), pady=6)

        preset_row = tk.Frame(body, bg=app.card_bg)
        preset_row.grid(row=5, column=0, columnspan=2, sticky="ew", pady=4)
        preset_row.columnconfigure(1, weight=1)
        tk.Label(preset_row, text="黄金预设:", bg=app.card_bg, fg=app.accent_blue, font=(app.font_family, 8, "bold")).grid(row=0, column=0, sticky="w", pady=2)
        ttk.Combobox(preset_row, textvariable=v_preset, values=preset_choices, state="readonly").grid(row=0, column=1, sticky="ew", padx=(8, 0), pady=2)
        tk.Label(preset_row, text="目标算力:", bg=app.card_bg, fg=app.accent_blue, font=(app.font_family, 8, "bold")).grid(row=1, column=0, sticky="w", pady=4)
        SegmentedSelector(
            preset_row,
            variable=v_preset_compute,
            options=[
                ("local", "💻 本机", app.accent_blue),
                ("kaggle_t4x2", "☁️ 双卡T4", app.accent_green),
                ("kaggle_t4x1", "⚡ 单卡T4", app.accent_yellow),
            ],
        ).grid(row=1, column=1, sticky="ew", padx=(8, 0), pady=4)

        copy_row = tk.Frame(body, bg=app.card_bg)
        copy_row.grid(row=6, column=0, columnspan=2, sticky="ew", pady=4)
        copy_row.columnconfigure(1, weight=1)
        tk.Label(copy_row, text="复制源档案:", bg=app.card_bg, fg=app.accent_purple, font=(app.font_family, 8, "bold")).grid(row=0, column=0, sticky="w")
        ttk.Combobox(copy_row, textvariable=v_copy_src, values=copy_choices, state="readonly").grid(row=0, column=1, sticky="ew", padx=(8, 0))

        def _toggle_src_rows():
            mode = v_source.get()
            if mode == "preset":
                preset_row.grid()
                copy_row.grid_remove()
            elif mode == "copy":
                preset_row.grid_remove()
                copy_row.grid()
            else:
                preset_row.grid_remove()
                copy_row.grid_remove()
            dlg.update_idletasks()
            req_w = max(dlg.winfo_width(), 660)
            req_h = dlg.winfo_reqheight()
            if req_h > dlg.winfo_height():
                dlg.geometry(f"{req_w}x{req_h}")

        SegmentedSelector(
            src_frame,
            variable=v_source,
            options=[
                ("current", "保存当前参数", app.accent_green),
                ("preset", f"基于 {len(presets)} 套黄金预设", app.accent_blue),
                ("copy", "复制已有档案", app.accent_purple),
            ],
            command=_toggle_src_rows,
            padx=8,
        ).pack(fill=tk.X)

        tk.Label(body, text="任务备注:", bg=app.card_bg, fg=app.text_main, font=(app.font_family, 9)).grid(row=7, column=0, sticky="w", pady=4)
        tk.Entry(body, textvariable=v_notes, bg=app.input_bg, fg=app.text_main, insertbackground=app.text_main, relief=tk.FLAT).grid(row=7, column=1, sticky="ew", padx=(8, 0), pady=4)

        mod.ToggleButton(
            body,
            variable=v_sync_lora,
            text_on="同步将 LoRA 名称与云端 Slug 对齐此任务名（防产出撞名）",
            text_off="保持现有 LoRA 名称与云端 Slug 不变",
            on_bg=app.accent_blue,
            pady=3,
        ).grid(row=8, column=0, columnspan=2, sticky="w", pady=(6, 4))

        mod.ToggleButton(
            body,
            variable=v_load_now,
            text_on="创建后立即切换并绑定为当前激活任务",
            text_off="仅保存到档案库（保持当前控制台不变）",
            on_bg=app.accent_green,
            pady=3,
        ).grid(row=9, column=0, columnspan=2, sticky="w", pady=(0, 8))

        def _submit():
            try:
                name = v_name.get().strip()
                if not name:
                    mod.messagebox.showerror("名称不能为空", "请填写任务档案名称。", parent=dlg)
                    return
                cat_key = next((k for k, lbl in cat_choices if lbl == v_cat.get()), "custom")
                src_mode = v_source.get()
                chosen_preset_id = getattr(app, "_active_preset_id", None) or ""

                if src_mode == "preset":
                    chosen_preset_id = v_preset.get().split("|", 1)[0].strip()
                    cfg = build_config_from_preset(
                        chosen_preset_id,
                        v_preset_compute.get(),
                        app._collect_raw_params(),
                        lora_name=sanitize_profile_id(name, "my_moss_lora") if v_sync_lora.get() else "",
                        model_family=app.active_adapter.model_family,
                        engine=app.active_adapter.engine_id,
                    )
                elif src_mode == "copy":
                    if not all_existing:
                        mod.messagebox.showerror("暂无档案", f"当前档案库为空，请选择“保存当前参数”或“基于 {len(presets)} 套黄金预设”。", parent=dlg)
                        return
                    src_id = v_copy_src.get().split("|", 1)[0].strip()
                    src_rec = load_task_profile(src_id, app.profiles_dir)
                    cfg = dict(src_rec["config"])
                    chosen_preset_id = src_rec.get("preset_id", "")
                else:
                    cfg = app._collect_raw_params()

                if v_sync_lora.get() and src_mode != "preset":
                    safe_lora = sanitize_profile_id(name, fallback=cfg.get("lora_name", "my_moss_lora"))
                    cfg["lora_name"] = safe_lora
                    cfg["kaggle_dataset_slug"] = sanitize_kaggle_slug(f"{safe_lora}-data", prefix="moss-data")
                    cfg["kaggle_kernel_slug"] = sanitize_kaggle_slug(f"{safe_lora}-train", prefix="moss-train")

                rec = save_task_profile(
                    name=name,
                    config=cfg,
                    profiles_dir=app.profiles_dir,
                    category=cat_key,
                    tags=v_tags.get(),
                    notes=v_notes.get(),
                    preset_id=chosen_preset_id or "",
                    pinned=False,
                )
            except Exception as err:
                mod.messagebox.showerror("创建档案失败", f"保存任务档案时出错：\n{err}", parent=dlg)
                return

            dlg.destroy()
            if v_load_now.get():
                self.load_profile_by_id(rec["id"], skip_dirty_check=True)
            else:
                self.refresh_profile_list(select_id=rec["id"])
                self.update_active_profile_bar()
            app.monitor.log(f"[任务档案] 已创建新档案「{rec['name']}」(ID={rec['id']})\n")

        btn_bar = tk.Frame(body, bg=app.card_bg)
        btn_bar.grid(row=9, column=0, columnspan=2, sticky="e", pady=(6, 0))
        FlatButton(btn_bar, text="取消", bg=app.input_bg, fg=app.text_sub, padx=14, pady=5, command=dlg.destroy).pack(side=tk.LEFT, padx=(0, 8))
        FlatButton(btn_bar, text="创建档案", bg=app.accent_green, fg=app.on_accent, font=(app.font_family, 9, "bold"), padx=16, pady=5, command=_submit).pack(side=tk.LEFT)
        _toggle_src_rows()

    def open_edit_profile_meta_dialog(self) -> None:
        app = self.app
        mod = _app_mod()
        pid = self.get_selected_profile_id()
        if not pid:
            mod.messagebox.showinfo("提示", "请先在列表中选中要重命名或修改备注的档案。")
            return
        rec = load_task_profile(pid, app.profiles_dir)

        dlg = app._create_themed_dialog(f"✏️ 编辑任务档案：{rec['name']}", "500x310")
        body = tk.Frame(dlg, bg=app.card_bg, padx=14, pady=12)
        body.pack(fill=tk.BOTH, expand=True)
        body.columnconfigure(1, weight=1)

        cat_choices = [(k, lbl) for k, lbl in PROFILE_CATEGORIES if k != "all"]
        cur_cat_lbl = next((lbl for k, lbl in cat_choices if k == rec.get("category")), cat_choices[-1][1])
        v_name = tk.StringVar(value=rec["name"])
        v_cat = tk.StringVar(value=cur_cat_lbl)
        v_tags = tk.StringVar(value=", ".join(rec.get("tags", [])))
        v_notes = tk.StringVar(value=rec.get("notes", ""))
        v_sync = tk.BooleanVar(value=False)

        tk.Label(body, text="档案名称:", bg=app.card_bg, fg=app.text_main, font=(app.font_family, 9, "bold")).grid(row=0, column=0, sticky="w", pady=4)
        tk.Entry(body, textvariable=v_name, bg=app.input_bg, fg=app.text_main, insertbackground=app.text_main, relief=tk.FLAT).grid(row=0, column=1, sticky="ew", padx=(8, 0), pady=4)
        tk.Label(body, text="分类:", bg=app.card_bg, fg=app.text_main, font=(app.font_family, 9)).grid(row=1, column=0, sticky="w", pady=4)
        ttk.Combobox(body, textvariable=v_cat, values=[lbl for _k, lbl in cat_choices], state="readonly").grid(row=1, column=1, sticky="ew", padx=(8, 0), pady=4)
        tk.Label(body, text="标签:", bg=app.card_bg, fg=app.text_main, font=(app.font_family, 9)).grid(row=2, column=0, sticky="w", pady=4)
        tk.Entry(body, textvariable=v_tags, bg=app.input_bg, fg=app.text_main, insertbackground=app.text_main, relief=tk.FLAT).grid(row=2, column=1, sticky="ew", padx=(8, 0), pady=4)
        tk.Label(body, text="备注:", bg=app.card_bg, fg=app.text_main, font=(app.font_family, 9)).grid(row=3, column=0, sticky="w", pady=4)
        tk.Entry(body, textvariable=v_notes, bg=app.input_bg, fg=app.text_main, insertbackground=app.text_main, relief=tk.FLAT).grid(row=3, column=1, sticky="ew", padx=(8, 0), pady=4)

        mod.ToggleButton(
            body,
            variable=v_sync,
            text_on="同时将档案内的 LoRA 名与云端 Slug 改为新名称",
            text_off="仅修改档案名称与备注（不动 LoRA 名与 Slug）",
            on_bg=app.accent_blue,
            pady=3,
        ).grid(row=4, column=0, columnspan=2, sticky="w", pady=8)

        def _save():
            try:
                new_name = v_name.get().strip()
                if not new_name:
                    mod.messagebox.showerror("名称不能为空", "请输入有效任务名称。", parent=dlg)
                    return
                cat_key = next((k for k, lbl in cat_choices if lbl == v_cat.get()), "custom")
                was_active = pid == app.active_profile_id
                updated = rename_task_profile(
                    pid,
                    new_name,
                    app.profiles_dir,
                    update_lora_name=bool(v_sync.get()),
                    update_cloud_slugs=bool(v_sync.get()),
                    category=cat_key,
                    tags=v_tags.get(),
                    notes=v_notes.get(),
                )
            except Exception as err:
                mod.messagebox.showerror("保存修改失败", f"重命名或更新任务档案时出错：\n{err}", parent=dlg)
                return
            dlg.destroy()
            if was_active:
                app.active_profile_id = updated["id"]
                app._active_profile_record = updated
                if v_sync.get():
                    app.apply_config_dict(updated["config"], preserve_missing_env_paths=True, preset_id=updated.get("preset_id") or None)
                    app._active_profile_snapshot = sanitize_profile_config(app._collect_raw_params())
                app.save_local_config()
            self.refresh_profile_list(select_id=updated["id"])
            self.update_active_profile_bar()

        btn_bar = tk.Frame(body, bg=app.card_bg)
        btn_bar.grid(row=5, column=0, columnspan=2, sticky="e", pady=(8, 0))
        FlatButton(btn_bar, text="取消", bg=app.input_bg, fg=app.text_sub, padx=14, pady=4, command=dlg.destroy).pack(side=tk.LEFT, padx=(0, 8))
        FlatButton(btn_bar, text="保存修改", bg=app.accent_blue, fg=app.on_accent, font=(app.font_family, 9, "bold"), padx=14, pady=4, command=_save).pack(side=tk.LEFT)

    def duplicate_selected_profile(self) -> None:
        app = self.app
        mod = _app_mod()
        pid = self.get_selected_profile_id()
        if not pid:
            mod.messagebox.showinfo("提示", "请先选中要复制的任务档案。")
            return
        try:
            dup = duplicate_task_profile(pid, profiles_dir=app.profiles_dir, sync_lora_and_slugs=True)
            self.refresh_profile_list(select_id=dup["id"])
            app.monitor.log(f"[任务档案] 已复制为新档案「{dup['name']}」(ID={dup['id']})\n")
        except Exception as err:
            mod.messagebox.showerror("复制失败", str(err))

    def open_continue_profile_dialog(self) -> None:
        app = self.app
        mod = _app_mod()
        pid = self.get_selected_profile_id() or app.active_profile_id
        if not pid:
            mod.messagebox.showinfo("提示", "请先在列表中选中一个源任务档案作为续炼基底。")
            return
        src = load_task_profile(pid, app.profiles_dir)

        dlg = app._create_themed_dialog(f"🔁 派生续炼/二训任务（源：{src['name']}）", "560x360")
        body = tk.Frame(dlg, bg=app.card_bg, padx=14, pady=12)
        body.pack(fill=tk.BOTH, expand=True)
        body.columnconfigure(1, weight=1)

        v_new_name = tk.StringVar(value=f"{src['name']}_round2")
        v_mode = tk.StringVar(value="init_from")
        v_path = tk.StringVar(value=src["config"].get("resume_path", ""))
        v_steps = tk.StringVar(value=str(src["config"].get("steps", "300")))
        v_lr = tk.StringVar(value=str(src["config"].get("lr", "8e-5")))
        v_notes = tk.StringVar(value=f"继承「{src['name']}」二训")

        tk.Label(body, text="新任务名称:", bg=app.card_bg, fg=app.text_main, font=(app.font_family, 9, "bold")).grid(row=0, column=0, sticky="w", pady=4)
        tk.Entry(body, textvariable=v_new_name, bg=app.input_bg, fg=app.text_main, insertbackground=app.text_main, relief=tk.FLAT).grid(row=0, column=1, columnspan=2, sticky="ew", padx=(8, 0), pady=4)

        tk.Label(body, text="续炼方式:", bg=app.card_bg, fg=app.text_main, font=(app.font_family, 9)).grid(row=1, column=0, sticky="w", pady=5)
        SegmentedSelector(
            body,
            variable=v_mode,
            options=[
                ("init_from", "🧬 继承权重再微调 (Init-From)", app.accent_purple),
                ("resume", "⏩ 断点续炼 (Resume)", app.accent_green),
            ],
        ).grid(row=1, column=1, columnspan=2, sticky="ew", padx=(8, 0), pady=5)

        tk.Label(body, text="权重或断点路径:", bg=app.card_bg, fg=app.text_main, font=(app.font_family, 9)).grid(row=2, column=0, sticky="w", pady=4)
        tk.Entry(body, textvariable=v_path, bg=app.input_bg, fg=app.text_main, insertbackground=app.text_main, relief=tk.FLAT, font=("Consolas", 8)).grid(row=2, column=1, sticky="ew", padx=(8, 4), pady=4)

        def _pick_path():
            if v_mode.get() == "resume":
                p = mod.filedialog.askdirectory(title="选择包含 state.json 与 trainable.safetensors 的断点目录", parent=dlg)
            else:
                p = mod.filedialog.askopenfilename(title="选择已有 .safetensors 权重", filetypes=[("Safetensors", "*.safetensors"), ("All", "*.*")], parent=dlg)
            if p:
                v_path.set(p)

        FlatButton(body, text="浏览...", bg=app.accent_blue, fg=app.on_accent, font=(app.font_family, 8, "bold"), padx=10, pady=2, command=_pick_path).grid(row=2, column=2, pady=4)

        tk.Label(body, text="目标步数 / 学习率:", bg=app.card_bg, fg=app.text_main, font=(app.font_family, 9)).grid(row=3, column=0, sticky="w", pady=4)
        hp_row = tk.Frame(body, bg=app.card_bg)
        hp_row.grid(row=3, column=1, columnspan=2, sticky="ew", padx=(8, 0), pady=4)
        tk.Entry(hp_row, textvariable=v_steps, bg=app.input_bg, fg=app.text_main, insertbackground=app.text_main, relief=tk.FLAT, width=10).pack(side=tk.LEFT, padx=(0, 8))
        tk.Label(hp_row, text="LR:", bg=app.card_bg, fg=app.text_sub, font=(app.font_family, 8)).pack(side=tk.LEFT)
        tk.Entry(hp_row, textvariable=v_lr, bg=app.input_bg, fg=app.text_main, insertbackground=app.text_main, relief=tk.FLAT, width=12).pack(side=tk.LEFT, padx=(4, 0))

        tk.Label(body, text="备注:", bg=app.card_bg, fg=app.text_main, font=(app.font_family, 9)).grid(row=4, column=0, sticky="w", pady=4)
        tk.Entry(body, textvariable=v_notes, bg=app.input_bg, fg=app.text_main, insertbackground=app.text_main, relief=tk.FLAT).grid(row=4, column=1, columnspan=2, sticky="ew", padx=(8, 0), pady=4)

        tk.Label(
            body,
            text="说明：将自动锁定源档案的 Algo/Rank/Alpha/DoRA/LoKr 与云端设置，并生成新 LoRA 名与独立 Kaggle Slug。",
            bg=app.card_bg,
            fg=app.accent_yellow,
            font=(app.font_family, 8),
            wraplength=520,
            justify=tk.LEFT,
        ).grid(row=5, column=0, columnspan=3, sticky="w", pady=(6, 6))

        def _create():
            try:
                nm = v_new_name.get().strip()
                if not nm:
                    mod.messagebox.showerror("名称不能为空", "请填写派生续炼任务名称。", parent=dlg)
                    return
                rec = create_continue_task_profile(
                    pid,
                    new_name=nm,
                    train_mode=v_mode.get(),
                    resume_path=v_path.get(),
                    steps=v_steps.get(),
                    lr=v_lr.get(),
                    notes=v_notes.get(),
                    profiles_dir=app.profiles_dir,
                )
            except Exception as err:
                mod.messagebox.showerror("创建续炼任务失败", f"派生续炼任务档案时出错：\n{err}", parent=dlg)
                return
            dlg.destroy()
            self.load_profile_by_id(rec["id"])

        btn_bar = tk.Frame(body, bg=app.card_bg)
        btn_bar.grid(row=6, column=0, columnspan=3, sticky="e", pady=(6, 0))
        FlatButton(btn_bar, text="取消", bg=app.input_bg, fg=app.text_sub, padx=14, pady=4, command=dlg.destroy).pack(side=tk.LEFT, padx=(0, 8))
        FlatButton(btn_bar, text="创建并载入", bg=app.accent_purple, fg=app.on_accent, font=(app.font_family, 9, "bold"), padx=14, pady=4, command=_create).pack(side=tk.LEFT)

    def toggle_pin_selected_profile(self) -> None:
        app = self.app
        mod = _app_mod()
        pid = self.get_selected_profile_id()
        if not pid:
            mod.messagebox.showinfo("提示", "请先选中要置顶/取消置顶的档案。")
            return
        try:
            updated = toggle_pin_task_profile(pid, app.profiles_dir)
            if pid == app.active_profile_id:
                app._active_profile_record = updated
            self.refresh_profile_list(select_id=updated["id"])
            self.update_active_profile_bar()
        except Exception as err:
            mod.messagebox.showerror("操作失败", str(err))

    def show_selected_profile_diff(self) -> None:
        app = self.app
        mod = _app_mod()
        pid = self.get_selected_profile_id()
        if not pid:
            mod.messagebox.showinfo("提示", "请先选中要对比的任务档案。")
            return
        rec = load_task_profile(pid, app.profiles_dir)
        diffs = compute_profile_diff(rec["config"], app._collect_raw_params())
        if not diffs:
            mod.messagebox.showinfo("完全一致", f"档案「{rec['name']}」与当前控制台参数完全一致，无差异项。")
            return
        lines = [f"档案「{rec['name']}」与当前控制台共有 {len(diffs)} 项差异（左侧=档案保存值，右侧=当前控制台）：\n"]
        for key, old_v, new_v in diffs:
            lines.append(f"• {key}:\n    档案: {old_v!r}\n    当前: {new_v!r}")
        show_text_viewer_dialog(
            app.root,
            f"🔍 参数差异对比：{rec['name']}",
            f"共发现 {len(diffs)} 项不同配置",
            app.accent_peach,
            "\n".join(lines),
            size=(760, 520),
        )

    def show_selected_profile_json(self) -> None:
        app = self.app
        mod = _app_mod()
        pid = self.get_selected_profile_id()
        if not pid:
            mod.messagebox.showinfo("提示", "请先选中要查看 JSON 的任务档案。")
            return
        rec = load_task_profile(pid, app.profiles_dir)
        show_text_viewer_dialog(
            app.root,
            f"🧾 任务档案 JSON：{rec['name']}",
            f"文件路径：{app.profiles_dir / (rec['id'] + '.json')}",
            app.accent_yellow,
            json.dumps(rec, indent=2, ensure_ascii=False),
            size=(760, 540),
        )

    def delete_selected_profile(self) -> None:
        app = self.app
        mod = _app_mod()
        pid = self.get_selected_profile_id()
        if not pid:
            mod.messagebox.showinfo("提示", "请先选中要删除的任务档案。")
            return
        rec = self.find_cached_profile(pid) or load_task_profile(pid, app.profiles_dir)
        if not mod.messagebox.askyesno(
            "确认删除任务档案",
            f"确定删除任务档案「{rec['name']}」({pid}.json) 吗？\n\n"
            "安全提示：仅删除该配置档案 JSON 文件，您的本地图集和 output/ 训练成果权重将完整保留。",
            icon="warning",
        ):
            return
        delete_task_profile(pid, app.profiles_dir)
        if pid == app.active_profile_id:
            app.active_profile_id = ""
            app._active_profile_record = None
            app._active_profile_snapshot = None
            app.save_local_config()
        self.refresh_profile_list()
        self.update_active_profile_bar()
        app.monitor.log(f"[任务档案] 已删除配置档案「{rec['name']}」(图集与权重未受影响)\n")

    def import_profile_dialog(self) -> None:
        app = self.app
        mod = _app_mod()
        src = mod.filedialog.askopenfilename(
            title="导入任务档案或 local_config.json",
            filetypes=[("JSON 配置文件", "*.json"), ("所有文件", "*.*")],
        )
        if not src:
            return
        try:
            rec = import_task_profile_from_file(Path(src), app.profiles_dir)
            self.refresh_profile_list(select_id=rec["id"])
            app.monitor.log(f"[任务档案] 已导入档案「{rec['name']}」(ID={rec['id']})\n")
            if mod.messagebox.askyesno("导入成功", f"已导入任务档案「{rec['name']}」并过滤敏感字段。\n是否立即载入到控制台？"):
                self.load_profile_by_id(rec["id"])
        except Exception as err:
            mod.messagebox.showerror("导入失败", f"无法解析配置文件：\n{err}")

    def export_selected_profile_dialog(self) -> None:
        app = self.app
        mod = _app_mod()
        pid = self.get_selected_profile_id()
        if not pid:
            mod.messagebox.showinfo("提示", "请先选中要导出的任务档案。")
            return
        rec = load_task_profile(pid, app.profiles_dir)
        portable_choice = mod.messagebox.askyesnocancel(
            "选择导出模式",
            f"准备导出任务档案「{rec['name']}」：\n\n"
            "• 点击【是】：导出【便携分享模板】（自动剥离本机路径、Kaggle/HF/R2 账号与私有仓库名、任务 Slug、历史项目链接及临时外链，保留全部训练与架构超参）\n"
            "• 点击【否】：导出【完整本机备份】（保留本机路径与非密钥云端配置，仍绝不含 API Key/Token）\n"
            "• 点击【取消】：中止导出",
        )
        if portable_choice is None:
            return
        suffix = "_portable" if portable_choice else "_backup"
        dest = mod.filedialog.asksaveasfilename(
            title="保存导出的任务档案 JSON",
            defaultextension=".json",
            initialfile=f"{rec['id']}{suffix}.json",
            filetypes=[("JSON 文件", "*.json")],
        )
        if not dest:
            return
        try:
            out_fp = export_task_profile_to_file(rec, Path(dest), portable=bool(portable_choice))
            if portable_choice:
                exported_obj = json.loads(out_fp.read_text(encoding="utf-8"))
                findings = audit_profile_privacy(exported_obj)
                if not findings:
                    notes_tip = (
                        "\n\n💡 提示：本机路径与个人链接已自动脱敏；若自定义【备注 notes】写了个人文字描述，分享前请再复核一眼。"
                        if str(exported_obj.get("notes", "") or "").strip()
                        else ""
                    )
                    mod.messagebox.showinfo(
                        "导出成功 · 隐私自检通过",
                        f"任务档案已成功导出至：\n{out_fp}\n\n"
                        f"✅ 隐私脱敏自检通过（0 项本机路径/个人账号/仓库/密钥残留），可安全分享！{notes_tip}",
                    )
                else:
                    mod.messagebox.showwarning(
                        "导出成功 · 请复核残留字段",
                        f"任务档案已导出至：\n{out_fp}\n\n⚠️ 自检发现以下待确认项：\n• "
                        + "\n• ".join(findings[:6]),
                    )
            else:
                mod.messagebox.showinfo("导出成功", f"任务档案已成功导出至：\n{out_fp}")
        except Exception as err:
            mod.messagebox.showerror("导出失败", str(err))

    def open_profiles_folder(self) -> None:
        mod = _app_mod()
        try:
            open_in_explorer(str(self.app.profiles_dir))
        except Exception as err:
            mod.messagebox.showerror("打开失败", str(err))

    def record_active_profile_kaggle_project(
        self,
        *,
        kernel_id: str,
        url: str = "",
        lora_name: str = "",
        mode: str = "batch",
        accelerator: str = "",
        status: str = "PUSHED",
    ) -> None:
        app = self.app
        if not app.active_profile_id:
            return
        try:
            updated = record_profile_kaggle_project(
                app.active_profile_id,
                kernel_id=kernel_id,
                url=url,
                lora_name=lora_name,
                mode=mode,
                accelerator=accelerator,
                status=status,
                profiles_dir=app.profiles_dir,
            )
            app._active_profile_record = updated
            sel_pid = self.get_selected_profile_id() or updated["id"]
            self.refresh_profile_list(select_id=sel_pid)
            self.update_active_profile_bar()
            app.monitor.log(f"[任务档案] 已登记 Kaggle 项目至档案「{updated['name']}」：{kernel_id}\n")
        except Exception as err:
            app.monitor.log(f"⚠️ [任务档案] 登记 Kaggle 项目记录失败：{err}\n")

    def remove_active_profile_kaggle_project_if_present(self, kernel_id: str) -> None:
        app = self.app
        if not app.active_profile_id:
            return
        try:
            updated, removed = remove_profile_kaggle_project(
                app.active_profile_id,
                kernel_id,
                profiles_dir=app.profiles_dir,
            )
            if removed:
                app._active_profile_record = updated
                sel_pid = self.get_selected_profile_id() or updated["id"]
                self.refresh_profile_list(select_id=sel_pid)
                self.update_active_profile_bar()
                app.monitor.log(f"[任务档案] 已同步清理本地关联记录：{kernel_id}\n")
        except Exception:
            pass

    def get_selected_profile_kaggle_project(self):
        app = self.app
        pid = self.get_selected_profile_id()
        if not pid or not hasattr(app, "profile_kproj_tree"):
            return pid, None
        sel = app.profile_kproj_tree.selection()
        if not sel:
            return pid, None
        proj = getattr(app, "_profile_kproj_rows", {}).get(str(sel[0]))
        return pid, proj

    def open_selected_profile_kaggle_project_url(self) -> None:
        mod = _app_mod()
        pid, proj = self.get_selected_profile_kaggle_project()
        if not pid:
            mod.messagebox.showinfo("提示", "请先选中一份任务档案。")
            return
        if not proj:
            mod.messagebox.showinfo("提示", "请在【关联 Kaggle 训练项目页面】列表中选中一条记录。")
            return
        url = str(proj.get("url") or f"https://www.kaggle.com/code/{proj.get('kernel_id', '')}").strip()
        if url:
            webbrowser.open(url)

    def copy_selected_profile_kaggle_project_url(self) -> None:
        app = self.app
        mod = _app_mod()
        pid, proj = self.get_selected_profile_kaggle_project()
        if not pid or not proj:
            mod.messagebox.showinfo("提示", "请先选中一条 Kaggle 项目记录。")
            return
        url = str(proj.get("url") or f"https://www.kaggle.com/code/{proj.get('kernel_id', '')}").strip()
        try:
            app.root.clipboard_clear()
            app.root.clipboard_append(url)
            app.root.update_idletasks()
            mod.messagebox.showinfo("已复制网址", f"已将 Kaggle 项目网址复制到剪贴板：\n{url}")
        except Exception as err:
            mod.messagebox.showerror("复制失败", str(err))

    def sync_selected_profile_kaggle_project_to_cloud(self) -> None:
        app = self.app
        mod = _app_mod()
        pid, proj = self.get_selected_profile_kaggle_project()
        if not pid or not proj:
            mod.messagebox.showinfo("提示", "请先选中一条 Kaggle 项目记录。")
            return
        kid = str(proj.get("kernel_id", "") or "").strip()
        if "/" in kid:
            owner, slug = kid.split("/", 1)
            app.var_kaggle_username.set(owner.strip())
            app.var_kaggle_kernel_slug.set(slug.strip())
            app.refresh_cloud_sync_summary()
            app.select_tab("cloud")
            app.monitor.log(f"[任务档案] 已将关联 Kaggle 项目 {kid} 同步到【☁️ 云端遥控】页。\n")

    def remove_selected_profile_kaggle_project_local(self) -> None:
        app = self.app
        mod = _app_mod()
        pid, proj = self.get_selected_profile_kaggle_project()
        if not pid or not proj:
            mod.messagebox.showinfo("提示", "请先选中一条要移除的 Kaggle 项目记录。")
            return
        kid = proj["kernel_id"]
        if not mod.messagebox.askyesno(
            "确认仅删除本地记录",
            f"确定从当前档案的本地记录中移除 Kaggle 项目 `{kid}` 吗？\n\n"
            "• 此操作不会联网删除 Kaggle 云端页面（适合你已在 Kaggle 网页端自行删除后清理本地列表）。",
        ):
            return
        try:
            updated, removed = remove_profile_kaggle_project(pid, kid, profiles_dir=app.profiles_dir)
            if removed:
                if pid == app.active_profile_id:
                    app._active_profile_record = updated
                self.refresh_profile_list(select_id=pid)
                self.update_active_profile_bar()
                app.monitor.log(f"[任务档案] 已从档案「{updated['name']}」仅移除本地记录：{kid}\n")
        except Exception as err:
            mod.messagebox.showerror("移除失败", str(err))

    def delete_selected_profile_kaggle_project_remote(self) -> None:
        app = self.app
        mod = _app_mod()
        pid, proj = self.get_selected_profile_kaggle_project()
        if not pid or not proj:
            mod.messagebox.showinfo("提示", "请先选中一条要删除的 Kaggle 项目记录。")
            return
        kid = proj["kernel_id"]
        if not read_kaggle_credentials().get("has_key"):
            mod.messagebox.showwarning("缺少 Kaggle 凭据", "请先在【☁️ 云端遥控】第 1 步导入 kaggle.json 或保存凭据，再执行云端删除。\n若已在网页手工删除，可点击右侧【🧹 仅删本地记录】。")
            return
        if not mod.messagebox.askyesno(
            "⚠️ 高危确认：一键删除云端 + 本地记录",
            f"确定同时永久删除 Kaggle 云端项目 `{kid}` 与本档案关联记录吗？\n\n"
            f"网址：{proj.get('url', '')}\n"
            "• 若仅想清理本地历史，请取消并改点【🧹 仅删本地记录】。",
            icon="warning",
            default="no",
        ):
            return

        def _worker():
            log_cb = lambda s: app._enqueue_ui(lambda txt=s: app.monitor.log(txt))
            ok, msg = delete_kaggle_kernel(kid, cli_info=app._kaggle_cli_info, on_log=log_cb)

            def _after():
                if ok:
                    try:
                        updated, _ = remove_profile_kaggle_project(pid, kid, profiles_dir=app.profiles_dir)
                        if pid == app.active_profile_id:
                            app._active_profile_record = updated
                        self.refresh_profile_list(select_id=pid)
                        self.update_active_profile_bar()
                    except Exception:
                        pass
                    app.var_cloud_job_status.set(f"🗑️ {msg}")
                    mod.messagebox.showinfo("云端与本地均已删除", f"{msg}\n\n已同步清理本地档案中的该条关联记录。")
                else:
                    lower_m = (msg or "").lower()
                    if "未找到" in msg or "404" in lower_m or "not found" in lower_m:
                        if mod.messagebox.askyesno(
                            "云端项目已不存在",
                            f"Kaggle 云端未找到项目 `{kid}`（可能你之前已在网页端删除）。\n\n是否立即将该记录从本地档案中清理？",
                        ):
                            try:
                                updated, _ = remove_profile_kaggle_project(pid, kid, profiles_dir=app.profiles_dir)
                                if pid == app.active_profile_id:
                                    app._active_profile_record = updated
                                self.refresh_profile_list(select_id=pid)
                                self.update_active_profile_bar()
                            except Exception as err:
                                mod.messagebox.showerror("清理本地失败", str(err))
                    else:
                        app.var_cloud_job_status.set("🔴 删除云端任务失败，请查看右侧日志")
                        mod.messagebox.showerror("删除云端项目失败", msg)

            app._enqueue_ui(_after)

        app._run_cloud_worker(f"🗑️ 正在删除 Kaggle 云端项目 {kid}...", _worker)
