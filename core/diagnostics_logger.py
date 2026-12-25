"""Centralized rotating runtime logging, credential redaction, crash reporting, doctor export, and diagnostic bundle export."""

import datetime as _dt
import json
import logging
import os
import platform
import re
import sys
import threading
import traceback
import zipfile
from logging.handlers import RotatingFileHandler
from pathlib import Path

from .config_store import PROJECT_ROOT, load_app_version
from .task_profiles import FORBIDDEN_SECRET_KEYS

_LOGGER_NAME = "lohnaz_trainer"
_LOG_LOCK = threading.Lock()
_ACTIVE_LOG_STATE = {
    "project_root": None,
    "logger": None,
    "orig_sys_hook": None,
    "orig_thread_hook": None,
}

# 敏感凭据与预签名查询参数脱敏正则（确保导出给开发者的任何文本/压缩包零凭据泄露）
_REDACT_PATTERNS = (
    (re.compile(r"\bhf_[A-Za-z0-9_\-]{10,}\b"), "hf_***REDACTED***"),
    (re.compile(r"(?i)(Bearer\s+)[A-Za-z0-9._\-]{10,}"), r"\1***REDACTED***"),
    (re.compile(r"(?i)(X-Amz-Signature=)[^&\s\"']+"), r"\1***REDACTED***"),
    (re.compile(r"(?i)(X-Amz-Credential=)[^&\s\"']+"), r"\1***REDACTED***"),
    (re.compile(r"(?i)(X-Amz-Security-Token=)[^&\s\"']+"), r"\1***REDACTED***"),
    (
        re.compile(
            r'(?i)(["\']?(?:hf_token|kaggle_key|r2_secret_access_key|r2_access_key_id|api_key|access_token|secret_key|password|token)["\']?\s*[:=]\s*["\']?)([^"\'\s,}\]]{4,})(["\']?)'
        ),
        r"\1***REDACTED***\3",
    ),
)


def get_logs_dir(project_root: Path = PROJECT_ROOT) -> Path:
    """返回项目 logs/ 目录并确保已创建。"""
    base = Path(project_root) if project_root else PROJECT_ROOT
    logs_dir = base / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    return logs_dir


def sanitize_log_text(text: str) -> str:
    """对日志、堆栈、命令与配置文本中的敏感密钥和预签名签名做严格脱敏。"""
    out = str(text or "")
    if not out:
        return ""
    for pat, repl in _REDACT_PATTERNS:
        out = pat.sub(repl, out)
    return out


def sanitize_config_for_support(cfg: dict) -> dict:
    """脱敏导出配置字典（剔除 FORBIDDEN_SECRET_KEYS 并清洗全部嵌套字符串）。"""
    if not isinstance(cfg, dict):
        return {}
    forbidden_lower = {k.lower() for k in FORBIDDEN_SECRET_KEYS} | {
        "api_key",
        "secret_key",
        "access_token",
        "password",
    }

    def _walk(obj):
        if isinstance(obj, dict):
            cleaned = {}
            for k, v in obj.items():
                ks = str(k)
                if ks.lower() in forbidden_lower or any(tok in ks.lower() for tok in ("token", "secret", "password", "kaggle_key")):
                    cleaned[ks] = "***REDACTED***" if v else ""
                else:
                    cleaned[ks] = _walk(v)
            return cleaned
        if isinstance(obj, list):
            return [_walk(item) for item in obj]
        if isinstance(obj, tuple):
            return [_walk(item) for item in obj]
        if isinstance(obj, str):
            return sanitize_log_text(obj)
        return obj

    return _walk(cfg)


def shutdown_app_logging() -> None:
    """关闭并清理当前应用日志器句柄（主要用于测试清理或退出收尾）。"""
    with _LOG_LOCK:
        logger = _ACTIVE_LOG_STATE.get("logger")
        if logger is not None:
            for handler in list(logger.handlers):
                try:
                    handler.flush()
                    handler.close()
                except Exception:
                    pass
                logger.removeHandler(handler)
        _ACTIVE_LOG_STATE["logger"] = None
        _ACTIVE_LOG_STATE["project_root"] = None


def init_app_logging(project_root: Path = PROJECT_ROOT) -> logging.Logger:
    """
    幂等初始化全应用轮转日志系统：
    - logs/app.log (INFO, 2MB x 5)
    - logs/errors.log (ERROR, 2MB x 5)
    """
    proj = Path(project_root).resolve() if project_root else PROJECT_ROOT.resolve()
    with _LOG_LOCK:
        cur_logger = _ACTIVE_LOG_STATE.get("logger")
        cur_root = _ACTIVE_LOG_STATE.get("project_root")
        if cur_logger is not None and cur_root == proj and cur_logger.handlers:
            return cur_logger

        if cur_logger is not None:
            for handler in list(cur_logger.handlers):
                try:
                    handler.flush()
                    handler.close()
                except Exception:
                    pass
                cur_logger.removeHandler(handler)

        logs_dir = get_logs_dir(proj)
        logger = logging.getLogger(_LOGGER_NAME)
        logger.setLevel(logging.INFO)
        logger.propagate = False

        fmt = logging.Formatter(
            "%(asctime)s [%(levelname)s] [%(threadName)s] %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )

        app_handler = RotatingFileHandler(
            str(logs_dir / "app.log"),
            maxBytes=2 * 1024 * 1024,
            backupCount=5,
            encoding="utf-8",
            delay=True,
        )
        app_handler.setLevel(logging.INFO)
        app_handler.setFormatter(fmt)

        err_handler = RotatingFileHandler(
            str(logs_dir / "errors.log"),
            maxBytes=2 * 1024 * 1024,
            backupCount=5,
            encoding="utf-8",
            delay=True,
        )
        err_handler.setLevel(logging.ERROR)
        err_handler.setFormatter(fmt)

        logger.addHandler(app_handler)
        logger.addHandler(err_handler)
        _ACTIVE_LOG_STATE["logger"] = logger
        _ACTIVE_LOG_STATE["project_root"] = proj
        return logger


def log_app_event(
    level: str,
    message: str,
    *,
    exc_info=None,
    project_root: Path = PROJECT_ROOT,
) -> None:
    """安全记录应用运行事件或错误（自动脱敏且绝不向外抛出异常）。"""
    try:
        logger = _ACTIVE_LOG_STATE.get("logger") or init_app_logging(project_root)
        lvl_name = str(level or "INFO").strip().upper()
        lvl = getattr(logging, lvl_name, logging.INFO)
        cleaned = sanitize_log_text(str(message or "").rstrip("\r\n"))
        if not cleaned and not exc_info:
            return
        logger.log(lvl, cleaned, exc_info=exc_info)
    except Exception:
        pass


def record_crash_report(
    exc_type,
    exc_value,
    exc_tb,
    *,
    context: dict = None,
    source: str = "uncaught",
    project_root: Path = PROJECT_ROOT,
) -> Path:
    """写入 errors.log 并在 logs/crash_reports/ 生成带上下文快照的独立崩溃报告文件。"""
    proj = Path(project_root).resolve() if project_root else PROJECT_ROOT.resolve()
    init_app_logging(proj)

    tb_raw = "".join(traceback.format_exception(exc_type, exc_value, exc_tb))
    tb_clean = sanitize_log_text(tb_raw)
    ctx_clean = sanitize_config_for_support(context or {})
    now = _dt.datetime.now()
    ts_str = now.strftime("%Y-%m-%d %H:%M:%S")
    stamp = now.strftime("%Y%m%d_%H%M%S_%f")[:21]

    summary = f"[{source}] {getattr(exc_type, '__name__', 'Exception')}: {sanitize_log_text(str(exc_value))}"
    log_app_event("CRITICAL", f"{summary}\n{tb_clean}", project_root=proj)

    crash_dir = get_logs_dir(proj) / "crash_reports"
    crash_dir.mkdir(parents=True, exist_ok=True)
    crash_file = crash_dir / f"crash_{stamp}.txt"

    body_lines = [
        "================================================================",
        f"Lohnaz Trainer Crash / Error Report ({ts_str})",
        "================================================================",
        f"Source        : {source}",
        f"App Version   : {load_app_version()}",
        f"OS            : {platform.platform()}",
        f"Python        : {sys.version.splitlines()[0]}",
        f"Executable    : {sys.executable}",
        f"Summary       : {summary}",
        "",
        "--- Context ---",
        json.dumps(ctx_clean, ensure_ascii=False, indent=2),
        "",
        "--- Traceback ---",
        tb_clean.strip(),
        "",
    ]
    crash_file.write_text("\n".join(body_lines), encoding="utf-8")
    return crash_file


def install_global_exception_hooks(
    *,
    on_error_ui=None,
    context_provider=None,
    project_root: Path = PROJECT_ROOT,
) -> None:
    """安装 sys.excepthook 与 threading.excepthook，将未捕获异常自动落盘并可选通知 UI。"""
    proj = Path(project_root).resolve() if project_root else PROJECT_ROOT.resolve()
    init_app_logging(proj)

    with _LOG_LOCK:
        if _ACTIVE_LOG_STATE["orig_sys_hook"] is None:
            _ACTIVE_LOG_STATE["orig_sys_hook"] = sys.excepthook
        if _ACTIVE_LOG_STATE["orig_thread_hook"] is None and hasattr(threading, "excepthook"):
            _ACTIVE_LOG_STATE["orig_thread_hook"] = threading.excepthook

    orig_sys = _ACTIVE_LOG_STATE["orig_sys_hook"]
    orig_thread = _ACTIVE_LOG_STATE["orig_thread_hook"]

    def _safe_ctx():
        if callable(context_provider):
            try:
                res = context_provider()
                if isinstance(res, dict):
                    return res
            except Exception:
                pass
        return {}

    def _sys_hook(exc_type, exc_value, exc_tb):
        if exc_type is KeyboardInterrupt or issubclass(exc_type, SystemExit):
            if callable(orig_sys):
                orig_sys(exc_type, exc_value, exc_tb)
            return
        try:
            crash_path = record_crash_report(
                exc_type,
                exc_value,
                exc_tb,
                context=_safe_ctx(),
                source="sys.excepthook",
                project_root=proj,
            )
            if callable(on_error_ui):
                tb_txt = sanitize_log_text("".join(traceback.format_exception(exc_type, exc_value, exc_tb)))
                on_error_ui(
                    f"{getattr(exc_type, '__name__', 'Error')}: {sanitize_log_text(str(exc_value))}",
                    tb_txt,
                    crash_path,
                )
        except Exception:
            pass
        if callable(orig_sys):
            try:
                orig_sys(exc_type, exc_value, exc_tb)
            except Exception:
                pass

    def _thread_hook(args):
        exc_type = getattr(args, "exc_type", Exception)
        exc_value = getattr(args, "exc_value", None)
        exc_tb = getattr(args, "exc_traceback", None)
        t_obj = getattr(args, "thread", None)
        t_name = getattr(t_obj, "name", "Thread") if t_obj is not None else "Thread"
        if exc_type is SystemExit:
            return
        try:
            ctx = _safe_ctx()
            ctx["thread_name"] = t_name
            crash_path = record_crash_report(
                exc_type,
                exc_value,
                exc_tb,
                context=ctx,
                source=f"threading.excepthook:{t_name}",
                project_root=proj,
            )
            if callable(on_error_ui):
                tb_txt = sanitize_log_text("".join(traceback.format_exception(exc_type, exc_value, exc_tb)))
                on_error_ui(
                    f"[后台线程 {t_name}] {getattr(exc_type, '__name__', 'Error')}: {sanitize_log_text(str(exc_value))}",
                    tb_txt,
                    crash_path,
                )
        except Exception:
            pass
        if callable(orig_thread) and orig_thread is not _thread_hook:
            try:
                orig_thread(args)
            except Exception:
                pass

    sys.excepthook = _sys_hook
    if hasattr(threading, "excepthook"):
        threading.excepthook = _thread_hook


def export_doctor_report(
    report_text: str,
    raw_report: dict,
    output_path: Path,
    *,
    engine_id: str = "",
    python_exe: str = "",
    project_root: Path = PROJECT_ROOT,
) -> Path:
    """
    导出硬件诊断报告（支持 .txt 人类可读报告或 .json 结构化机器报告），
    并同步留存脱敏后的最新报告缓存到 logs/latest_doctor_report.*。
    """
    proj = Path(project_root).resolve() if project_root else PROJECT_ROOT.resolve()
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    ts = _dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    clean_text = sanitize_log_text(report_text or "")
    clean_raw = sanitize_config_for_support(raw_report or {})
    meta = {
        "exported_at": ts,
        "app_version": load_app_version(),
        "engine_id": str(engine_id or clean_raw.get("engine") or "kohaku"),
        "python_exe": sanitize_log_text(str(python_exe or "")),
        "os": platform.platform(),
        "report": clean_raw,
    }

    logs_dir = get_logs_dir(proj)
    full_txt = (
        f"# Lohnaz Trainer 硬件诊断报告 | {ts} | App v{meta['app_version']}\n"
        f"# Engine: {meta['engine_id']} | Python: {meta['python_exe']}\n\n"
        f"{clean_text}\n"
    )
    try:
        (logs_dir / "latest_doctor_report.txt").write_text(full_txt, encoding="utf-8")
        (logs_dir / "latest_doctor_report.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    except Exception:
        pass

    if out.suffix.lower() == ".json":
        out.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    else:
        out.write_text(full_txt, encoding="utf-8")
    return out


def export_diagnostic_bundle(
    output_zip: Path,
    *,
    project_root: Path = PROJECT_ROOT,
    app_context: dict = None,
    monitor_text: str = "",
    extra_error_text: str = "",
    latest_doctor_text: str = "",
    latest_doctor_raw: dict = None,
) -> Path:
    """
    将全应用运行日志、错误日志、崩溃报告、控制台输出、脱敏配置快照与最新硬件体检报告
    一键打包为标准排障 ZIP 包，便于用户直接发送给开发者定位修复。
    """
    proj = Path(project_root).resolve() if project_root else PROJECT_ROOT.resolve()
    out_zip = Path(output_zip)
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    logs_dir = get_logs_dir(proj)

    ts = _dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    summary = {
        "exported_at": ts,
        "app_version": load_app_version(),
        "os": platform.platform(),
        "python": sys.version,
        "executable": sys.executable,
        "project_root": str(proj),
        "context": sanitize_config_for_support(app_context or {}),
    }

    # 如果未传最新 doctor 报告但 logs/ 下已有缓存，则自动附带
    doc_txt = sanitize_log_text(latest_doctor_text or "")
    doc_raw = sanitize_config_for_support(latest_doctor_raw or {})
    if not doc_txt and (logs_dir / "latest_doctor_report.txt").is_file():
        try:
            doc_txt = sanitize_log_text((logs_dir / "latest_doctor_report.txt").read_text(encoding="utf-8", errors="replace"))
        except Exception:
            pass
    if not doc_raw and (logs_dir / "latest_doctor_report.json").is_file():
        try:
            doc_raw = sanitize_config_for_support(
                json.loads((logs_dir / "latest_doctor_report.json").read_text(encoding="utf-8", errors="replace"))
            )
        except Exception:
            pass

    # 若存在 local_config.json 也附带其严格脱敏快照
    local_cfg_path = proj / "local_config.json"
    if local_cfg_path.is_file():
        try:
            raw_lc = json.loads(local_cfg_path.read_text(encoding="utf-8", errors="replace"))
            summary["local_config_sanitized"] = sanitize_config_for_support(raw_lc)
        except Exception:
            pass

    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("system_summary.json", json.dumps(summary, ensure_ascii=False, indent=2))

        if monitor_text:
            zf.writestr("ui_monitor_tail.txt", sanitize_log_text(monitor_text))
        if extra_error_text:
            zf.writestr("current_error.txt", sanitize_log_text(extra_error_text))
        if doc_txt:
            zf.writestr("latest_doctor_report.txt", doc_txt)
        if doc_raw:
            zf.writestr("latest_doctor_report.json", json.dumps(doc_raw, ensure_ascii=False, indent=2))

        for log_file in sorted(logs_dir.glob("app.log*")):
            if log_file.is_file():
                try:
                    txt = sanitize_log_text(log_file.read_text(encoding="utf-8", errors="replace"))
                    zf.writestr(f"logs/{log_file.name}", txt)
                except Exception:
                    pass

        for err_file in sorted(logs_dir.glob("errors.log*")):
            if err_file.is_file():
                try:
                    txt = sanitize_log_text(err_file.read_text(encoding="utf-8", errors="replace"))
                    zf.writestr(f"logs/{err_file.name}", txt)
                except Exception:
                    pass

        crash_dir = logs_dir / "crash_reports"
        if crash_dir.is_dir():
            crashes = sorted((p for p in crash_dir.glob("crash_*.txt") if p.is_file()), key=lambda p: p.stat().st_mtime, reverse=True)[:10]
            for cf in crashes:
                try:
                    txt = sanitize_log_text(cf.read_text(encoding="utf-8", errors="replace"))
                    zf.writestr(f"crash_reports/{cf.name}", txt)
                except Exception:
                    pass

    return out_zip
