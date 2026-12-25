"""Modular dual-theme (Dark Mocha & soft daylight paper) Tkinter UI package for Lohnaz Trainer."""

from .app import ModernLocalTrainerGUI, run_gui
from .theme import (
    DARK_PALETTE,
    LIGHT_PALETTE,
    PALETTE,
    THEMES,
    adjust_hex_color,
    apply_dark_theme,
    apply_theme,
    apply_windows_dark_titlebar,
    apply_windows_titlebar_theme,
    build_color_remap,
    get_current_theme_mode,
    normalize_theme_mode,
    resolve_preset_button_bg,
    retheme_widget_tree,
    set_palette_mode,
)

__all__ = [
    "DARK_PALETTE",
    "LIGHT_PALETTE",
    "PALETTE",
    "THEMES",
    "adjust_hex_color",
    "apply_dark_theme",
    "apply_theme",
    "apply_windows_dark_titlebar",
    "apply_windows_titlebar_theme",
    "build_color_remap",
    "get_current_theme_mode",
    "normalize_theme_mode",
    "resolve_preset_button_bg",
    "retheme_widget_tree",
    "set_palette_mode",
    "ModernLocalTrainerGUI",
    "run_gui",
]
