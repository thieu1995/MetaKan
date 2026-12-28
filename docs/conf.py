"""Build the guide with the lightweight docs dependencies only."""
from pathlib import Path
import tomllib

project = "MetaKAN"
author = "Nguyen Van Thieu"
copyright = "2026, Nguyen Van Thieu"
root = Path(__file__).resolve().parents[1]
version = release = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]

extensions = ["myst_parser"]
myst_heading_anchors = 3
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]
html_theme = "furo"
html_title = f"MetaKAN {version}"
html_static_path = ["_static"]
html_css_files = ["metakan.css"]
html_theme_options = {
    "source_repository": "https://github.com/thieu1995/MetaKan/",
    "source_branch": "main",
    "source_directory": "docs/",
    "light_css_variables": {"color-brand-primary": "#00675f", "color-brand-content": "#00675f"},
    "dark_css_variables": {"color-brand-primary": "#70e5d2", "color-brand-content": "#70e5d2"},
}
