from __future__ import annotations

import json
import os
from typing import Any, Dict, List

DEFAULT_STATE_FILE = ".embedforge_state.json"


def _get_state_file_path() -> str:
    # Use workspace root file
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    return os.path.join(base_dir, DEFAULT_STATE_FILE)


def load_session_state(file_path: str | None = None) -> Dict[str, Any]:
    """
    Load saved session state from disk. Returns empty dict on failure or if file doesn't exist.
    """
    path = file_path or _get_state_file_path()
    if not os.path.isfile(path):
        return {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
            return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def save_session_state(state: Dict[str, Any], file_path: str | None = None) -> bool:
    """
    Save session state dictionary to disk.
    """
    path = file_path or _get_state_file_path()
    try:
        current = load_session_state(path)
        current.update(state)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(current, f, indent=2)
        return True
    except Exception as e:
        print(f"Failed to save session state to {path}: {e}")
        return False


def get_last_value(key: str, default: Any = None, file_path: str | None = None) -> Any:
    state = load_session_state(file_path)
    return state.get(key, default)


def set_last_value(key: str, value: Any, file_path: str | None = None) -> bool:
    return save_session_state({key: value}, file_path)


def get_recent_paths(key: str, max_items: int = 5, file_path: str | None = None) -> List[str]:
    state = load_session_state(file_path)
    raw = state.get(key, [])
    if isinstance(raw, list):
        return [str(p) for p in raw if os.path.exists(str(p))][:max_items]
    return []


def add_recent_path(key: str, path_str: str, max_items: int = 5, file_path: str | None = None) -> None:
    if not path_str or not os.path.exists(path_str):
        return
    norm = os.path.abspath(path_str)
    state = load_session_state(file_path)
    current = state.get(key, [])
    if not isinstance(current, list):
        current = []

    # Move to front, deduplicate
    updated = [norm] + [p for p in current if p != norm and os.path.exists(p)]
    state[key] = updated[:max_items]
    save_session_state(state, file_path)
