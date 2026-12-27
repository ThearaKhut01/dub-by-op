# app/core/project_store.py
"""SQLite project persistence, isolated per-project workspaces, and reusable Design/Brand presets."""

from __future__ import annotations

from contextlib import contextmanager
import datetime
import json
import shutil
import sqlite3
from pathlib import Path
from typing import Dict, Iterator, List, Optional

from app.core.config import StoragePaths
from app.core.models import DesignConfig, ProjectState


class ProjectStore:
    """Stores projects and Design/Brand/Voice presets in %LOCALAPPDATA%\\Dub by OP\\projects\\dub_by_op.db."""

    def __init__(self, paths: StoragePaths) -> None:
        self.paths = paths
        self.db_path = paths.db_file
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def close(self) -> None:
        """No-op hook: every query uses a short-lived context-managed connection that closes immediately."""
        return None

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS projects (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    source_video TEXT,
                    state_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS presets (
                    name TEXT PRIMARY KEY,
                    design_json TEXT NOT NULL,
                    male_voice TEXT NOT NULL,
                    female_voice TEXT NOT NULL,
                    target_language TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS tts_clips (
                    tts_hash TEXT PRIMARY KEY,
                    voice_id TEXT NOT NULL,
                    gender TEXT NOT NULL,
                    text TEXT NOT NULL,
                    audio_path TEXT NOT NULL,
                    duration REAL NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def project_workspace(self, project_id: str) -> Path:
        """Isolated per-project folder under %LOCALAPPDATA%\\Dub by OP\\projects\\<id>\\."""
        folder = self.paths.projects / project_id
        for sub in ("audio", "stems", "dub", "exports", "captions"):
            (folder / sub).mkdir(parents=True, exist_ok=True)
        return folder

    def save_project(self, project: ProjectState) -> None:
        now = datetime.datetime.now().isoformat(timespec="seconds")
        if not project.created_at:
            project.created_at = now
        project.updated_at = now
        self.project_workspace(project.id)
        payload = json.dumps(project.to_dict(), ensure_ascii=False)
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO projects (id, name, source_video, state_json, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    name = excluded.name,
                    source_video = excluded.source_video,
                    state_json = excluded.state_json,
                    updated_at = excluded.updated_at
                """,
                (project.id, project.name, project.source_video, payload, project.created_at, project.updated_at),
            )
            conn.commit()

    def load_project(self, project_id: str) -> Optional[ProjectState]:
        with self._connect() as conn:
            row = conn.execute("SELECT state_json FROM projects WHERE id = ?", (project_id,)).fetchone()
        if row is None:
            return None
        return ProjectState.from_dict(json.loads(row["state_json"]))

    def load_latest_project(self) -> Optional[ProjectState]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT state_json FROM projects ORDER BY updated_at DESC LIMIT 1"
            ).fetchone()
        if row is None:
            return None
        return ProjectState.from_dict(json.loads(row["state_json"]))

    def save_tts_clip(
        self,
        tts_hash: str,
        voice_id: str,
        gender: str,
        text: str,
        audio_path: str,
        duration: float,
    ) -> None:
        """Persist each completed TTS clip immediately to SQLite3 so partial runs survive crashes/restarts."""
        now = datetime.datetime.now().isoformat(timespec="seconds")
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO tts_clips (tts_hash, voice_id, gender, text, audio_path, duration, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(tts_hash) DO UPDATE SET
                    audio_path = excluded.audio_path,
                    duration = excluded.duration,
                    updated_at = excluded.updated_at
                """,
                (tts_hash, voice_id, gender, text, audio_path, float(duration), now),
            )
            conn.commit()

    def lookup_tts_clip(self, tts_hash: str) -> Optional[Dict[str, object]]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT tts_hash, voice_id, gender, text, audio_path, duration FROM tts_clips WHERE tts_hash = ?",
                (tts_hash,),
            ).fetchone()
        if row is None:
            return None
        p = Path(row["audio_path"])
        if not p.exists() or p.stat().st_size <= 100:
            return None
        return dict(row)

    def list_projects(self) -> List[Dict[str, str]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT id, name, source_video, updated_at FROM projects ORDER BY updated_at DESC"
            ).fetchall()
        return [dict(r) for r in rows]

    def delete_project(self, project_id: str, delete_files: bool = True) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM projects WHERE id = ?", (project_id,))
            conn.commit()
        if delete_files:
            folder = self.paths.projects / project_id
            if folder.exists():
                shutil.rmtree(folder, ignore_errors=True)

    def clear_all_projects(self, delete_files: bool = True) -> int:
        projects = self.list_projects()
        with self._connect() as conn:
            conn.execute("DELETE FROM projects")
            conn.commit()
        if delete_files:
            for p in projects:
                folder = self.paths.projects / p["id"]
                if folder.exists():
                    shutil.rmtree(folder, ignore_errors=True)
        return len(projects)

    def save_preset(
        self,
        name: str,
        design: DesignConfig,
        male_voice: str,
        female_voice: str,
        target_language: str,
    ) -> None:
        now = datetime.datetime.now().isoformat(timespec="seconds")
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO presets (name, design_json, male_voice, female_voice, target_language, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(name) DO UPDATE SET
                    design_json = excluded.design_json,
                    male_voice = excluded.male_voice,
                    female_voice = excluded.female_voice,
                    target_language = excluded.target_language,
                    updated_at = excluded.updated_at
                """,
                (
                    name.strip(),
                    json.dumps(design.to_dict(), ensure_ascii=False),
                    male_voice,
                    female_voice,
                    target_language,
                    now,
                ),
            )
            conn.commit()

    def load_preset(self, name: str) -> Optional[Dict[str, object]]:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM presets WHERE name = ?", (name,)).fetchone()
        if row is None:
            return None
        return {
            "name": row["name"],
            "design": DesignConfig.from_dict(json.loads(row["design_json"])),
            "male_voice": row["male_voice"],
            "female_voice": row["female_voice"],
            "target_language": row["target_language"],
            "updated_at": row["updated_at"],
        }

    def list_presets(self) -> List[str]:
        with self._connect() as conn:
            rows = conn.execute("SELECT name FROM presets ORDER BY updated_at DESC").fetchall()
        return [r["name"] for r in rows]

    def delete_preset(self, name: str) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM presets WHERE name = ?", (name,))
            conn.commit()
