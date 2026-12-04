import fcntl
import json
import re
import shutil
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from threading import RLock
from uuid import uuid4


class StoreError(Exception):
    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


class Library:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)
        self.lock = RLock()
        self.lock_file = (root / "voicegen.lock").open("a")
        try:
            fcntl.flock(self.lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            self.lock_file.close()
            raise RuntimeError(f"VoiceGen is already using {root}.") from error

        try:
            for folder in ("takes", "voices"):
                (root / folder).mkdir(exist_ok=True)
            self.db = sqlite3.connect(root / "library.sqlite3", check_same_thread=False)
            self.db.row_factory = sqlite3.Row
            self.db.executescript("""
                PRAGMA journal_mode = WAL;
                CREATE TABLE IF NOT EXISTS takes (
                    id TEXT PRIMARY KEY, mode TEXT NOT NULL, status TEXT NOT NULL,
                    text TEXT NOT NULL, language TEXT NOT NULL, prompt TEXT,
                    model TEXT NOT NULL DEFAULT 'qwen3-tts',
                    voice_id TEXT, voice_name TEXT, second_voice_id TEXT, second_voice_name TEXT,
                    created_at TEXT NOT NULL,
                    duration_seconds REAL, generation_seconds REAL, waveform TEXT, error TEXT
                );
                CREATE TABLE IF NOT EXISTS voices (
                    id TEXT PRIMARY KEY, name TEXT NOT NULL COLLATE NOCASE UNIQUE,
                    prompt TEXT NOT NULL, reference_text TEXT NOT NULL, language TEXT NOT NULL,
                    created_at TEXT NOT NULL, duration_seconds REAL NOT NULL
                );
            """)
            columns = {row["name"] for row in self.db.execute("PRAGMA table_info(takes)")}
            with self.db:
                self.db.execute("BEGIN")
                if "model" not in columns:
                    self.db.execute("ALTER TABLE takes ADD COLUMN model TEXT NOT NULL DEFAULT 'qwen3-tts'")
                if "second_voice_id" not in columns:
                    self.db.execute("ALTER TABLE takes ADD COLUMN second_voice_id TEXT")
                if "second_voice_name" not in columns:
                    self.db.execute("ALTER TABLE takes ADD COLUMN second_voice_name TEXT")
            self.recover()
        except BaseException:
            if hasattr(self, "db"):
                self.db.close()
            self.lock_file.close()
            raise

    @contextmanager
    def transaction(self):
        with self.lock, self.db:
            yield self.db

    def close(self) -> None:
        self.db.close()
        self.lock_file.close()

    def recover(self) -> None:
        with self.transaction() as db:
            db.execute("""
                UPDATE takes SET status = 'failed', error = 'VoiceGen closed before this take finished.'
                WHERE status IN ('queued', 'running')
            """)
            for table, filter_clause in (("takes", "WHERE status = 'ready'"), ("voices", "")):
                rows = db.execute(f"SELECT id FROM {table} {filter_clause}").fetchall()
                expected = {f"{row['id']}.wav" for row in rows}
                for row in rows:
                    if not self.wav(table, row["id"]).is_file():
                        db.execute(f"DELETE FROM {table} WHERE id = ?", (row["id"],))
                for pattern in ("*.wav", "*.part"):
                    for file in (self.root / table).glob(pattern):
                        if file.name not in expected:
                            file.unlink()

    def wav(self, table: str, identifier: str) -> Path:
        return self.root / table / f"{identifier}.wav"

    def audio(self, table: str, identifier: str) -> Path:
        with self.lock:
            row = self.take(identifier) if table == "takes" else self.voice(identifier)
            if table == "takes" and row["status"] != "ready":
                raise StoreError(409, "This take has no finished audio.")
            path = self.wav(table, identifier)
            if not path.is_file():
                raise StoreError(404, "The audio file is missing.")
            return path

    @staticmethod
    def take_payload(row: sqlite3.Row) -> dict:
        take = dict(row)
        if take["waveform"] is not None:
            take["waveform"] = json.loads(take["waveform"])
        if take["status"] == "ready":
            take["audio_url"] = f"/api/v1/takes/{take['id']}/audio"
        return take

    @staticmethod
    def voice_payload(row: sqlite3.Row) -> dict:
        return {**dict(row), "audio_url": f"/api/v1/voices/{row['id']}/audio"}

    def list_takes(self, mode: str | None) -> list[dict]:
        with self.lock:
            if mode is None:
                rows = self.db.execute("SELECT * FROM takes ORDER BY created_at DESC, rowid DESC")
            else:
                rows = self.db.execute(
                    "SELECT * FROM takes WHERE mode = ? ORDER BY created_at DESC, rowid DESC", (mode,)
                )
            return [self.take_payload(row) for row in rows]

    def take(self, identifier: str) -> dict:
        with self.lock:
            row = self.db.execute("SELECT * FROM takes WHERE id = ?", (identifier,)).fetchone()
            if row is None:
                raise StoreError(404, "Take not found.")
            return self.take_payload(row)

    def list_voices(self) -> list[dict]:
        with self.lock:
            return [
                self.voice_payload(row)
                for row in self.db.execute("SELECT * FROM voices ORDER BY name COLLATE NOCASE")
            ]

    def voice(self, identifier: str) -> dict:
        with self.lock:
            row = self.db.execute("SELECT * FROM voices WHERE id = ?", (identifier,)).fetchone()
            if row is None:
                raise StoreError(404, "Saved voice not found.")
            return self.voice_payload(row)

    def queue_take(
        self, mode: str, text: str, language: str, prompt=None, voice_id=None,
        model="qwen3-tts", second_voice_id=None,
    ) -> dict:
        identifier = str(uuid4())
        with self.transaction() as db:
            voice = self.voice(voice_id) if voice_id else None
            second_voice = self.voice(second_voice_id) if second_voice_id else None
            db.execute("""
                INSERT INTO takes (
                    id, mode, status, text, language, prompt, model,
                    voice_id, voice_name, second_voice_id, second_voice_name, created_at
                )
                VALUES (?, ?, 'queued', ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                identifier, mode, text, language, prompt, model,
                voice_id, voice["name"] if voice else None,
                second_voice_id, second_voice["name"] if second_voice else None, now(),
            ))
            return self.take(identifier)

    def busy(self) -> bool:
        with self.lock:
            return self.db.execute(
                "SELECT 1 FROM takes WHERE status IN ('queued', 'running') LIMIT 1"
            ).fetchone() is not None

    def start_take(self, identifier: str) -> None:
        with self.transaction() as db:
            db.execute("UPDATE takes SET status = 'running' WHERE id = ?", (identifier,))

    def finish_take(self, identifier: str, temporary: Path, duration: float, elapsed: float, peaks: list) -> None:
        destination = self.wav("takes", identifier)
        try:
            with self.transaction() as db:
                temporary.replace(destination)
                db.execute("""
                    UPDATE takes SET status = 'ready', duration_seconds = ?, generation_seconds = ?,
                        waveform = ?, error = NULL WHERE id = ?
                """, (duration, elapsed, json.dumps(peaks), identifier))
        except BaseException:
            destination.unlink(missing_ok=True)
            raise

    def fail_take(self, identifier: str, error: str) -> None:
        with self.transaction() as db:
            db.execute("UPDATE takes SET status = 'failed', error = ? WHERE id = ?", (error, identifier))

    def save_voice(self, take_id: str, name: str, transcript: str | None = None) -> dict:
        with self.lock:
            take = self.take(take_id)
            if take["status"] != "ready" or take["mode"] != "design":
                raise StoreError(409, "Save a completed voice audition to create a template.")
            if transcript is None:
                transcript = take["text"]
                if take["model"] == "drama-3":
                    transcript = re.sub(r"\[[^\]]*\]\s*", "", transcript).strip()
            if not transcript:
                raise StoreError(422, "Enter the words spoken in the audition.")
            return self.save_reference(
                name, transcript, take["language"], take["duration_seconds"],
                self.audio("takes", take_id), prompt=take["prompt"],
            )

    def save_reference(
        self, name: str, transcript: str, language: str, duration: float,
        reference: Path | bytes, prompt: str = "",
    ) -> dict:
        identifier = str(uuid4())
        destination = self.wav("voices", identifier)
        temporary = destination.with_suffix(".part")
        try:
            with self.transaction() as db:
                try:
                    db.execute("""
                        INSERT INTO voices (id, name, prompt, reference_text, language, created_at, duration_seconds)
                        VALUES (?, ?, ?, ?, ?, ?, ?)
                    """, (identifier, name, prompt, transcript, language, now(), duration))
                except sqlite3.IntegrityError as error:
                    raise StoreError(409, "A voice with that name already exists.") from error
                if isinstance(reference, bytes):
                    temporary.write_bytes(reference)
                else:
                    shutil.copyfile(reference, temporary)
                temporary.replace(destination)
        except BaseException:
            destination.unlink(missing_ok=True)
            raise
        finally:
            temporary.unlink(missing_ok=True)
        return self.voice(identifier)

    def discard_take(self, identifier: str, allow_active: bool = False) -> None:
        with self.transaction() as db:
            take = self.take(identifier)
            if not allow_active and take["status"] in ("queued", "running"):
                raise StoreError(409, "This take is still generating.")
            self.wav("takes", identifier).unlink(missing_ok=True)
            db.execute("DELETE FROM takes WHERE id = ?", (identifier,))

    def delete_voice(self, identifier: str) -> None:
        with self.transaction() as db:
            self.voice(identifier)
            active = db.execute("""
                SELECT 1 FROM takes
                WHERE (voice_id = ? OR second_voice_id = ?) AND status IN ('queued', 'running') LIMIT 1
            """, (identifier, identifier)).fetchone()
            if active:
                raise StoreError(409, "This voice is generating audio. Try again when it finishes.")
            self.wav("voices", identifier).unlink(missing_ok=True)
            db.execute("DELETE FROM voices WHERE id = ?", (identifier,))
