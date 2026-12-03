"""Persistent participant study storage (SQLite + optional private GitHub Gist / webhook sync).

Stores only anonymized study metrics and feedback quotes—never uploaded document text.
"""

from __future__ import annotations

import csv
import io
import json
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests

DB_PATH = Path(__file__).parent / "study_responses.db"
GIST_FILE = "conceptgps_study_responses.json"

# Result of the most recent attempt to copy a response to the backup Gist (shown to the researcher)
LAST_BACKUP: dict[str, Any] = {}

CSV_FIELDS = [
    "submitted_at_utc",
    "participant_id",
    "consent_given",
    "doc_title",
    "source_type",
    "goal_mode",
    "budget_minutes",
    "n_concepts",
    "n_prereq_edges",
    "quotes_verified",
    "quiz_answered",
    "quiz_correct",
    "overconfident_gaps_caught",
    "mastered_after_calibration",
    "path_steps",
    "path_minutes",
    "path_expected_gain",
    "linear_baseline_gain",
    "greedy_prereq_violations",
    "elapsed_seconds",
    "baseline_usual_minutes",
    "found_prereq_gap",
    "helpfulness_rating",
    "clarity_rating",
    "would_use_again",
    "what_worked_well",
    "what_to_improve",
]


def _get_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS responses (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            submitted_at_utc TEXT NOT NULL,
            participant_id TEXT NOT NULL,
            payload_json TEXT NOT NULL
        )
        """
    )
    conn.commit()
    return conn


def _secret_or_env(name: str, st_secrets: Any = None) -> str:
    val = os.environ.get(name, "").strip()
    if val:
        return val
    if st_secrets is not None:
        try:
            return str(st_secrets.get(name, "")).strip()
        except Exception:
            return ""
    return ""


def _sync_to_github_gist(all_rows: list[dict[str, Any]], gist_id: str, token: str) -> bool:
    """Backs up anonymized study responses to a private GitHub Gist so data survives redeploys."""
    if not gist_id or not token:
        return False
    try:
        resp = requests.patch(
            f"https://api.github.com/gists/{gist_id}",
            headers={
                "Authorization": f"Bearer {token}",
                "Accept": "application/vnd.github+json",
            },
            json={
                "files": {
                    GIST_FILE: {
                        "content": json.dumps(all_rows, indent=2)
                    }
                }
            },
            timeout=8,
        )
        return resp.status_code in (200, 201)
    except Exception:
        return False


def _gist_headers(token: str) -> dict[str, str]:
    headers = {"Accept": "application/vnd.github+json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def _load_from_github_gist(gist_id: str, token: str) -> list[dict[str, Any]]:
    # A secret Gist can be read with its ID alone; writing to it needs the token
    if not gist_id:
        return []
    try:
        resp = requests.get(f"https://api.github.com/gists/{gist_id}", headers=_gist_headers(token), timeout=8)
        if resp.status_code != 200:
            return []
        files = resp.json().get("files", {})
        raw = files.get(GIST_FILE, {}).get("content", "[]")
        data = json.loads(raw)
        return data if isinstance(data, list) else []
    except Exception:
        return []


def backup_status(st_secrets: Any = None) -> dict[str, Any]:
    """Tells the researcher whether responses are being copied somewhere that survives app restarts."""
    gist_id = _secret_or_env("STUDY_GIST_ID", st_secrets)
    token = _secret_or_env("STUDY_GH_TOKEN", st_secrets)
    webhook = _secret_or_env("STUDY_WEBHOOK_URL", st_secrets)
    status: dict[str, Any] = {"state": "off", "detail": "", "backup_rows": 0, "webhook": bool(webhook)}
    if not gist_id or not token:
        missing = " and ".join(name for name, val in (("STUDY_GIST_ID", gist_id), ("STUDY_GH_TOKEN", token)) if not val)
        status["detail"] = f"{missing} not set"
        return status
    try:
        resp = requests.get(f"https://api.github.com/gists/{gist_id}", headers=_gist_headers(token), timeout=8)
    except Exception as exc:
        status.update(state="error", detail=f"couldn't reach GitHub ({type(exc).__name__})")
        return status
    if resp.status_code in (401, 403):
        status.update(state="error", detail=f"GitHub rejected the token (HTTP {resp.status_code})")
        return status
    if resp.status_code == 404:
        status.update(state="error", detail="GitHub can't find that Gist (check STUDY_GIST_ID)")
        return status
    if resp.status_code != 200:
        status.update(state="error", detail=f"GitHub returned HTTP {resp.status_code}")
        return status
    scopes = resp.headers.get("X-OAuth-Scopes")
    if scopes is not None and "gist" not in [s.strip() for s in scopes.split(",")]:
        status.update(state="error", detail="the token can read but not write Gists (add the gist scope)")
        return status
    try:
        raw = resp.json().get("files", {}).get(GIST_FILE, {}).get("content", "[]")
        rows = json.loads(raw)
        status["backup_rows"] = len(rows) if isinstance(rows, list) else 0
    except Exception:
        status["backup_rows"] = 0
    status["state"] = "on"
    return status


def _post_webhook(row: dict[str, Any], webhook_url: str) -> bool:
    if not webhook_url:
        return False
    try:
        resp = requests.post(webhook_url, json=row, timeout=8)
        return 200 <= resp.status_code < 300
    except Exception:
        return False


def save_response(row: dict[str, Any], st_secrets: Any = None) -> tuple[int, dict[str, bool]]:
    """Persists one anonymized participant submission to SQLite and optional cloud backups."""
    clean_row = {k: row.get(k, "") for k in CSV_FIELDS}
    if not clean_row["submitted_at_utc"]:
        clean_row["submitted_at_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    conn = _get_conn()
    try:
        cur = conn.execute(
            "INSERT INTO responses (submitted_at_utc, participant_id, payload_json) VALUES (?, ?, ?)",
            (
                clean_row["submitted_at_utc"],
                str(clean_row["participant_id"]),
                json.dumps(clean_row),
            ),
        )
        conn.commit()
        row_id = int(cur.lastrowid)
    finally:
        conn.close()

    gist_id = _secret_or_env("STUDY_GIST_ID", st_secrets)
    gh_token = _secret_or_env("STUDY_GH_TOKEN", st_secrets)
    webhook_url = _secret_or_env("STUDY_WEBHOOK_URL", st_secrets)

    all_rows = load_all_responses(st_secrets=st_secrets, include_remote=True)
    # Deduplicate by (submitted_at_utc, participant_id) when merging local + remote
    seen: set[tuple[str, str]] = set()
    merged: list[dict[str, Any]] = []
    for r in all_rows:
        key = (str(r.get("submitted_at_utc", "")), str(r.get("participant_id", "")))
        if key not in seen:
            seen.add(key)
            merged.append(r)

    gist_ok = _sync_to_github_gist(merged, gist_id, gh_token)
    hook_ok = _post_webhook(clean_row, webhook_url)
    if gist_id and gh_token:
        LAST_BACKUP.update(ok=gist_ok, at=clean_row["submitted_at_utc"])
    return row_id, {"sqlite": True, "github_gist": gist_ok, "webhook": hook_ok}


def load_all_responses(
    st_secrets: Any = None, include_remote: bool = True
) -> list[dict[str, Any]]:
    """Returns all saved anonymized responses from local SQLite (merged with Gist if configured)."""
    local_rows: list[dict[str, Any]] = []
    conn = _get_conn()
    try:
        rows = conn.execute("SELECT payload_json FROM responses ORDER BY id ASC").fetchall()
        for (payload,) in rows:
            try:
                local_rows.append(json.loads(payload))
            except Exception:
                continue
    finally:
        conn.close()

    if not include_remote:
        return local_rows

    gist_id = _secret_or_env("STUDY_GIST_ID", st_secrets)
    gh_token = _secret_or_env("STUDY_GH_TOKEN", st_secrets)
    remote_rows = _load_from_github_gist(gist_id, gh_token)

    seen: set[tuple[str, str]] = set()
    merged: list[dict[str, Any]] = []
    for r in remote_rows + local_rows:
        key = (str(r.get("submitted_at_utc", "")), str(r.get("participant_id", "")))
        if key not in seen:
            seen.add(key)
            merged.append(r)
    return merged


def responses_to_csv(rows: list[dict[str, Any]]) -> str:
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=CSV_FIELDS, extrasaction="ignore")
    writer.writeheader()
    for r in rows:
        writer.writerow(r)
    return buf.getvalue()
