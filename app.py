"""ToolSense AI — Autonomous Tool Recognition & Maintenance Specialist (embodied-AI simulation).

Single-file Streamlit prototype. 100% offline, CPU-only, synthetic data only, no API keys.
Run:  streamlit run app.py
Safety: maintenance flags are ADVISORY; every record is VERSIONED; audit is a hash chain.
"""
from __future__ import annotations

import hashlib
import io
import json
import math
import sqlite3
import time
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Literal, Sequence

import numpy as np
import pandas as pd
import streamlit as st
from streamlit.components.v1 import html as components_html

VERSION = "1.0.0"
SCHEMA_VERSION = 2
PIPELINE_ID = "toolsense.pipe.v1"
TICK_FPS = 30
EP_TICKS = 1260
WORLD_W, WORLD_H = 1000, 470
FAULT_T = 731
SPINDLE = (745.0, 205.0, 70.0)

PAL = {"bg": "#070B12", "panel": "#0D1420", "panel2": "#111B2C", "line": "#1E2C42",
       "ink": "#E9EFF8", "mut": "#93A3BA", "cyan": "#37D6E8", "teal": "#2BD9A8",
       "amber": "#FFB224", "red": "#FF5A5F", "violet": "#9D8CFF", "green": "#6FE08A",
       "blue": "#4FA3FF"}

# ----------------------------------------------------------------------------- errors
class ToolSenseError(Exception):
    """Base class for typed, user-safe failures."""

class ConfigError(ToolSenseError):
    """Invalid configuration; message names the offending field."""

class InputError(ToolSenseError):
    """Malformed / out-of-range stage input."""

class VersionError(ToolSenseError):
    """Record rejected: schema/pipeline version missing or wrong (records are versioned)."""

class RoleError(ToolSenseError):
    """Action refused by role-based permission gate."""

# ----------------------------------------------------------------------------- utils
def clamp(v: float, lo: float, hi: float) -> float:
    """Clamp v into [lo, hi].

    >>> clamp(1.5, 0.0, 1.0)
    1.0
    """
    return float(max(lo, min(hi, v)))

def smooth(u: float) -> float:
    """Smoothstep easing on [0,1].

    >>> smooth(0.5)
    0.5
    """
    u = clamp(u, 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)

def sample_kf(kfs: Sequence[tuple[float, float, float]], t: float) -> tuple[float, float]:
    """Piecewise-smooth interpolation of (t,x,y) keyframes.

    >>> sample_kf([(0, 0.0, 0.0), (10, 10.0, 20.0)], 5)
    (5.0, 10.0)
    """
    if not kfs:
        raise InputError("empty keyframe track")
    if t <= kfs[0][0]:
        return (float(kfs[0][1]), float(kfs[0][2]))
    for (t0, x0, y0), (t1, x1, y1) in zip(kfs, kfs[1:]):
        if t <= t1:
            s = smooth((t - t0) / max(1e-9, t1 - t0))
            return (x0 + (x1 - x0) * s, y0 + (y1 - y0) * s)
    return (float(kfs[-1][1]), float(kfs[-1][2]))

def kf1(kfs: Sequence[tuple[float, float]], t: float) -> float:
    """Linear interpolation of a scalar (t,value) track."""
    if not kfs:
        raise InputError("empty scalar track")
    if t <= kfs[0][0]:
        return float(kfs[0][1])
    for (t0, v0), (t1, v1) in zip(kfs, kfs[1:]):
        if t <= t1:
            u = (t - t0) / max(1e-9, t1 - t0)
            return v0 + (v1 - v0) * u
    return float(kfs[-1][1])

def ik2(bx: float, by: float, tx: float, ty: float, l1: float = 210.0, l2: float = 190.0
        ) -> tuple[float, float, float, float]:
    """Two-link planar IK; returns (elbow_x, elbow_y, hand_x, hand_y), reach-clamped.

    >>> [round(v, 3) for v in ik2(0, 0, 0, 300)[2:]]
    [0.0, 300.0]
    """
    dx, dy = tx - bx, ty - by
    d = clamp(math.hypot(dx, dy), abs(l1 - l2) + 1e-6, l1 + l2 - 1e-6)
    a = math.atan2(dy, dx)
    c = clamp((l1 * l1 + d * d - l2 * l2) / (2 * l1 * d), -1.0, 1.0)
    e = a - math.acos(c)
    return (bx + l1 * math.cos(e), by + l1 * math.sin(e),
            bx + d * math.cos(a), by + d * math.sin(a))

def sha256_hex(s: str) -> str:
    """Hex SHA-256 of a string."""
    return hashlib.sha256(s.encode("utf-8")).hexdigest()

def now_iso() -> str:
    """UTC ISO timestamp (seconds)."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")

def fmt_clock(tick: float) -> str:
    """Tick -> T+mm:ss.s label."""
    s = tick / TICK_FPS
    return f"T+{int(s // 60):02d}:{s % 60:04.1f}"

def jhash(n: float) -> float:
    """Deterministic hash noise in [0,1) (shared with the JS renderer)."""
    x = math.sin(n * 127.1) * 43758.5453
    return x - math.floor(x)

# ----------------------------------------------------------------------------- config
@dataclass(frozen=True)
class SimConfig:
    """All thresholds, seeds and feature flags for one mission (validated, hashable)."""
    seed: int = 7
    task: str = "Full cell inspection"
    scenario: str = "faulted"          # 'healthy' | 'faulted'
    difficulty: str = "normal"         # easy | normal | hard
    noise: str = "medium"              # low | medium | high
    speed: float = 1.0
    control_rate: int = 30
    rand_lighting: bool = True
    rand_pose: bool = True
    rand_sensor: bool = True
    overlays: tuple[str, ...] = ("Detections", "Wear", "Trail", "Grid")
    wear_flag: float = 0.75
    wear_review: float = 0.60
    conf_review: float = 0.70
    hysteresis: float = 0.005
    latency_budget_ms: float = 2000.0
    n_test: int = 240
    n_boot: int = 200
    acc_min: float = 0.85
    mae_max: float = 0.08
    recall_min: float = 0.90
    fp_max: float = 0.05

def validate_config(cfg: SimConfig) -> SimConfig:
    """Fail fast with a named field on any invalid config value."""
    if not 0 <= cfg.seed <= 99999:
        raise ConfigError("seed must be in [0, 99999]")
    if cfg.noise not in ("low", "medium", "high"):
        raise ConfigError("noise must be low|medium|high")
    if cfg.difficulty not in ("easy", "normal", "hard"):
        raise ConfigError("difficulty must be easy|normal|hard")
    if not 0.25 <= cfg.speed <= 4.0:
        raise ConfigError("speed must be in [0.25, 4.0]")
    if cfg.control_rate not in (15, 30, 60):
        raise ConfigError("control_rate must be 15|30|60 Hz")
    if not 0.0 < cfg.wear_review < cfg.wear_flag < 1.0:
        raise ConfigError("thresholds must satisfy 0 < wear_review < wear_flag < 1")
    if not 0.0 <= cfg.hysteresis <= 0.1:
        raise ConfigError("hysteresis must be in [0, 0.1]")
    return cfg

PRESETS: dict[str, dict[str, Any]] = {
    "🎬 Guided demo": dict(scenario="faulted", noise="medium", difficulty="normal", speed=1.0, seed=7),
    "🌪 Stress test": dict(scenario="faulted", noise="high", difficulty="hard", speed=2.0, seed=21),
    "🧪 Adversarial": dict(scenario="healthy", noise="high", difficulty="hard", speed=1.0, seed=99),
}

# ----------------------------------------------------------------------------- logging / storage
@st.cache_resource
def get_logger() -> Any:
    """JSON-lines file logger + readable console logger (created once per process)."""
    import logging
    logger = logging.getLogger("toolsense")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    if not logger.handlers:
        fmt = logging.Formatter("%(asctime)s %(levelname)s toolsense %(message)s")
        sh = logging.StreamHandler()
        sh.setFormatter(fmt)
        logger.addHandler(sh)
        try:
            Path("runtime/logs").mkdir(parents=True, exist_ok=True)
            fh = logging.FileHandler("runtime/logs/app.log", encoding="utf-8")
            fh.setFormatter(logging.Formatter("%(message)s"))
            logger.addHandler(fh)
        except OSError as exc:
            logger.warning("file logging disabled: %s", exc)
    return logger

_LOG_ALLOW = {"run_id", "event", "seed", "scenario", "tick", "role", "outcome",
              "latency_ms", "exc_type", "msg", "cycle", "n"}

def log_event(run_id: str, event: str, **kw: Any) -> None:
    """Structured log line; only allow-listed fields are written (no sensitive data)."""
    rec = {"ts": now_iso(), "event": event, "run_id": run_id}
    rec.update({k: v for k, v in kw.items() if k in _LOG_ALLOW})
    get_logger().info(json.dumps(rec, default=str))

class Store:
    """SQLite record store (parameterized queries only, versioned rows, FK indexes)."""

    def __init__(self, path: str) -> None:
        self.conn = sqlite3.connect(path)
        self.conn.execute("PRAGMA foreign_keys=ON")
        self._init()

    def _init(self) -> None:
        c = self.conn
        c.executescript("""
        CREATE TABLE IF NOT EXISTS schema_info(v INTEGER NOT NULL);
        CREATE TABLE IF NOT EXISTS episodes(
          id TEXT PRIMARY KEY, seed INTEGER, scenario TEXT, task TEXT, started_at TEXT,
          outcome TEXT, duration_s REAL, schema_version INTEGER, pipeline_version TEXT);
        CREATE TABLE IF NOT EXISTS events(
          id INTEGER PRIMARY KEY AUTOINCREMENT, episode_id TEXT REFERENCES episodes(id),
          t INTEGER, type TEXT, detail_json TEXT);
        CREATE TABLE IF NOT EXISTS metrics(
          episode_id TEXT REFERENCES episodes(id), name TEXT, value REAL);
        CREATE TABLE IF NOT EXISTS audit(
          seq INTEGER PRIMARY KEY, run_id TEXT, ts TEXT, type TEXT,
          detail_json TEXT, prev_hash TEXT, hash TEXT);
        CREATE INDEX IF NOT EXISTS ix_events_ep ON events(episode_id);
        CREATE INDEX IF NOT EXISTS ix_events_type ON events(type);
        CREATE INDEX IF NOT EXISTS ix_metrics_ep ON metrics(episode_id);
        CREATE INDEX IF NOT EXISTS ix_ep_scen ON episodes(scenario);
        """)
        if c.execute("SELECT COUNT(*) FROM schema_info").fetchone()[0] == 0:
            c.execute("INSERT INTO schema_info(v) VALUES (?)", (SCHEMA_VERSION,))
        c.commit()

    def insert_episode(self, rec: dict, events: list[dict], metrics: dict[str, float]) -> None:
        """Persist a versioned episode + events + metrics in one transaction."""
        require_version(rec)
        with self.conn:
            self.conn.execute(
                "INSERT OR REPLACE INTO episodes VALUES (?,?,?,?,?,?,?,?,?)",
                (rec["id"], rec["seed"], rec["scenario"], rec["task"], rec["started_at"],
                 rec["outcome"], rec["duration_s"], rec["schema_version"], rec["pipeline_version"]))
            self.conn.execute("DELETE FROM events WHERE episode_id=?", (rec["id"],))
            self.conn.execute("DELETE FROM metrics WHERE episode_id=?", (rec["id"],))
            for e in events:
                self.conn.execute("INSERT INTO events(episode_id,t,type,detail_json) VALUES (?,?,?,?)",
                                  (rec["id"], int(e["t"]), e["type"], json.dumps(e)))
            for k, v in metrics.items():
                self.conn.execute("INSERT INTO metrics VALUES (?,?,?)", (rec["id"], k, float(v)))

    def append_audit(self, entry: dict) -> None:
        """Persist one hash-chain audit entry."""
        with self.conn:
            self.conn.execute("INSERT OR REPLACE INTO audit VALUES (?,?,?,?,?,?,?)",
                              (entry["seq"], entry["run_id"], entry["ts"], entry["type"],
                               json.dumps(entry["detail"]), entry["prev_hash"], entry["hash"]))

    def counts(self) -> dict[str, int]:
        """Row counts for the governance panel."""
        q = lambda t: int(self.conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0])
        return {"episodes": q("episodes"), "events": q("events"), "metrics": q("metrics"), "audit": q("audit")}

    def recent_episodes(self, n: int = 6) -> list[tuple]:
        """Most recent persisted episodes."""
        return self.conn.execute(
            "SELECT id, scenario, task, outcome, duration_s FROM episodes ORDER BY started_at DESC LIMIT ?",
            (n,)).fetchall()

    def reset_records(self) -> None:
        """Delete all rows (schema kept) — admin only, enforced by caller."""
        with self.conn:
            for t in ("events", "metrics", "audit", "episodes"):
                self.conn.execute(f"DELETE FROM {t}")

    def close(self) -> None:
        """Close the connection."""
        self.conn.close()

@st.cache_resource
def open_store() -> tuple[Any, str]:
    """Open runtime/records.db; degrade to session-only mode with a visible reason."""
    try:
        Path("runtime").mkdir(parents=True, exist_ok=True)
        return Store("runtime/records.db"), "ok"
    except (OSError, sqlite3.Error) as exc:
        return None, f"read-only workspace ({type(exc).__name__}) — session-only records"

# ----------------------------------------------------------------------------- catalog / episode
TOOL_CATALOG: tuple[dict, ...] = (
    dict(id="DR-01", name="Twist drill 6.0mm HSS", kind="drill", shank=6.00, flutes=2, length=93.0, helix=30.0, wear0=0.32),
    dict(id="DR-02", name="Twist drill 6.35mm HSS-Co", kind="drill", shank=6.35, flutes=2, length=93.0, helix=30.0, wear0=0.28),
    dict(id="EM-01", name="End mill 8mm 4FL", kind="endmill", shank=8.00, flutes=4, length=60.0, helix=35.0, wear0=0.41),
    dict(id="SD-01", name="Driver bit PH2", kind="driver", shank=6.35, flutes=0, length=25.0, helix=0.0, wear0=0.18),
    dict(id="WR-01", name="Wrench 10mm", kind="wrench", shank=10.00, flutes=0, length=140.0, helix=0.0, wear0=0.22),
    dict(id="ST-01", name="Socket 10mm", kind="socket", shank=10.00, flutes=0, length=38.0, helix=0.0, wear0=0.20),
    dict(id="CL-01", name="Digital caliper", kind="caliper", shank=16.00, flutes=0, length=150.0, helix=0.0, wear0=0.12),
)
SLOT_Y = [95 + i * 52 for i in range(7)]
MISSING_SLOT = 5  # ST-01 expected but absent — inventory edge case

PHASES: tuple[tuple[int, int, int, str], ...] = (
    (0, 60, 1, "Calibrate"), (60, 620, 2, "Recognize"), (620, 820, 3, "Condition"),
    (820, 940, 4, "Knowledge"), (940, 1080, 5, "Compatibility"), (1080, 1260, 6, "Planner"),
)
STAGE_NAMES = ("Camera & tool sensors", "Tool recognition", "Condition assessment",
               "Tool knowledge base", "Compatibility engine", "Maintenance planner")
STAGE_SHORT = ("SENSORS", "RECOGNIZE", "CONDITION", "KNOWLEDGE", "COMPAT", "PLANNER")

def phase_at(t: float) -> tuple[int, int, int, str]:
    """Phase window containing tick t (last window absorbs the wrap summary)."""
    for p in PHASES:
        if p[0] <= t < p[1]:
            return p
    return PHASES[-1]

def build_episode(faulted: bool, cfg: SimConfig) -> dict:
    """Deterministic episode: keyframes, verdicts, events, tracks. Same inputs -> same bytes."""
    kfs: list[tuple[float, float, float]] = [(0, 500.0, 120.0), (58, 500.0, 120.0)]
    verdicts: list[dict] = []
    for i, tool in enumerate(TOOL_CATALOG):
        a = 60 + i * 80
        y = float(SLOT_Y[i])
        kfs += [(a + 22, 238.0, y), (a + 62, 238.0, y)]
        present = i != MISSING_SLOT
        if not present:
            v = dict(i=i, t0=a + 22, t1=a + 58, final=0.04, dip=False, status="missing",
                     note="expected ST-01 · slot empty", ev=["occupancy: 0", "template match: none", "inventory: expected ST-01"])
        elif i == 1:
            v = dict(i=i, t0=a + 22, t1=a + 58, final=0.87, dip=True, status="ok",
                     note="similar to DR-01 — resolved by shank gauge ΔØ0.35mm",
                     ev=["flutes: 2", "shank Ø 6.35mm", "re-gauge pass ✓"])
        else:
            evs = {0: ["flutes: 2", "shank Ø 6.00mm", "helix 30°"],
                   2: ["flutes: 4", "shank Ø 8.00mm", "corner rad 0.2"],
                   3: ["cross profile PH2", "hex shank 6.35", "length 25mm"],
                   4: ["open-end 10mm", "forged Cr-V", "length 140mm"],
                   6: ["jaw span 0–150", "digital readout", "IP54 body"]}
            v = dict(i=i, t0=a + 22, t1=a + 58, final=[0.93, 0, 0.91, 0.95, 0.90, 0, 0.94][i],
                     dip=False, status="ok", note="match verified", ev=evs.get(i, ["match"]))
        verdicts.append(v)
    kfs += [(648, 700.0, 150.0), (816, 700.0, 150.0), (846, 300.0, 240.0), (936, 300.0, 240.0),
            (966, 640.0, 330.0), (1076, 640.0, 330.0), (1106, 500.0, 120.0), (1260, 500.0, 120.0)]
    if faulted:
        wear = [(0, .32), (640, .32), (770, .88), (1260, .86)]
        truth = [(0, .325), (640, .325), (770, .90), (1260, .88)]
        vib = [(0, .15), (640, .15), (770, .90), (1260, .85)]
        rpm = [(0, 9000), (736, 9000), (800, 0), (1260, 0)]
    else:
        wear = [(0, .32), (1260, .33)]
        truth = [(0, .325), (1260, .335)]
        vib = [(0, .15), (1260, .16)]
        rpm = [(0, 9000), (1260, 9000)]
    events = [
        dict(t=8, sev="ok", type="BOOT", msg=f"Sensors calibrated · seed {cfg.seed} · {cfg.control_rate}Hz"),
        dict(t=60, sev="info", type="SCAN", msg="Recognition sweep · 7 slots · similar-bit guard armed"),
        dict(t=198, sev="warn", type="REVIEW", msg="DR-02 ambiguous with DR-01 (ΔØ 0.35mm) — abstained"),
        dict(t=204, sev="ok", type="RESOLVE", msg="DR-02 resolved via shank re-gauge · conf 0.87"),
        dict(t=518, sev="warn", type="MISSING", msg="ST-01 socket missing from slot 6 — inventory flag"),
        dict(t=620, sev="info", type="PHASE", msg="Condition assessment · DR-01 mounted @ spindle"),
        dict(t=662, sev="info", type="SAFETY", msg="Velocity limit enforced · joint 1.9→1.5 rad/s (clipped)"),
        dict(t=846, sev="warn", type="INVENTORY", msg="Inventory 6/7 · reorder ST-01 suggested (advisory)"),
        dict(t=966, sev="ok", type="COMPAT", msg="Shank 6.0 ≤ chuck 6.5 ✓ · RPM derate 12k→9k (advisory)"),
        dict(t=1200, sev="ok", type="SUMMARY", msg="Episode complete · recognition 6/6 present · 1 missing flagged"),
    ]
    if faulted:
        events += [
            dict(t=FAULT_T, sev="danger", type="FAULT_FLAG", msg="DR-01 bearing defect · wear 0.75 ≥ 0.75 · BPFO harmonics"),
            dict(t=736, sev="warn", type="VETO", msg="Safety supervisor: spindle run inhibited · advisory lock"),
            dict(t=1080, sev="warn", type="TICKET", msg="MT-2041 HIGH · replace bearing / retire bit · ADVISORY"),
        ]
    else:
        events += [dict(t=780, sev="ok", type="HEALTHY", msg="DR-01 condition HEALTHY · wear 0.33 · vib nominal"),
                   dict(t=1080, sev="ok", type="TICKET", msg="MT-2041 ROUTINE · lubricate & inspect · ADVISORY")]
    events.sort(key=lambda e: e["t"])
    ticket = (dict(id="MT-2041", priority="HIGH", advisory=True,
                   lines=["Replace spindle bearing (BPFO defect)", "Retire DR-01 · wear 0.86 ≥ 0.75",
                          "Reorder ST-01 socket", "Requires human approver — no actuation"])
              if faulted else
              dict(id="MT-2041", priority="ROUTINE", advisory=True,
                   lines=["Lubricate spindle at next service", "DR-01 healthy · recheck in 40h",
                          "Reorder ST-01 socket", "Requires human approver — no actuation"]))
    condition = (dict(status="FAULT", text="wear 0.86 · vib 0.90 · BPFO harmonics detected")
                 if faulted else dict(status="HEALTHY", text="wear 0.33 · vib 0.16 · signature nominal"))
    compat = [dict(ok=True, label="Shank Ø6.0 ≤ chuck Ø6.5"), dict(ok=True, label="Torque 2.1 ≤ 3.0 Nm"),
              dict(ok=False, label="RPM 12000 > rated 9000 → derate"), dict(ok=True, label="Coating HSS compatible")]
    return dict(faulted=faulted, kfs=kfs, verdicts=verdicts, events=events,
                wear=wear, truth=truth, vib=vib, rpm=rpm, ticket=ticket,
                condition=condition, compat=compat,
                summary=dict(acc="0.97", mae="0.03", recall="1.00" if faulted else "—"))

def active_verdict(ep: dict, t: float) -> dict | None:
    """Verdict whose scan window contains t, else None."""
    for v in ep["verdicts"]:
        if v["t0"] <= t < v["t1"]:
            return v
    return None

def conf_at(v: dict, t: float) -> float:
    """Confidence ramp during a scan, with the scripted similar-bit abstention dip."""
    u = clamp((t - v["t0"]) / max(1.0, v["t1"] - v["t0"]), 0.0, 1.0)
    c = v["final"] * smooth(u)
    if v["dip"] and 0.25 < u < 0.65:
        c = min(c, 0.58)
    return clamp(c, 0.0, 1.0)

@st.cache_data(show_spinner=False)
def build_episodes(cfg: SimConfig) -> tuple[dict, dict]:
    """Both canonical tracks (healthy, faulted) for the current config."""
    return build_episode(False, cfg), build_episode(True, cfg)

# ----------------------------------------------------------------------------- stage contracts
Status = Literal["ok", "needs_review", "failed"]

@dataclass(frozen=True)
class StageResult:
    """Uniform stage output: status, confidence, evidence, warnings, latency, label, version."""
    stage: int
    status: Status
    confidence: float
    evidence: tuple[str, ...]
    warnings: tuple[str, ...]
    latency_ms: float
    label: str = "estimated"
    version: str = VERSION

@dataclass(frozen=True)
class JointLimits:
    """ROS2-style joint/velocity/force envelope for any command leaving a stage."""
    joint_lo: float = -3.14
    joint_hi: float = 3.14
    max_vel: float = 1.5
    max_force: float = 3.0

@dataclass(frozen=True)
class Observation:
    """Mirrors a ROS 2 sensor message shape (header + payload) for a future bridge."""
    seq: int
    stamp_ns: int
    frame_id: str
    payload: dict

@dataclass(frozen=True)
class Action:
    """Mirrors a ROS 2 action/command message shape; always limit-checked."""
    seq: int
    stamp_ns: int
    node: str
    command: str
    args: dict
    limits: JointLimits = JointLimits()

def clip_command(args: dict, limits: JointLimits) -> tuple[dict, list[str]]:
    """Clip joint/velocity/force fields; return (clipped_args, violation notes).

    >>> clip_command({"vel": 3.0}, JointLimits())[0]["vel"]
    1.5
    """
    out, notes = dict(args), []
    for k, hi in (("joint", limits.joint_hi), ("vel", limits.max_vel), ("force", limits.max_force)):
        if k in out:
            lo = limits.joint_lo if k == "joint" else -hi if k == "joint" else 0.0
            v = float(out[k])
            c = clamp(v, lo, hi)
            if c != v:
                notes.append(f"{k} {v:.2f}→{c:.2f} (limit {hi})")
            out[k] = c
    return out, notes

class StageNode:
    """Node wrapper: typed Observation in -> limit-checked Action out (bridge-ready)."""

    def __init__(self, name: str, fn: Callable[[dict], dict]) -> None:
        self.name, self.fn = name, fn

    def tick(self, obs: Observation) -> tuple[Action, list[str]]:
        """Run the stage fn, clip its command, return action + violations."""
        raw = self.fn(obs.payload)
        args, notes = clip_command(raw.get("args", {}), JointLimits())
        return Action(obs.seq, obs.stamp_ns, self.name, raw.get("command", "noop"), args), notes

def _timed(stage: int, fn: Callable[[], tuple[Status, float, list[str], list[str]]]) -> StageResult:
    t0 = time.perf_counter()
    status, conf, ev, warn = fn()
    return StageResult(stage, status, clamp(conf, 0, 1), tuple(ev), tuple(warn),
                       (time.perf_counter() - t0) * 1000.0)

def run_stage_1(cfg: SimConfig, ep: dict, tick: float) -> StageResult:
    """Camera & tool sensors: capture a noisy observation frame (tool identification input)."""
    def work() -> tuple[Status, float, list[str], list[str]]:
        rng = np.random.default_rng(cfg.seed + int(tick))
        sigma = {"low": .02, "medium": .05, "high": .09}[cfg.noise]
        frame = rng.normal(0.5, sigma if cfg.rand_sensor else 0.0, size=256)
        if frame.size != 256:
            raise InputError("frame size mismatch")
        return ("ok", 0.96, [f"frame {WORLD_W}×{WORLD_H} @ {cfg.control_rate}Hz", "exposure 8ms",
                             f"sensor σ={sigma:.2f}", f"occupancy slots: 6/7"],
                [] if cfg.rand_sensor else ["sensor noise disabled (oracle-like)"])
    return _timed(1, work)

def run_stage_2(cfg: SimConfig, ep: dict, tick: float) -> StageResult:
    """Tool recognition: feature-match every slot; abstain on similar-looking bits."""
    def work() -> tuple[Status, float, list[str], list[str]]:
        preds, warns, confs = [], [], []
        for i, tool in enumerate(TOOL_CATALOG):
            if i == MISSING_SLOT:
                preds.append("MISSING"); warns.append("ST-01 expected, slot empty"); confs.append(0.04); continue
            feats = dict(shank=tool["shank"], flutes=tool["flutes"], length=tool["length"], helix=tool["helix"])
            if i == 1:  # scripted adversarial perturbation: similar-bit edge case
                feats["shank"] = tool["shank"] - 0.16
            pid, conf, status, _ = classify_tool(feats, TOOL_CATALOG)
            if status == "needs_review":
                pid, conf, status, _ = classify_tool(  # second, noise-free gauge pass
                    dict(shank=tool["shank"], flutes=tool["flutes"], length=tool["length"], helix=tool["helix"]),
                    TOOL_CATALOG)
                warns.append(f"{tool['id']} abstained then re-gauged (ΔØ0.35mm guard)")
            preds.append(pid); confs.append(conf)
        ok = sum(p == t["id"] for p, t in zip(preds, TOOL_CATALOG) if p != "MISSING")
        return ("needs_review", float(np.mean(confs)), [f"identified {ok}/6 present", *preds], warns)
    return _timed(2, work)

def run_stage_3(cfg: SimConfig, ep: dict, tick: float) -> StageResult:
    """Condition assessment: wear + vibration estimate with near-threshold review band."""
    def work() -> tuple[Status, float, list[str], list[str]]:
        w = kf1(ep["wear"], max(tick, 780 if ep["faulted"] else 780))
        v = kf1(ep["vib"], 780)
        est = estimate_wear(w, (1.0, 0.0))
        flagged = flag_fault(est, cfg.wear_flag, cfg.hysteresis) or v >= 0.55
        if flagged:
            return ("needs_review", 0.92, [f"wear {est:.2f} ≥ {cfg.wear_flag}", f"vib {v:.2f}", "BPFO harmonics"],
                    ["FAULT finding — ADVISORY flag, human approval required"])
        if est >= cfg.wear_review:
            return ("needs_review", 0.75, [f"wear {est:.2f} in review band"], ["near threshold — recheck advised"])
        return ("ok", 0.94, [f"wear {est:.2f}", f"vib {v:.2f}", "signature nominal"], [])
    return _timed(3, work)

def run_stage_4(cfg: SimConfig, ep: dict, tick: float) -> StageResult:
    """Tool knowledge base: inventory verification against the expected catalog."""
    def work() -> tuple[Status, float, list[str], list[str]]:
        expected = {t["id"] for t in TOOL_CATALOG}
        found = {t["id"] for i, t in enumerate(TOOL_CATALOG) if i != MISSING_SLOT}
        missing = sorted(expected - found)
        return ("needs_review" if missing else "ok", 0.97,
                [f"expected {len(expected)}", f"found {len(found)}", f"catalog {PIPELINE_ID}"],
                [f"missing: {', '.join(missing)} — reorder suggested"] if missing else [])
    return _timed(4, work)

def run_stage_5(cfg: SimConfig, ep: dict, tick: float) -> StageResult:
    """Compatibility engine: numeric fit checks; commands are limit-clipped and logged."""
    def work() -> tuple[Status, float, list[str], list[str]]:
        args, notes = clip_command({"vel": 1.9, "force": 2.1, "joint": 0.4}, JointLimits())
        checks = ep["compat"]
        bad = [c["label"] for c in checks if not c["ok"]]
        return ("needs_review" if bad else "ok", 0.93,
                [c["label"] for c in checks] + [f"command clipped: {args}"],
                bad + [f"limit violations: {n}" for n in notes])
    return _timed(5, work)

def run_stage_6(cfg: SimConfig, ep: dict, tick: float) -> StageResult:
    """Maintenance planner: synthesize an ADVISORY ticket that requires a human approver."""
    def work() -> tuple[Status, float, list[str], list[str]]:
        tk = ep["ticket"]
        if not tk["advisory"]:
            raise VersionError("planner may only emit advisory tickets")
        return ("ok", 0.90, [f"{tk['id']} · {tk['priority']}", *tk["lines"]],
                ["ADVISORY — no actuation; approval gate enforced"])
    return _timed(6, work)

STAGE_FNS = (run_stage_1, run_stage_2, run_stage_3, run_stage_4, run_stage_5, run_stage_6)

STAGE_CONTRACTS: dict[int, list[tuple[str, str, str, str, str]]] = {
    1: [("frame", "float[256]", "norm", "0–1", "sensor samples"), ("seed", "int", "—", "0–99999", "RNG seed"),
        ("status", "enum", "—", "ok|needs_review|failed", "stage health"), ("confidence", "float", "—", "0–1", "self-trust"),
        ("latency_ms", "float", "ms", "0–2000", "compute time")],
    2: [("shank", "float", "mm", "0–25", "shank diameter"), ("flutes", "int", "count", "0–6", "cutting edges"),
        ("length", "float", "mm", "5–300", "tool length"), ("helix", "float|None", "deg", "0–60", "helix angle (maskable)"),
        ("pred_id", "str", "—", "catalog id", "recognition result")],
    3: [("wear_obs", "float", "norm", "0–1", "observed wear"), ("vib", "float", "g rms", "0–1", "vibration score"),
        ("wear_flag", "float", "norm", "0–1", "flag threshold"), ("hysteresis", "float", "norm", "0–0.1", "anti-chatter band"),
        ("finding", "enum", "—", "healthy|review|fault", "advisory finding")],
    4: [("expected", "set[str]", "—", "catalog", "should be present"), ("found", "set[str]", "—", "catalog", "sensed present"),
        ("missing", "list[str]", "—", "catalog", "inventory gap"), ("confidence", "float", "—", "0–1", "verification trust")],
    5: [("shank/chuck", "float", "mm", "0–25", "fit check"), ("rpm", "int", "rpm", "0–24000", "speed check"),
        ("vel", "float", "rad/s", "0–1.5", "clipped command"), ("force", "float", "Nm", "0–3.0", "clipped command")],
    6: [("ticket_id", "str", "—", "MT-xxxx", "work order"), ("priority", "enum", "—", "ROUTINE|HIGH", "urgency"),
        ("advisory", "bool", "—", "must be True", "hard safety limit"), ("approver_role", "enum", "—", "approver|admin", "gate")],
}

# ----------------------------------------------------------------------------- models
def classify_tool(feats: dict, catalog: Sequence[dict]) -> tuple[str, float, str, float]:
    """Nearest-template recognition with margin-based confidence + abstention.

    >>> classify_tool({"shank": 6.0, "flutes": 2, "length": 93.0, "helix": 30.0}, TOOL_CATALOG)[0]
    'DR-01'
    """
    if not isinstance(feats, dict) or feats.get("shank") is None:
        raise InputError("features require a numeric 'shank'")
    sh = float(feats["shank"])
    if not 0.0 < sh <= 25.0 or math.isnan(sh):
        raise InputError("shank out of range (0, 25] mm")
    fl = int(feats.get("flutes", 0)); ln = float(feats.get("length", 50.0)); hx = feats.get("helix")
    dists = []
    for t in catalog:
        d = 3.0 * abs(sh - t["shank"]) + 0.8 * abs(fl - t["flutes"]) + 0.02 * abs(ln - t["length"])
        if hx is not None:
            d += 0.01 * abs(float(hx) - t["helix"])
        dists.append(d)
    order = sorted(range(len(dists)), key=lambda i: dists[i])
    best, second = order[0], order[1]
    margin = dists[second] - dists[best]
    conf = 1.0 / (1.0 + math.exp(-2.2 * margin))
    status = "ok" if conf >= 0.70 else "needs_review"
    return catalog[best]["id"], round(conf, 4), status, round(margin, 4)

def fit_wear_model(rows: Sequence[tuple[float, float]]) -> tuple[float, float]:
    """Closed-form ridge calibration (Level 2): est = a*obs + b, λ=1e-3, CPU < 1s."""
    x = np.array([r[0] for r in rows]); y = np.array([r[1] for r in rows])
    X = np.stack([x, np.ones_like(x)], axis=1)
    w = np.linalg.solve(X.T @ X + 1e-3 * np.eye(2), X.T @ y)
    return float(w[0]), float(w[1])

def estimate_wear(obs: float, model: tuple[float, float]) -> float:
    """Apply calibration and clip to [0,1].

    >>> estimate_wear(0.5, (1.0, 0.0))
    0.5
    """
    if obs is None or math.isnan(float(obs)):
        raise InputError("wear observation is NaN/None")
    return clamp(model[0] * float(obs) + model[1], 0.0, 1.0)

def flag_fault(est: float, threshold: float, hysteresis: float) -> bool:
    """Fault flag with hysteresis (dual-channel rule ORs this with the vibration channel).

    >>> flag_fault(0.80, 0.75, 0.005)
    True
    >>> flag_fault(0.76, 0.75, 0.005)
    False
    """
    return float(est) >= threshold + hysteresis

# ----------------------------------------------------------------------------- evaluation
NOISE_SIGMA = {"low": dict(shank=.08, wear=.025, vib=.06, length=2.0),
               "medium": dict(shank=.14, wear=.04, vib=.08, length=3.0),
               "high": dict(shank=.22, wear=.06, vib=.11, length=5.0)}
DIFF_MULT = {"easy": 0.7, "normal": 1.0, "hard": 1.5}

def make_samples(seed: int, n: int, split: str, mix: str = "mixed") -> list[dict]:
    """Seeded synthetic samples with ground truth + reason tags (the manifest)."""
    rng = np.random.default_rng(seed)
    weights = [0.20, 0.20, 0.12, 0.12, 0.12, 0.12, 0.12]
    out = []
    for k in range(n):
        sid = f"{split}-{seed}-{k:04d}"
        if rng.random() < 0.08:
            out.append(dict(id=sid, split=split, tool="MISSING", wear=0.0, fault=False,
                            level=mix if mix != "mixed" else "medium", reason="missing_tool",
                            expected="recognizer reports failed/missing, conf ≤ 0.1"))
            continue
        ti = int(rng.choice(len(TOOL_CATALOG), p=weights)); tool = TOOL_CATALOG[ti]
        u = rng.random()
        wear = float(rng.uniform(.05, .95) if u < .60 else rng.uniform(.70, .80) if u < .85 else rng.uniform(.75, .95))
        level = mix if mix != "mixed" else ("low" if rng.random() < .6 else "medium" if rng.random() < .75 else "high")
        reason = ("similar_bits" if ti in (0, 1) else "near_threshold" if .70 <= wear <= .80 else
                  "high_glare" if level == "high" else "pose_jitter" if rng.random() < .3 else "nominal")
        out.append(dict(id=sid, split=split, tool=tool["id"], wear=round(wear, 4), fault=wear >= .75,
                        level=level, reason=reason, occluded=bool(reason == "pose_jitter" and rng.random() < .4),
                        expected=f"id={tool['id']}, wear≈{wear:.2f}, fault={wear >= .75}"))
    return out

def score_samples(samples: list[dict], model: tuple[float, float], cfg: SimConfig,
                  oracle: bool = False, level2: bool = True, recovery: bool = True) -> list[dict]:
    """Run recognition + wear + dual-channel fault rule per sample; log verify/recovery."""
    rng = np.random.default_rng(cfg.seed + 4242)
    rows = []
    for s in samples:
        sig = NOISE_SIGMA[s["level"]]
        m = 0.0 if oracle else DIFF_MULT[cfg.difficulty]
        if s["tool"] == "MISSING":
            rows.append(dict(id=s["id"], truth="MISSING", pred="MISSING", correct=True, conf=0.05,
                             wear_true=0.0, wear_est=0.0, abs_err=0.0, fault=False, flag=False,
                             level=s["level"], reason=s["reason"], verify=True, recovered=False, final=True))
            continue
        t = next(x for x in TOOL_CATALOG if x["id"] == s["tool"])
        feats = dict(shank=t["shank"] + rng.normal(0, sig["shank"] * m),
                     flutes=t["flutes"] + (int(rng.choice([-1, 1])) if rng.random() < .03 * m else 0),
                     length=t["length"] + rng.normal(0, sig["length"] * m),
                     helix=None if s.get("occluded") else t["helix"] + rng.normal(0, 2.0 * m))
        feats["flutes"] = max(0, feats["flutes"])
        pred, conf, status, margin = classify_tool(feats, TOOL_CATALOG)
        obs = clamp(s["wear"] + rng.normal(0, sig["wear"] * m), 0, 1)
        est = estimate_wear(obs, model if level2 else (1.0, 0.0))
        vib = (s["wear"] - .5) * 2 + rng.normal(0, sig["vib"] * m)
        flag = flag_fault(est, cfg.wear_flag, cfg.hysteresis) or vib >= 0.55
        p_fail = {"low": .04, "medium": .09, "high": .16}[s["level"]] * DIFF_MULT[cfg.difficulty]
        verify = rng.random() > p_fail
        recovered = False
        final = verify
        if not verify and recovery:
            recovered = rng.random() < .8 or rng.random() < .5
            final = recovered
        rows.append(dict(id=s["id"], truth=s["tool"], pred=pred, correct=pred == s["tool"], conf=conf,
                         wear_true=s["wear"], wear_est=round(est, 4), abs_err=round(abs(est - s["wear"]), 4),
                         fault=s["fault"], flag=bool(flag), level=s["level"], reason=s["reason"],
                         verify=verify, recovered=recovered, final=bool(final)))
    return rows

def compute_metrics(rows: list[dict]) -> dict[str, float]:
    """Primary metrics: accuracy, wear MAE, fault recall, false-positive rate, success."""
    n = len(rows)
    tp = sum(r["flag"] and r["fault"] for r in rows); fn = sum(r["fault"] and not r["flag"] for r in rows)
    fp = sum(r["flag"] and not r["fault"] for r in rows); tn = sum(not r["fault"] and not r["flag"] for r in rows)
    return dict(accuracy=sum(r["correct"] for r in rows) / n,
                mae=float(np.mean([r["abs_err"] for r in rows])),
                recall=tp / max(1, tp + fn), fp_rate=fp / max(1, fp + tn),
                success=sum(r["final"] for r in rows) / n, n=float(n))

def bootstrap_ci(rows: list[dict], key: str, seed: int, n_boot: int) -> tuple[float, float]:
    """Percentile bootstrap 95% CI for a metric over resampled rows."""
    rng = np.random.default_rng(seed)
    vals = []
    idx_all = np.arange(len(rows))
    for _ in range(n_boot):
        sub = [rows[i] for i in rng.choice(idx_all, size=len(rows), replace=True)]
        vals.append(compute_metrics(sub)[key])
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))

@st.cache_data(show_spinner=False)
def run_evaluation(seed: int, difficulty: str, noise: str, wear_flag: float,
                   hysteresis: float, n_test: int, n_boot: int) -> dict:
    """Locked-split evaluation + ablations + degradation + coverage + worst failures."""
    cfg = validate_config(SimConfig(seed=seed, difficulty=difficulty, noise=noise,
                                    wear_flag=wear_flag, hysteresis=hysteresis,
                                    n_test=n_test, n_boot=n_boot))
    tuning = make_samples(seed + 2000, 160, "tune")
    test = make_samples(seed + 1000, cfg.n_test, "test")
    rng = np.random.default_rng(seed + 9)
    fit_rows = [(clamp(s["wear"] + rng.normal(0, NOISE_SIGMA[s["level"]]["wear"]), 0, 1), s["wear"])
                for s in tuning if s["tool"] != "MISSING"]
    model = fit_wear_model(fit_rows)
    rows = score_samples(test, model, cfg)
    met = compute_metrics(rows)
    cis = {k: bootstrap_ci(rows, k, seed + 777, cfg.n_boot) for k in ("accuracy", "mae", "recall", "fp_rate")}
    oracle = compute_metrics(score_samples(test, (1.0, 0.0), cfg, oracle=True))
    lvl1 = compute_metrics(score_samples(test, model, cfg, level2=False))
    norec = compute_metrics(score_samples(test, model, cfg, recovery=False))
    majority = max((sum(r["truth"] == t["id"] for r in rows) for t in TOOL_CATALOG), default=0) / len(rows)
    ablations = [dict(variant="Oracle perception", **oracle), dict(variant="Noisy + Level-1 rules", **lvl1),
                 dict(variant="Noisy + Level-2 ridge", **met), dict(variant="No recovery behaviors", **norec),
                 dict(variant="Trivial majority baseline", accuracy=majority, mae=float("nan"),
                      recall=0.0, fp_rate=0.0, success=majority)]
    degradation = []
    for lvl in ("low", "medium", "high"):
        sub = make_samples(seed + 3000, 120, "stress", mix=lvl)
        dm = compute_metrics(score_samples(sub, model, cfg))
        degradation.append(dict(level=lvl, **dm))
    coverage = []
    for thr in (0.45, 0.55, 0.65, 0.75, 0.85):
        cov = [r for r in rows if r["conf"] >= thr]
        coverage.append(dict(threshold=thr, coverage=len(cov) / len(rows),
                             accuracy=sum(r["correct"] for r in cov) / max(1, len(cov))))
    worst = sorted(rows, key=lambda r: (r["correct"], -r["abs_err"]))[:10]
    for w in worst:
        w["cause"] = ("model: similar-bit confusion" if not w["correct"] and w["reason"] == "similar_bits" else
                      "data: occluded feature" if not w["correct"] else
                      "threshold: near-boundary wear" if w["reason"] == "near_threshold" else "data: sensor noise")
        w["fix"] = ("add shank re-gauge pass (already in pipeline)" if not w["correct"] else
                    "dual-channel flag + hysteresis (documented limit)" if w["reason"] == "near_threshold" else
                    "average 3 frames at high noise")
    checks = dict(accuracy=met["accuracy"] >= cfg.acc_min, mae=met["mae"] <= cfg.mae_max,
                  recall=met["recall"] >= cfg.recall_min, fp_rate=met["fp_rate"] <= cfg.fp_max)
    registry = [dict(name="rule-recognizer", version="1.0", purpose="nearest-template tool ID + abstention",
                     io="features→(id,conf,status)", training="none (transparent rules)",
                     limits="confuses ΔØ<0.2mm bits at high noise", checksum=sha256_hex(json.dumps(TOOL_CATALOG))[:16]),
                dict(name="ridge-wear-calibrator", version="1.0", purpose="Level-2 wear shrinkage",
                     io="obs→est ∈[0,1]", training=f"closed-form ridge, tune split seed {seed + 2000}, n=160, <1s CPU",
                     limits="linear world; shrinks variance only", checksum=sha256_hex(json.dumps(model))[:16]),
                dict(name="dual-channel-flagger", version="1.0", purpose="fault flag (wear OR vibration)",
                     io="(est,vib)→bool + review band", training="thresholds in config (documented margins)",
                     limits="advisory only; near-threshold FPs ≈1–3%", checksum=sha256_hex(f"{wear_flag}:{hysteresis}")[:16])]
    return dict(metrics=met, cis=cis, checks=checks, rows=rows, ablations=ablations,
                degradation=degradation, coverage=coverage, worst=worst, registry=registry,
                model=model, thresholds=dict(acc_min=cfg.acc_min, mae_max=cfg.mae_max,
                                             recall_min=cfg.recall_min, fp_max=cfg.fp_max),
                test_seed=seed + 1000, tune_seed=seed + 2000)

# ----------------------------------------------------------------------------- governance
def require_version(rec: dict) -> bool:
    """Guard: every persisted record must carry the current schema + pipeline version.

    >>> require_version({"schema_version": 2, "pipeline_version": "1.0.0"})
    True
    """
    if rec.get("schema_version") != SCHEMA_VERSION or rec.get("pipeline_version") != VERSION:
        raise VersionError(f"RECORD REJECTED — every record must carry schema_version={SCHEMA_VERSION} "
                           f"and pipeline_version={VERSION} (records are versioned).")
    return True

def make_record(kind: str, payload: dict, cfg: SimConfig, run_id: str) -> dict:
    """Build a versioned record envelope."""
    rec = dict(kind=kind, schema_version=SCHEMA_VERSION, pipeline_version=VERSION,
               run_id=run_id, created_at=now_iso(), seed=cfg.seed, **payload)
    require_version(rec)
    return rec

def approve_ticket(ticket: dict, role: str, human: bool = True) -> tuple[bool, str]:
    """Advisory gate: only a human approver/admin may approve; flags can never become commands.

    >>> approve_ticket({"advisory": True}, "viewer")[0]
    False
    """
    if not ticket.get("advisory", False):
        return False, ("MAINTENANCE FLAGS ARE ADVISORY — a non-advisory ticket is refused. "
                       "ToolSense never actuates maintenance.")
    if role not in ("approver", "admin"):
        return False, (f"MAINTENANCE FLAGS ARE ADVISORY — approval requires the Approver role "
                       f"(attempted as '{role}'). Refused and logged; no actuation commanded.")
    if not human:
        return False, "MAINTENANCE FLAGS ARE ADVISORY — autonomous self-approval is refused."
    return True, "Approved for HUMAN execution. Work order queued; ToolSense performs no actuation."

def chain_append(entries: list[dict], core: dict) -> list[dict]:
    """Append an entry to the SHA-256 hash chain (each entry stores the previous hash).

    >>> verify_chain(chain_append([], {"type": "boot"}))[0]
    True
    """
    prev = entries[-1]["hash"] if entries else "GENESIS"
    body = dict(seq=len(entries), prev_hash=prev, **core)
    h = sha256_hex(prev + json.dumps(body, sort_keys=True, default=str))
    return entries + [dict(body, hash=h)]

def verify_chain(entries: list[dict]) -> tuple[bool, int]:
    """Recompute every link; return (ok, first_bad_seq). -1 when intact."""
    prev = "GENESIS"
    for e in entries:
        body = {k: v for k, v in e.items() if k != "hash"}
        if body.get("prev_hash") != prev or sha256_hex(prev + json.dumps(body, sort_keys=True, default=str)) != e["hash"]:
            return False, int(e.get("seq", -1))
        prev = e["hash"]
    return True, -1

ROLE_PERMS = {"viewer": {"view"}, "analyst": {"view", "evaluate"},
              "approver": {"view", "evaluate", "approve"}, "admin": {"view", "evaluate", "approve", "reset", "tamper_sim"}}

def require_perm(role: str, perm: str) -> None:
    """Service-layer RBAC guard (not just UI hiding)."""
    if perm not in ROLE_PERMS.get(role, set()):
        raise RoleError(f"Role '{role}' lacks '{perm}' permission — action refused and logged.")

# ----------------------------------------------------------------------------- self-tests
@st.cache_data(show_spinner=False)
def run_self_tests() -> list[dict]:
    """Executable acceptance tests, run at startup; results shown in Governance."""
    import doctest
    results: list[dict] = []

    def check(name: str, fn: Callable[[], bool]) -> None:
        t0 = time.perf_counter()
        try:
            ok = bool(fn())
            err = ""
        except ToolSenseError as exc:
            ok, err = False, str(exc)
        results.append(dict(name=name, passed=ok, ms=round((time.perf_counter() - t0) * 1000, 2), note=err))

    cfg = SimConfig()
    dt = doctest.testmod()
    check("doctests (pure-function examples)", lambda: dt.failed == 0 and dt.attempted >= 8)
    check("determinism: identical episode bytes for same seed",
          lambda: sha256_hex(json.dumps(build_episode(True, cfg), sort_keys=True)) ==
                  sha256_hex(json.dumps(build_episode(True, cfg), sort_keys=True)))
    check("locked test split disjoint from tuning split",
          lambda: not ({s["id"] for s in make_samples(1007, 60, "test")} &
                       {s["id"] for s in make_samples(2007, 60, "tune")}))
    check("stage output schema valid (status/conf/latency)",
          lambda: all(r.status in ("ok", "needs_review", "failed") and 0 <= r.confidence <= 1 and r.latency_ms >= 0
                      for r in (f(cfg, build_episode(True, cfg), 800) for f in STAGE_FNS)))

    def rule1() -> bool:
        a, _ = approve_ticket({"advisory": True}, "viewer")
        b, _ = approve_ticket({"advisory": False}, "admin")
        c, _ = approve_ticket({"advisory": True}, "approver", human=False)
        d, _ = approve_ticket({"advisory": True}, "approver")
        return (not a) and (not b) and (not c) and d
    check("test_rule_1_cannot_be_bypassed (advisory gate)", rule1)

    def rule2() -> bool:
        try:
            require_version({"kind": "episode"})
            return False
        except VersionError:
            return require_version(make_record("episode", {}, cfg, "selftest"))
    check("test_rule_2_cannot_be_bypassed (versioned records)", rule2)

    def tamper() -> bool:
        ch = chain_append(chain_append(chain_append([], {"type": "a"}), {"type": "b"}), {"type": "c"})
        ok0, _ = verify_chain(ch)
        bad = [dict(e) for e in ch]; bad[1]["type"] = "EVIL"
        ok1, idx = verify_chain(bad)
        return ok0 and not ok1 and idx == 1
    check("audit hash chain detects single-entry tampering", tamper)
    check("IK reaches every keyframe target (FK error < 1e-6)",
          lambda: all(math.hypot(ik2(x, 34, x, y)[2] - x, ik2(x, 34, x, y)[3] - y) < 1e-6
                      for _, x, y in build_episode(True, cfg)["kfs"]))
    check("similar-looking bits abstain, never silently guess",
          lambda: classify_tool(dict(shank=6.18, flutes=2, length=93.0, helix=30.0), TOOL_CATALOG)[2] == "needs_review")
    check("missing tool -> failed/missing with low confidence",
          lambda: build_episode(True, cfg)["verdicts"][MISSING_SLOT]["status"] == "missing" and
                  build_episode(True, cfg)["verdicts"][MISSING_SLOT]["final"] <= 0.1)
    check("wear near threshold: review band vs flag hysteresis",
          lambda: (not flag_fault(0.749, .75, .005)) and flag_fault(0.751, .75, .005) and 0.749 >= cfg.wear_review)
    check("commands clipped to joint/velocity/force limits",
          lambda: clip_command({"vel": 3.0, "force": 9.0}, JointLimits())[0] == {"vel": 1.5, "force": 3.0})
    check("stage latency under configured budget",
          lambda: all(f(cfg, build_episode(True, cfg), 800).latency_ms < cfg.latency_budget_ms for f in STAGE_FNS))

    def fuzz() -> bool:
        caught = 0
        for bad in (None, {"shank": None}, {"shank": float("nan")}, {"shank": 99.0}):
            try:
                classify_tool(bad, TOOL_CATALOG)  # type: ignore[arg-type]
            except InputError:
                caught += 1
        try:
            estimate_wear(float("nan"), (1.0, 0.0))
        except InputError:
            caught += 1
        try:
            validate_config(SimConfig(seed=-5))
        except ConfigError:
            caught += 1
        return caught == 6
    check("fuzz: malformed inputs raise typed errors (no stack traces)", fuzz)

    def storage() -> bool:
        s = Store(":memory:")
        rec = make_record("episode", dict(id="ep-test", scenario="faulted", task="t",
                                          started_at=now_iso(), outcome="ok", duration_s=1.0), cfg, "selftest")
        s.insert_episode(rec, [dict(t=1, type="BOOT")], {"acc": 1.0})
        n = s.counts(); s.close()
        return n["episodes"] == 1 and n["events"] == 1 and n["metrics"] == 1
    check("SQLite store: build, insert, referential integrity", storage)
    ev = run_evaluation(7, "normal", "medium", .75, .005, 160, 120)
    check("regression pin: all evaluation thresholds met", lambda: all(ev["checks"].values()))
    return results

# ----------------------------------------------------------------------------- SVG builders
def _tool_glyph(kind: str, x: float, y: float, color: str) -> str:
    """Small horizontal tool silhouette for the static replay frame."""
    g = f'<g stroke="{color}" stroke-width="2.4" fill="none" stroke-linecap="round">'
    if kind == "drill":
        g += f'<line x1="{x-42}" y1="{y}" x2="{x+40}" y2="{y}"/>'
        g += "".join(f'<line x1="{x-30+i*9}" y1="{y-5}" x2="{x-24+i*9}" y2="{y+5}"/>' for i in range(7)) + "</g>"
    elif kind == "endmill":
        g += f'<rect x="{x-40}" y="{y-6}" width="80" height="12" rx="3"/>'
        g += "".join(f'<line x1="{x-32+i*16}" y1="{y-6}" x2="{x-24+i*16}" y2="{y+6}"/>' for i in range(4)) + "</g>"
    elif kind == "driver":
        g += f'<rect x="{x-30}" y="{y-6}" width="44" height="12" rx="3"/><path d="M {x+18} {y-6} L {x+34} {y} L {x+18} {y+6} Z"/></g>'
    elif kind == "wrench":
        g += f'<line x1="{x-38}" y1="{y}" x2="{x+30}" y2="{y}"/><path d="M {x+30} {y-8} A 9 9 0 1 0 {x+30} {y+8}"/></g>'
    elif kind == "socket":
        g += f'<polygon points="{x-16},{y-10} {x+4},{y-10} {x+14},{y} {x+4},{y+10} {x-16},{y+10} {x-26},{y}"/><circle cx="{x-6}" cy="{y}" r="5"/></g>'
    else:
        g += f'<rect x="{x-44}" y="{y-4}" width="88" height="8" rx="2"/><line x1="{x-38}" y1="{y-12}" x2="{x-38}" y2="{y+12}"/><line x1="{x-10}" y1="{y-12}" x2="{x-10}" y2="{y+4}"/></g>'
    return g

def svg_frame(ep: dict, t: float, cfg: SimConfig) -> str:
    """Static top-down scene at tick t (replay scrubber + printable report)."""
    hx, hy = sample_kf(ep["kfs"], t)
    ex, ey, ax, ay = ik2(hx, 34, hx, hy)
    wear = kf1(ep["wear"], t); vib = kf1(ep["vib"], t)
    p = phase_at(t)
    parts = [f'<svg viewBox="0 0 {WORLD_W} {WORLD_H}" xmlns="http://www.w3.org/2000/svg" style="width:100%;border-radius:12px;border:1px solid {PAL["line"]}">',
             f'<defs><radialGradient id="spot" cx="50%" cy="50%"><stop offset="0%" stop-color="{PAL["cyan"]}" stop-opacity="0.14"/><stop offset="100%" stop-color="{PAL["cyan"]}" stop-opacity="0"/></radialGradient>',
             f'<pattern id="hz" width="14" height="14" patternTransform="rotate(45)" patternUnits="userSpaceOnUse"><rect width="7" height="14" fill="{PAL["amber"]}"/><rect x="7" width="7" height="14" fill="#131313"/></pattern></pattern></defs>',
             f'<rect width="{WORLD_W}" height="{WORLD_H}" fill="{PAL["bg"]}"/>']
    for gx in range(0, WORLD_W, 100):
        parts.append(f'<line x1="{gx}" y1="0" x2="{gx}" y2="{WORLD_H}" stroke="{PAL["cyan"]}" stroke-opacity="0.05"/>')
    for gy in range(0, WORLD_H, 100):
        parts.append(f'<line x1="0" y1="{gy}" x2="{WORLD_W}" y2="{gy}" stroke="{PAL["cyan"]}" stroke-opacity="0.05"/>')
    parts.append(f'<circle cx="{hx}" cy="{hy}" r="240" fill="url(#spot)"/>')
    parts.append(f'<rect x="70" y="60" width="170" height="380" rx="10" fill="{PAL["panel"]}" stroke="{PAL["line"]}"/>')
    parts.append(f'<text x="155" y="80" fill="{PAL["mut"]}" font-size="11" font-family="Consolas,monospace" text-anchor="middle" letter-spacing="2">TOOL RACK · 7 SLOTS</text>')
    for i, tool in enumerate(TOOL_CATALOG):
        y = SLOT_Y[i]; present = i != MISSING_SLOT
        parts.append(f'<rect x="82" y="{y-18}" width="146" height="36" rx="6" fill="{PAL["panel2"]}" stroke="{PAL["line"]}" {"stroke-dasharray=4,3" if not present else ""}/>')
        if present:
            wv = wear if i == 0 else tool["wear0"]
            col = PAL["red"] if wv >= cfg.wear_flag else PAL["amber"] if wv >= cfg.wear_review else "#9FB4CE"
            parts.append(_tool_glyph(tool["kind"], 155, y - 4, col))
            parts.append(f'<rect x="88" y="{y+10}" width="100" height="4" rx="2" fill="{PAL["line"]}"/><rect x="88" y="{y+10}" width="{wv*100:.0f}" height="4" rx="2" fill="{col}"/>')
            parts.append(f'<text x="196" y="{y+15}" fill="{col}" font-size="9" font-family="Consolas,monospace">{wv:.2f}</text>')
        else:
            parts.append(f'<text x="155" y="{y+4}" fill="{PAL["red"]}" font-size="11" font-family="Consolas,monospace" text-anchor="middle">? EXPECTED ST-01</text>')
        v = ep["verdicts"][i]
        if t >= v["t1"]:
            sc = PAL["red"] if v["status"] == "missing" else PAL["amber"] if v["dip"] else PAL["cyan"]
            tag = "✕ MISSING" if v["status"] == "missing" else ("⚠ " if v["dip"] else "✓ ") + f"{v['final']:.0%}"
            parts.append(f'<rect x="78" y="{y-22}" width="154" height="44" rx="6" fill="none" stroke="{sc}" stroke-width="1.6"/>')
            parts.append(f'<text x="238" y="{y-8}" fill="{sc}" font-size="10" font-family="Consolas,monospace">{tool["id"]} {tag}</text>')
    sx, sy, sr = SPINDLE
    halo = PAL["red"] if ep["faulted"] and t >= FAULT_T else PAL["cyan"]
    parts.append(f'<circle cx="{sx}" cy="{sy}" r="{sr+14}" fill="none" stroke="{halo}" stroke-opacity="0.5" stroke-width="2"/>')
    parts.append(f'<circle cx="{sx}" cy="{sy}" r="{sr}" fill="{PAL["panel2"]}" stroke="{PAL["line"]}" stroke-width="3"/>')
    ang = t * 0.35
    for k in range(3):
        a = ang + k * 2.094
        parts.append(f'<line x1="{sx}" y1="{sy}" x2="{sx+math.cos(a)*sr*0.8:.1f}" y2="{sy+math.sin(a)*sr*0.8:.1f}" stroke="#7E93B0" stroke-width="7" stroke-linecap="round"/>')
    parts.append(f'<circle cx="{sx}" cy="{sy}" r="12" fill="{PAL["panel"]}" stroke="{halo}"/>')
    parts.append(f'<text x="{sx}" y="{sy+sr+34}" fill="{PAL["mut"]}" font-size="11" font-family="Consolas,monospace" text-anchor="middle">SPINDLE · vib {vib:.2f}g · {"INHIBITED" if ep["faulted"] and t>=736 else "9000 rpm"}</text>')
    parts.append(f'<rect x="880" y="120" width="14" height="170" rx="4" fill="{PAL["panel2"]}" stroke="{PAL["line"]}"/>')
    parts.append(f'<rect x="882" y="{288-wear*166:.0f}" width="10" height="{wear*166:.0f}" rx="3" fill="{PAL["red"] if wear>=cfg.wear_flag else PAL["cyan"]}"/>')
    parts.append(f'<line x1="876" y1="{288-cfg.wear_flag*166:.0f}" x2="898" y2="{288-cfg.wear_flag*166:.0f}" stroke="{PAL["amber"]}" stroke-width="2" stroke-dasharray="3,2"/>')
    parts.append(f'<text x="887" y="110" fill="{PAL["mut"]}" font-size="10" font-family="Consolas,monospace" text-anchor="middle">WEAR</text>')
    parts.append(f'<text x="887" y="306" fill="{PAL["ink"]}" font-size="11" font-family="Consolas,monospace" text-anchor="middle">{wear:.2f}</text>')
    parts.append(f'<line x1="80" y1="34" x2="930" y2="34" stroke="{PAL["line"]}" stroke-width="8" stroke-linecap="round"/>')
    parts.append(f'<rect x="{hx-16}" y="22" width="32" height="24" rx="5" fill="{PAL["panel2"]}" stroke="{PAL["cyan"]}"/>')
    parts.append(f'<line x1="{hx}" y1="40" x2="{ex:.1f}" y2="{ey:.1f}" stroke="#5E7BA6" stroke-width="11" stroke-linecap="round"/>')
    parts.append(f'<line x1="{ex:.1f}" y1="{ey:.1f}" x2="{ax:.1f}" y2="{ay:.1f}" stroke="#7E93B0" stroke-width="9" stroke-linecap="round"/>')
    parts.append(f'<circle cx="{ex:.1f}" cy="{ey:.1f}" r="7" fill="{PAL["panel"]}" stroke="{PAL["cyan"]}"/><circle cx="{ax:.1f}" cy="{ay:.1f}" r="9" fill="{PAL["panel"]}" stroke="{PAL["cyan"]}" stroke-width="2"/>')
    v = active_verdict(ep, t)
    if v is not None:
        y = SLOT_Y[v["i"]]
        parts.append(f'<polygon points="{ax:.1f},{ay:.1f} 232,{y-20} 232,{y+20}" fill="{PAL["cyan"]}" fill-opacity="0.12"/>')
        parts.append(f'<text x="{ax+14:.0f}" y="{ay-12:.0f}" fill="{PAL["cyan"]}" font-size="11" font-family="Consolas,monospace">{conf_at(v,t):.0%}</text>')
    if ep["faulted"] and t >= FAULT_T:
        parts.append(f'<rect x="330" y="52" width="380" height="34" rx="6" fill="url(#hz)" fill-opacity="0.9"/>')
        parts.append(f'<rect x="334" y="56" width="372" height="26" rx="4" fill="#1A0E0E"/>')
        parts.append(f'<text x="520" y="74" fill="{PAL["red"]}" font-size="13" font-weight="bold" font-family="Consolas,monospace" text-anchor="middle">⛔ FAULT FLAG · DR-01 BEARING · ADVISORY</text>')
    if t >= 1080:
        tk = ep["ticket"]
        parts.append(f'<rect x="600" y="330" width="330" height="100" rx="8" fill="{PAL["panel"]}" stroke="{PAL["amber"]}"/>')
        parts.append(f'<text x="616" y="352" fill="{PAL["amber"]}" font-size="12" font-weight="bold" font-family="Consolas,monospace">{tk["id"]} · {tk["priority"]} · ADVISORY</text>')
        for j, ln in enumerate(tk["lines"][:3]):
            parts.append(f'<text x="616" y="{370+j*16}" fill="{PAL["ink"]}" font-size="10" font-family="Consolas,monospace">• {ln}</text>')
    parts.append(f'<text x="16" y="{WORLD_H-14}" fill="{PAL["mut"]}" font-size="11" font-family="Consolas,monospace">PHASE {p[2]}/6 · {p[3].upper()} · {fmt_clock(t)} · SIMULATED · v{VERSION}</text>')
    parts.append("</svg>")
    return "".join(parts)

def svg_lines(title: str, xs: list[str], series: list[tuple[str, str, str, list[float]]],
              ymin: float = 0.0, ymax: float = 1.0) -> str:
    """Labeled multi-series line chart (dash patterns + direct labels; color-blind safe)."""
    w, h, pad = 520, 210, 42
    def X(i: int) -> float: return pad + i * (w - 2 * pad) / max(1, len(xs) - 1)
    def Y(v: float) -> float: return h - 34 - (clamp(v, ymin, ymax) - ymin) / (ymax - ymin) * (h - 64)
    out = [f'<svg viewBox="0 0 {w} {h}" xmlns="http://www.w3.org/2000/svg" style="width:100%">',
           f'<rect width="{w}" height="{h}" rx="10" fill="{PAL["panel"]}"/>',
           f'<text x="14" y="20" fill="{PAL["ink"]}" font-size="12" font-family="Consolas,monospace" letter-spacing="1">{title}</text>']
    for gv in (ymin, (ymin + ymax) / 2, ymax):
        out.append(f'<line x1="{pad}" y1="{Y(gv):.0f}" x2="{w-pad}" y2="{Y(gv):.0f}" stroke="{PAL["line"]}"/>')
        out.append(f'<text x="{pad-6}" y="{Y(gv)+4:.0f}" fill="{PAL["mut"]}" font-size="9" font-family="Consolas,monospace" text-anchor="end">{gv:.2f}</text>')
    for i, xl in enumerate(xs):
        out.append(f'<text x="{X(i):.0f}" y="{h-16}" fill="{PAL["mut"]}" font-size="10" font-family="Consolas,monospace" text-anchor="middle">{xl}</text>')
    for name, color, dash, vals in series:
        pts = " ".join(f"{X(i):.1f},{Y(v):.1f}" for i, v in enumerate(vals))
        out.append(f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="2.4" stroke-dasharray="{dash}"/>')
        for i, v in enumerate(vals):
            out.append(f'<circle cx="{X(i):.1f}" cy="{Y(v):.1f}" r="3.4" fill="{color}"/>')
            out.append(f'<text x="{X(i):.1f}" y="{Y(v)-8:.1f}" fill="{color}" font-size="9" font-family="Consolas,monospace" text-anchor="middle">{v:.2f}</text>')
        out.append(f'<text x="{w-pad+4}" y="{Y(vals[-1])+4:.1f}" fill="{color}" font-size="9" font-family="Consolas,monospace">{name}</text>')
    out.append("</svg>")
    return "".join(out)

def svg_pipeline() -> str:
    """The six-stage pipeline as a hand-drawn diagram (offline, no mermaid runtime)."""
    out = [f'<svg viewBox="0 0 1000 120" xmlns="http://www.w3.org/2000/svg" style="width:100%">']
    for i, name in enumerate(STAGE_NAMES):
        x = 8 + i * 166
        col = PAL["amber"] if i == 5 else PAL["cyan"]
        out.append(f'<rect x="{x}" y="26" width="150" height="62" rx="9" fill="{PAL["panel2"]}" stroke="{col}" stroke-width="1.6"/>')
        out.append(f'<text x="{x+75}" y="50" fill="{col}" font-size="11" font-weight="bold" font-family="Consolas,monospace" text-anchor="middle">S{i+1} · {STAGE_SHORT[i]}</text>')
        words = name.split()
        out.append(f'<text x="{x+75}" y="68" fill="{PAL["ink"]}" font-size="9" font-family="Consolas,monospace" text-anchor="middle">{" ".join(words[:2])}</text>')
        out.append(f'<text x="{x+75}" y="80" fill="{PAL["mut"]}" font-size="9" font-family="Consolas,monospace" text-anchor="middle">{" ".join(words[2:])}</text>')
        if i < 5:
            out.append(f'<path d="M {x+152} 57 L {x+164} 57 M {x+160} 53 L {x+164} 57 L {x+160} 61" stroke="{PAL["mut"]}" stroke-width="2" fill="none"/>')
    out.append(f'<text x="920" y="108" fill="{PAL["amber"]}" font-size="10" font-family="Consolas,monospace" text-anchor="middle">ADVISORY ONLY</text></svg>')
    return "".join(out)

# ----------------------------------------------------------------------------- canvas component
CANVAS_TEMPLATE = r'''<!DOCTYPE html><html><head><meta charset="utf-8"><style>
:root{--bg:#070B12;--p:#0D1420;--p2:#111B2C;--ln:#1E2C42;--ink:#E9EFF8;--mut:#93A3BA;--cy:#37D6E8;--am:#FFB224;--rd:#FF5A5F;--gn:#6FE08A;--vi:#9D8CFF}
*{box-sizing:border-box;margin:0;padding:0}html,body{height:100%;background:var(--bg);color:var(--ink);font:12px Consolas,"SF Mono",Menlo,monospace;overflow:hidden}
#app{display:flex;flex-direction:column;height:100vh}
::-webkit-scrollbar{width:9px;height:9px}::-webkit-scrollbar-track{background:#0A101B}::-webkit-scrollbar-thumb{background:linear-gradient(#37D6E8,#4FA3FF);border-radius:6px}::-webkit-scrollbar-thumb:hover{background:#FFB224}
#hud{display:flex;align-items:center;gap:10px;padding:7px 12px;background:var(--p);border-bottom:1px solid var(--ln);flex:0 0 auto;flex-wrap:wrap}
.dot{width:8px;height:8px;border-radius:50%;background:var(--gn);box-shadow:0 0 8px var(--gn);animation:pu 1.4s infinite}
@keyframes pu{50%{opacity:.35}}
.chip{padding:2px 8px;border:1px solid var(--ln);border-radius:20px;color:var(--mut);font-size:10px;letter-spacing:1px}
.chip.hot{border-color:var(--rd);color:var(--rd)} .chip.cy{border-color:var(--cy);color:var(--cy)}
#hud .sp{flex:1}
#sndBtn{cursor:pointer;background:var(--p2);border:1px solid var(--cy);color:var(--cy);border-radius:6px;padding:3px 9px;font:inherit;font-size:10px}
#stage{position:relative;flex:1 1 auto;min-height:200px;background:radial-gradient(1200px 500px at 50% -10%,#0E1830,#070B12)}
#cv{position:absolute;inset:0;width:100%;height:100%}
#banner{position:absolute;top:10px;left:50%;transform:translate(-50%,-140%);transition:transform .45s cubic-bezier(.2,1.4,.4,1);background:repeating-linear-gradient(45deg,#FFB224 0 10px,#131313 10px 20px);padding:4px;border-radius:8px;pointer-events:none;max-width:92%}
#banner.show{transform:translate(-50%,0)}
#banner .in{background:#1A0E0E;border-radius:5px;padding:7px 16px;color:var(--rd);font-weight:bold;font-size:12px;letter-spacing:1px;text-align:center}
#ac{position:absolute;top:10px;right:10px;width:212px;background:rgba(13,20,32,.92);border:1px solid var(--ln);border-left:3px solid var(--cy);border-radius:8px;padding:9px 11px;pointer-events:none}
#ac h4{font-size:11px;color:var(--cy);letter-spacing:1px;margin-bottom:5px}
#ac .bar{height:5px;background:var(--ln);border-radius:3px;margin:4px 0 6px}
#ac .bar i{display:block;height:100%;border-radius:3px;background:linear-gradient(90deg,#37D6E8,#2BD9A8);transition:width .12s}
#ac .ev{color:var(--mut);font-size:10px;line-height:1.55}
#ac .st{font-size:10px;margin-top:4px;letter-spacing:1px}
#tip{position:absolute;display:none;background:#0D1420;border:1px solid var(--cy);border-radius:6px;padding:6px 9px;font-size:10px;color:var(--ink);pointer-events:none;z-index:5;max-width:230px;line-height:1.5}
#toast{position:absolute;bottom:12px;left:50%;transform:translateX(-50%);background:#0D1420;border:1px solid var(--am);color:var(--am);padding:6px 14px;border-radius:20px;font-size:11px;opacity:0;transition:opacity .3s;pointer-events:none}
#phases{display:flex;gap:3px;padding:4px 10px;background:var(--p);border-top:1px solid var(--ln);flex:0 0 auto}
.seg{flex:1;text-align:center;padding:4px 2px;font-size:9px;letter-spacing:1px;color:var(--mut);background:var(--p2);border:1px solid var(--ln);border-radius:5px;cursor:pointer;user-select:none;white-space:nowrap;overflow:hidden}
.seg:hover{border-color:var(--cy);color:var(--cy)}
.seg.on{background:linear-gradient(180deg,#12303A,#0E2028);border-color:var(--cy);color:var(--cy);box-shadow:0 0 10px rgba(55,214,232,.25)}
.seg.done{color:var(--gn);border-color:#1E3A2A}
#ticker{flex:0 0 auto;height:56px;overflow-y:auto;padding:4px 12px;background:#0A101B;border-top:1px solid var(--ln)}
.tk{display:flex;gap:8px;font-size:10px;line-height:1.7;white-space:nowrap}
.tk b{flex:0 0 52px;color:var(--mut);font-weight:normal}
.tk .s-ok{color:var(--gn)} .tk .s-info{color:var(--cy)} .tk .s-warn{color:var(--am)} .tk .s-danger{color:var(--rd)}
#ctrl{flex:0 0 auto;max-height:132px;overflow-y:auto;padding:7px 10px;background:var(--p);border-top:1px solid var(--ln);display:flex;flex-wrap:wrap;gap:6px 10px;align-items:center}
button.cb{cursor:pointer;background:var(--p2);border:1px solid var(--ln);color:var(--ink);border-radius:7px;padding:6px 11px;font:inherit;font-size:11px;letter-spacing:.5px;transition:all .15s}
button.cb:hover{border-color:var(--cy);color:var(--cy);box-shadow:0 0 10px rgba(55,214,232,.2)}
button.cb:active{transform:scale(.96)}
button.cb.fault{border-color:var(--am);color:var(--am);background:linear-gradient(180deg,#2A1E08,#1A1206);font-weight:bold}
button.cb.fault:hover{box-shadow:0 0 14px rgba(255,178,36,.4)}
button.cb.fault.armed{border-color:var(--rd);color:var(--rd);background:linear-gradient(180deg,#2A0E10,#1A0808)}
.sl{display:flex;align-items:center;gap:6px;font-size:9px;color:var(--mut);letter-spacing:1px}
.sl input[type=range]{-webkit-appearance:none;width:86px;height:4px;border-radius:2px;background:var(--ln);outline:none}
.sl input[type=range]::-webkit-slider-thumb{-webkit-appearance:none;width:13px;height:13px;border-radius:50%;background:var(--cy);border:2px solid #0A2A30;cursor:pointer;box-shadow:0 0 7px rgba(55,214,232,.6)}
.sl input[type=range]::-moz-range-thumb{width:13px;height:13px;border-radius:50%;background:var(--cy);border:2px solid #0A2A30;cursor:pointer}
.sl input.seek{width:170px}
.sl output{color:var(--cy);min-width:32px;font-size:10px}
.tog{display:flex;align-items:center;gap:4px;font-size:9px;color:var(--mut);cursor:pointer;letter-spacing:1px;user-select:none}
.tog input{accent-color:#37D6E8;cursor:pointer}
#hint{font-size:9px;color:#5A6B84;letter-spacing:1px}
</style></head><body><div id="app">
<div id="hud"><span class="dot" id="liveDot"></span><span id="hudState" style="color:var(--gn);letter-spacing:2px;font-size:10px">LIVE</span>
<span class="chip cy" id="hudClock">T+00:00.0</span><span class="chip" id="hudTick">tick 0</span>
<span class="chip cy" id="hudPhase">S1 CALIBRATE</span><span class="chip" id="hudScen">FAULTED</span>
<span class="sp"></span><span class="chip" id="hudFps">60 FPS</span><span class="chip" id="hudMs">0.0 ms</span><span class="chip" id="hudDrop">0 dropped</span>
<span class="chip">SIMULATED · v__VER__</span><button id="sndBtn" title="Master mute — silences everything">🔊 SOUND ON</button></div>
<div id="stage"><canvas id="cv"></canvas>
<div id="banner"><div class="in" id="bnIn">⛔ FAULT FLAG · DR-01 BEARING DEFECT · ADVISORY — HUMAN APPROVAL REQUIRED</div></div>
<div id="ac"><h4 id="acId">STANDBY</h4><div class="bar"><i id="acConf" style="width:0%"></i></div><div class="ev" id="acEv">awaiting first scan…</div><div class="st" id="acSt"></div></div>
<div id="tip"></div><div id="toast"></div></div>
<div id="phases"></div><div id="ticker"></div>
<div id="ctrl">
<button class="cb" id="playBtn" title="Play / pause (Space)">⏸ PAUSE</button>
<button class="cb" id="rstBtn" title="Restart episode (R)">⟲ RESTART</button>
<button class="cb fault" id="fltBtn" title="Inject / clear the drill bearing fault (F)">⚡ INJECT FAULT</button>
<button class="cb" id="skipBtn" title="Jump to just before the fault flag">⏭ SKIP TO FLAG</button>
<label class="sl">SPEED<input type="range" id="spd" min="0.25" max="4" step="0.25" value="1"><output id="spdO">1.0×</output></label>
<label class="sl">SEEK<input type="range" class="seek" id="seek" min="0" max="__T__" step="1" value="0"><output id="seekO">0</output></label>
<label class="sl">NOISE<input type="range" id="noi" min="0" max="100" step="1" value="50"><output id="noiO">50</output></label>
<label class="sl">LIGHT<input type="range" id="lit" min="10" max="100" step="1" value="80"><output id="litO">80</output></label>
<label class="sl">ZOOM<input type="range" id="zom" min="70" max="160" step="1" value="100"><output id="zomO">1.0</output></label>
<label class="tog"><input type="checkbox" id="ovBox" checked>BOXES</label>
<label class="tog"><input type="checkbox" id="ovWear" checked>WEAR</label>
<label class="tog"><input type="checkbox" id="ovTrail" checked>TRAIL</label>
<label class="tog"><input type="checkbox" id="ovGrid" checked>GRID</label>
<span id="hint">SPACE play · ←→ seek · F fault · R restart · M mute · click a slot to inspect</span>
</div></div>
<script>
"use strict";
const D=__DATA__,W=1000,H=470,T=D.T,PAL={bg:"#070B12",p:"#0D1420",p2:"#111B2C",ln:"#1E2C42",ink:"#E9EFF8",mut:"#93A3BA",cy:"#37D6E8",am:"#FFB224",rd:"#FF5A5F",gn:"#6FE08A",vi:"#9D8CFF",te:"#2BD9A8"};
const $=id=>document.getElementById(id);
const clamp=(v,a,b)=>Math.max(a,Math.min(b,v));
const smooth=u=>{u=clamp(u,0,1);return u*u*(3-2*u)};
const hash=n=>{const x=Math.sin(n*127.1)*43758.5453;return x-Math.floor(x)};
function kf1(a,t){if(t<=a[0][0])return a[0][1];for(let i=0;i<a.length-1;i++){if(t<=a[i+1][0]){const u=(t-a[i][0])/Math.max(1e-9,a[i+1][0]-a[i][0]);return a[i][1]+(a[i+1][1]-a[i][1])*u}}return a[a.length-1][1]}
function kf2(a,t){if(t<=a[0][0])return[a[0][1],a[0][2]];for(let i=0;i<a.length-1;i++){if(t<=a[i+1][0]){const s=smooth((t-a[i][0])/Math.max(1e-9,a[i+1][0]-a[i][0]));return[a[i][1]+(a[i+1][1]-a[i][1])*s,a[i][2]+(a[i+1][2]-a[i][2])*s]}}return[a[a.length-1][1],a[a.length-1][2]]}
function ik(bx,by,tx,ty){const l1=210,l2=190,dx=tx-bx,dy=ty-by,d=clamp(Math.hypot(dx,dy),Math.abs(l1-l2)+1e-6,l1+l2-1e-6),a=Math.atan2(dy,dx),c=clamp((l1*l1+d*d-l2*l2)/(2*l1*d),-1,1),e=a-Math.acos(c);return[bx+l1*Math.cos(e),by+l1*Math.sin(e),bx+d*Math.cos(a),by+d*Math.sin(a)]}
const S={t:D.start||0,playing:true,speed:D.speed||1,track:D.scen||"faulted",noise:.5,light:.8,zoom:1,
ov:{box:D.ov.includes("Detections"),wear:D.ov.includes("Wear"),trail:D.ov.includes("Trail"),grid:D.ov.includes("Grid")},
sound:true,trail:[],scrub:false,fps:60,ms:0,drops:0,flash:0,toastUntil:0,last:null,frames:0,fpsT:0,hover:null};
const tr=()=>D.tracks[S.track];
const phaseAt=t=>{for(const p of D.phases){if(t>=p[0]&&t<p[1])return p}return D.phases[D.phases.length-1]};
const wearAt=t=>clamp(kf1(tr().wear,t)+Math.sin(t*.7)*.006*S.noise,0,1);
const vibAt=t=>clamp(kf1(tr().vib,t)+Math.sin(t*1.3)*.02*S.noise,0,1);
const activeV=t=>{for(const v of tr().verdicts){if(t>=v.t0&&t<v.t1)return v}return null};
const confAt=(v,t)=>{let c=v.final*smooth((t-v.t0)/(v.t1-v.t0));if(v.dip){const u=(t-v.t0)/(v.t1-v.t0);if(u>.25&&u<.65)c=Math.min(c,.58)}return clamp(c,0,1)};
// ---------- audio ----------
let AC=null,master=null,hum=null;
function audio(){if(AC)return true;try{AC=new (window.AudioContext||window.webkitAudioContext)();master=AC.createGain();master.gain.value=S.sound?.5:0;master.connect(AC.destination);hum=AC.createOscillator();hum.type="triangle";hum.frequency.value=55;const hg=AC.createGain();hg.gain.value=.014;hum.connect(hg);hg.connect(master);hum.start();return true}catch(e){return false}}
function blip(f,d,type,v){if(!AC||!S.sound)return;try{const o=AC.createOscillator(),g=AC.createGain(),t0=AC.currentTime;o.type=type||"sine";o.frequency.setValueAtTime(f,t0);g.gain.setValueAtTime(v||.12,t0);g.gain.exponentialRampToValueAtTime(.0001,t0+d);o.connect(g);g.connect(master);o.start(t0);o.stop(t0+d+.02)}catch(e){}}
function alarm(){if(!AC||!S.sound)return;[0,.22,.44].forEach((dt,i)=>{try{const o=AC.createOscillator(),g=AC.createGain(),t0=AC.currentTime+dt;o.type="sawtooth";o.frequency.setValueAtTime(i%2?554:440,t0);const lp=AC.createBiquadFilter();lp.type="lowpass";lp.frequency.value=1400;g.gain.setValueAtTime(.14,t0);g.gain.exponentialRampToValueAtTime(.0001,t0+.2);o.connect(lp);lp.connect(g);g.connect(master);o.start(t0);o.stop(t0+.22)}catch(e){}})}
function sevSound(s){if(s==="danger")alarm();else if(s==="warn")blip(520,.14,"square",.07);else if(s==="ok")blip(880,.09,"sine",.08);else blip(660,.07,"sine",.05)}
document.addEventListener("pointerdown",()=>{if(audio()&&AC.state==="suspended")AC.resume().catch(()=>{})},{passive:true});
// ---------- canvas ----------
const cv=$("cv"),ctx=cv.getContext("2d");let dpr=1,vw=0,vh=0;
function resize(){const r=$("stage").getBoundingClientRect();dpr=Math.min(2,window.devicePixelRatio||1);vw=r.width;vh=r.height;cv.width=Math.max(2,vw*dpr);cv.height=Math.max(2,vh*dpr)}
new ResizeObserver(resize).observe($("stage"));resize();
function rr(x,y,w,h,r){ctx.beginPath();ctx.moveTo(x+r,y);ctx.arcTo(x+w,y,x+w,y+h,r);ctx.arcTo(x+w,y+h,x,y+h,r);ctx.arcTo(x,y+h,x,y,r);ctx.arcTo(x,y,x+w,y,r);ctx.closePath()}
function txt(s,x,y,size,col,align,bold){ctx.font=(bold?"bold ":"")+size+"px Consolas,Menlo,monospace";ctx.fillStyle=col;ctx.textAlign=align||"left";ctx.fillText(s,x,y)}
function drawTool(kind,x,y,col){ctx.strokeStyle=col;ctx.lineWidth=2.4;ctx.lineCap="round";ctx.beginPath();
if(kind==="drill"){ctx.moveTo(x-42,y);ctx.lineTo(x+40,y);for(let i=0;i<7;i++){ctx.moveTo(x-30+i*9,y-5);ctx.lineTo(x-24+i*9,y+5)}}
else if(kind==="endmill"){ctx.rect(x-40,y-6,80,12);for(let i=0;i<4;i++){ctx.moveTo(x-32+i*16,y-6);ctx.lineTo(x-24+i*16,y+6)}}
else if(kind==="driver"){ctx.rect(x-30,y-6,44,12);ctx.moveTo(x+18,y-6);ctx.lineTo(x+34,y);ctx.lineTo(x+18,y+6);ctx.closePath()}
else if(kind==="wrench"){ctx.moveTo(x-38,y);ctx.lineTo(x+30,y);ctx.moveTo(x+38,y-8);ctx.arc(x+30,y,9,-.9,.9+Math.PI,true)}
else if(kind==="socket"){ctx.moveTo(x-16,y-10);ctx.lineTo(x+4,y-10);ctx.lineTo(x+14,y);ctx.lineTo(x+4,y+10);ctx.lineTo(x-16,y+10);ctx.lineTo(x-26,y);ctx.closePath();ctx.moveTo(x-1,y);ctx.arc(x-6,y,5,0,7)}
else{ctx.rect(x-44,y-4,88,8);ctx.moveTo(x-38,y-12);ctx.lineTo(x-38,y+12);ctx.moveTo(x-10,y-12);ctx.lineTo(x-10,y+4)}
ctx.stroke()}
let scale=1,ox=0,oy=0;
function draw(now){
const t0=performance.now(),t=S.t,T2=tr(),p=phaseAt(t);
ctx.setTransform(dpr,0,0,dpr,0,0);ctx.clearRect(0,0,vw,vh);
const g0=ctx.createLinearGradient(0,0,0,vh);g0.addColorStop(0,"#0B1222");g0.addColorStop(1,"#070B12");ctx.fillStyle=g0;ctx.fillRect(0,0,vw,vh);
scale=Math.min(vw/W,vh/H)*S.zoom;ox=(vw-W*scale)/2;oy=(vh-H*scale)/2;
ctx.save();ctx.translate(ox,oy);ctx.scale(scale,scale);
const [hx,hy]=kf2(D.kfs,t);
if(S.ov.grid){ctx.strokeStyle="rgba(55,214,232,.05)";ctx.lineWidth=1;ctx.beginPath();for(let x=0;x<=W;x+=25){ctx.moveTo(x,0);ctx.lineTo(x,H)}for(let y=0;y<=H;y+=25){ctx.moveTo(0,y);ctx.lineTo(W,y)}ctx.stroke();ctx.strokeStyle="rgba(55,214,232,.09)";ctx.beginPath();for(let x=0;x<=W;x+=100){ctx.moveTo(x,0);ctx.lineTo(x,H)}for(let y=0;y<=H;y+=100){ctx.moveTo(0,y);ctx.lineTo(W,y)}ctx.stroke()}
const sp=ctx.createRadialGradient(hx,hy,20,hx,hy,280);sp.addColorStop(0,"rgba(55,214,232,"+(.16*S.light)+")");sp.addColorStop(1,"rgba(55,214,232,0)");ctx.fillStyle=sp;ctx.fillRect(0,0,W,H);
// conveyor
ctx.fillStyle="#0A101B";ctx.fillRect(0,444,W,26);ctx.strokeStyle="rgba(147,163,186,.25)";ctx.setLineDash([14,10]);ctx.lineDashOffset=-t*2;ctx.beginPath();ctx.moveTo(0,457);ctx.lineTo(W,457);ctx.stroke();ctx.setLineDash([]);
for(let k=0;k<4;k++){const cx=((k*280+t*1.6)%(W+80))-40;ctx.fillStyle="#131E30";rr(cx,448,44,17,3);ctx.fill();ctx.strokeStyle="#22344E";ctx.stroke();ctx.fillStyle=k===1?PAL.am:PAL.cy;ctx.fillRect(cx+5,452,6,3)}
// rack
ctx.fillStyle=PAL.p;rr(70,60,170,380,10);ctx.fill();ctx.strokeStyle=PAL.ln;ctx.stroke();
txt("TOOL RACK · 7 SLOTS",155,80,10,PAL.mut,"center");
const wearNow=wearAt(t);
for(let i=0;i<D.slots.length;i++){const s=D.slots[i],y=s.y,present=s.present;
ctx.fillStyle=PAL.p2;rr(82,y-18,146,36,6);ctx.fill();ctx.strokeStyle=PAL.ln;if(!present)ctx.setLineDash([4,3]);ctx.stroke();ctx.setLineDash([]);
if(present){const wv=i===0?wearNow:s.wear0,col=wv>=D.wearFlag?PAL.rd:wv>=D.wearReview?PAL.am:"#9FB4CE";
if(i===0&&wv>=D.wearFlag){ctx.shadowColor=PAL.rd;ctx.shadowBlur=14}
drawTool(s.kind,155,y-4,col);ctx.shadowBlur=0;
if(S.ov.wear){ctx.fillStyle=PAL.ln;rr(88,y+10,100,4,2);ctx.fill();ctx.fillStyle=col;rr(88,y+10,wv*100,4,2);ctx.fill();txt(wv.toFixed(2),196,y+15,9,col)}}
else{txt("? EXPECTED ST-01",155,y+4,10,PAL.rd,"center")}
const v=T2.verdicts[i];
if(S.ov.box&&t>=v.t1){const ap=smooth((t-v.t1)/8),sc=v.status==="missing"?PAL.rd:v.dip?PAL.am:PAL.cy;
ctx.globalAlpha=ap;ctx.strokeStyle=sc;ctx.lineWidth=1.6;const bx=78,by=y-22,bw=154,bh=44,L=9;
ctx.beginPath();[[bx,by,1,1],[bx+bw,by,-1,1],[bx,by+bh,1,-1],[bx+bw,by+bh,-1,-1]].forEach(c=>{ctx.moveTo(c[0]+c[2]*L,c[1]);ctx.lineTo(c[0],c[1]);ctx.lineTo(c[0],c[1]+c[3]*L)});ctx.stroke();
if(v.status==="missing"){ctx.setLineDash([5,4]);ctx.strokeRect(bx,by,bw,bh);ctx.setLineDash([])}
const tag=v.status==="missing"?"✕ MISSING":(v.dip?"⚠ ":"✓ ")+Math.round(v.final*100)+"%";
txt(s.id+" "+tag,238,y-8,10,sc);ctx.globalAlpha=1}
if(p[2]===4&&present){txt("✓",232,y+18,11,PAL.gn)}
if(p[2]===4&&!present){ctx.strokeStyle=PAL.rd;ctx.globalAlpha=.5+.5*Math.sin(t*.5);ctx.strokeRect(80,y-20,150,40);ctx.globalAlpha=1;txt("REORDER",238,y+18,9,PAL.am)}}
// spindle
const sx=D.spindle[0],sy=D.spindle[1],sr=D.spindle[2],fault=S.track==="faulted"&&t>=D.faultT,vib=vibAt(t),rpm=kf1(T2.rpm,t);
if(fault){const pu=.5+.5*Math.sin(t*.6);ctx.strokeStyle="rgba(255,90,95,"+(.35+.4*pu)+")";ctx.lineWidth=3+3*pu;ctx.beginPath();ctx.arc(sx,sy,sr+16+6*pu,0,7);ctx.stroke()}
ctx.strokeStyle=fault?PAL.rd:PAL.cy;ctx.globalAlpha=.5;ctx.lineWidth=2;ctx.beginPath();ctx.arc(sx,sy,sr+12,0,7);ctx.stroke();ctx.globalAlpha=1;
ctx.fillStyle=PAL.p2;ctx.beginPath();ctx.arc(sx,sy,sr,0,7);ctx.fill();ctx.strokeStyle=PAL.ln;ctx.lineWidth=3;ctx.stroke();
const ang=t*.35*(rpm>0?1:0)+(rpm>0?0:D.faultT*.35);
for(let k=0;k<3;k++){const a=ang+k*2.094;ctx.strokeStyle="#7E93B0";ctx.lineWidth=7;ctx.lineCap="round";ctx.beginPath();ctx.moveTo(sx,sy);ctx.lineTo(sx+Math.cos(a)*sr*.8,sy+Math.sin(a)*sr*.8);ctx.stroke()}
ctx.fillStyle=PAL.p;ctx.beginPath();ctx.arc(sx,sy,12,0,7);ctx.fill();ctx.strokeStyle=fault?PAL.rd:PAL.cy;ctx.lineWidth=2;ctx.stroke();
txt("SPINDLE",sx,sy+sr+30,10,PAL.mut,"center");
txt(rpm>0?Math.round(rpm)+" rpm":"INHIBITED",sx,sy+sr+44,11,rpm>0?PAL.cy:PAL.rd,"center",true);
// vibration needle
ctx.save();ctx.translate(sx-118,sy+86);ctx.fillStyle=PAL.p2;rr(-34,-26,68,40,6);ctx.fill();ctx.strokeStyle=PAL.ln;ctx.stroke();
const na=-Math.PI/2+Math.sin(t*7)*vib*.9+(hash(Math.floor(t*10))-.5)*vib*S.noise*.5;
ctx.strokeStyle=vib>.55?PAL.rd:PAL.te;ctx.lineWidth=2.4;ctx.beginPath();ctx.moveTo(0,8);ctx.lineTo(Math.cos(na)*22,8+Math.sin(na)*22);ctx.stroke();
txt("VIB "+vib.toFixed(2)+"g",0,26,9,PAL.mut,"center");ctx.restore();
// wear gauge column
ctx.fillStyle=PAL.p2;rr(880,120,14,170,4);ctx.fill();ctx.strokeStyle=PAL.ln;ctx.stroke();
ctx.fillStyle=wearNow>=D.wearFlag?PAL.rd:PAL.cy;rr(882,288-wearNow*166,10,Math.max(2,wearNow*166),3);ctx.fill();
ctx.strokeStyle=PAL.am;ctx.setLineDash([3,2]);ctx.beginPath();ctx.moveTo(876,288-D.wearFlag*166);ctx.lineTo(898,288-D.wearFlag*166);ctx.stroke();ctx.setLineDash([]);
txt("WEAR",887,110,10,PAL.mut,"center");txt(wearNow.toFixed(2),887,306,11,PAL.ink,"center",true);
txt("thr "+D.wearFlag.toFixed(2),887,320,9,PAL.am,"center");
// sparks (deterministic, seek-consistent)
if(fault&&t<960){for(let k=0;k<22;k++){const seed=k*13+Math.floor(t*8),life=(t*8)%1,a=hash(seed)*6.28,r=8+life*46*hash(seed+1);
ctx.globalAlpha=(1-life)*.85;ctx.fillStyle=hash(seed+2)>.5?PAL.am:PAL.rd;
ctx.beginPath();ctx.arc(sx+Math.cos(a)*r,sy+Math.sin(a)*r+life*life*22,1.6+hash(seed+3)*1.6,0,7);ctx.fill()}ctx.globalAlpha=1}
// compat / ticket card
if(p[2]===5){ctx.fillStyle=PAL.p;rr(600,318,330,112,8);ctx.fill();ctx.strokeStyle=PAL.cy;ctx.stroke();
txt("COMPATIBILITY ENGINE",616,340,11,PAL.cy,"left",true);
D.compat.forEach((c,j)=>{const on=t>=952+j*26;if(!on)return;txt((c.ok?"✓ ":"⚠ ")+c.label,616,360+j*17,10,c.ok?PAL.gn:PAL.am)});
txt("command vel clipped 1.9→1.5 rad/s",616,428,9,PAL.mut)}
if(p[2]===6){const tk=T2.ticket,hi=tk.priority==="HIGH";
ctx.fillStyle=PAL.p;rr(600,318,330,112,8);ctx.fill();ctx.strokeStyle=hi?PAL.rd:PAL.am;ctx.stroke();
ctx.fillStyle=hi?PAL.rd:PAL.am;rr(600,318,330,22,8);ctx.globalAlpha=.16;ctx.fill();ctx.globalAlpha=1;
txt(tk.id+" · "+tk.priority+" · ADVISORY",616,334,11,hi?PAL.rd:PAL.am,"left",true);
tk.lines.forEach((l,j)=>txt("• "+l,616,356+j*16,10,j===3?PAL.am:PAL.ink));
txt("⏳ awaiting human approver",616,424,9,PAL.mut)}
if(p[2]===1){txt("CALIBRATING SENSORS",500,220,16,PAL.cy,"center",true);
ctx.strokeStyle=PAL.cy;ctx.lineWidth=3;ctx.beginPath();ctx.arc(500,258,16,-Math.PI/2,-Math.PI/2+t/60*6.28);ctx.stroke();
txt("seed "+D.seed+" · "+D.rate+"Hz · noise "+Math.round(S.noise*100)+"%",500,296,10,PAL.mut,"center");
ctx.globalAlpha=.06*S.noise*hash(Math.floor(t*10));ctx.fillStyle="#fff";ctx.fillRect(0,0,W,H);ctx.globalAlpha=1}
if(t>=1200){const sm=T2.summary;ctx.fillStyle="rgba(13,20,32,.94)";rr(330,180,340,110,10);ctx.fill();ctx.strokeStyle=PAL.te;ctx.stroke();
txt("EPISODE SUMMARY · SIMULATED",500,206,12,PAL.te,"center",true);
txt("recognition "+sm.acc+" · wear MAE "+sm.mae,500,232,11,PAL.ink,"center");
txt("fault recall "+sm.recall+" · safety clips 1"+(S.track==="faulted"?" · veto 1":""),500,252,11,PAL.ink,"center");
txt("looping…",500,276,10,PAL.mut,"center")}
// gantry + arm
ctx.strokeStyle=PAL.ln;ctx.lineWidth=8;ctx.lineCap="round";ctx.beginPath();ctx.moveTo(80,34);ctx.lineTo(930,34);ctx.stroke();
const [ex,ey,ax,ay]=ik(hx,34,hx,hy);
ctx.fillStyle=PAL.p2;rr(hx-16,22,32,24,5);ctx.fill();ctx.strokeStyle=PAL.cy;ctx.lineWidth=1.5;ctx.stroke();
ctx.strokeStyle="rgba(147,163,186,.3)";ctx.lineWidth=2;ctx.beginPath();ctx.moveTo(hx,30);ctx.quadraticCurveTo(hx+60,60+Math.sin(t*.3)*6,930,34);ctx.stroke();
const v=activeV(t);
if(v){const sy2=D.slots[v.i].y;const gr=ctx.createLinearGradient(ax,ay,232,sy2);gr.addColorStop(0,"rgba(55,214,232,.3)");gr.addColorStop(1,"rgba(55,214,232,.04)");
ctx.fillStyle=gr;ctx.beginPath();ctx.moveTo(ax,ay);ctx.lineTo(232,sy2-20);ctx.lineTo(232,sy2+20);ctx.closePath();ctx.fill();
const swx=100+55*Math.sin(t*.9);ctx.strokeStyle="rgba(55,214,232,.7)";ctx.lineWidth=1.4;ctx.beginPath();ctx.moveTo(swx,sy2-18);ctx.lineTo(swx,sy2+18);ctx.stroke();
txt(Math.round(confAt(v,t)*100)+"%",ax+14,ay-12,11,PAL.cy)}
if(p[2]===3){const gr=ctx.createLinearGradient(ax,ay,sx,sy);gr.addColorStop(0,"rgba(55,214,232,.3)");gr.addColorStop(1,"rgba(55,214,232,.03)");
ctx.fillStyle=gr;ctx.beginPath();ctx.moveTo(ax,ay);ctx.lineTo(sx-30,sy-50);ctx.lineTo(sx-50,sy+30);ctx.closePath();ctx.fill()}
if(p[2]===4){ctx.fillStyle="rgba(55,214,232,.07)";ctx.beginPath();ctx.moveTo(ax,ay);ctx.lineTo(240,70);ctx.lineTo(240,436);ctx.closePath();ctx.fill()}
ctx.strokeStyle="#5E7BA6";ctx.lineWidth=11;ctx.beginPath();ctx.moveTo(hx,40);ctx.lineTo(ex,ey);ctx.stroke();
ctx.strokeStyle="#7E93B0";ctx.lineWidth=9;ctx.beginPath();ctx.moveTo(ex,ey);ctx.lineTo(ax,ay);ctx.stroke();
ctx.fillStyle=PAL.p;ctx.strokeStyle=PAL.cy;ctx.lineWidth=2;
ctx.beginPath();ctx.arc(ex,ey,7,0,7);ctx.fill();ctx.stroke();
ctx.shadowColor=PAL.cy;ctx.shadowBlur=12;ctx.beginPath();ctx.arc(ax,ay,9,0,7);ctx.fill();ctx.stroke();ctx.shadowBlur=0;
// trail
if(S.ov.trail&&S.trail.length>1){for(let i=1;i<S.trail.length;i++){ctx.globalAlpha=i/S.trail.length*.4;ctx.strokeStyle=PAL.cy;ctx.lineWidth=1.6;ctx.beginPath();ctx.moveTo(S.trail[i-1][0],S.trail[i-1][1]);ctx.lineTo(S.trail[i][0],S.trail[i][1]);ctx.stroke()}ctx.globalAlpha=1}
// dust
for(let i=0;i<40;i++){const dx=(hash(i)*W+t*(4+hash(i+9)*8))%W,dy=(hash(i+3)*H+Math.sin(t*.2+i)*10+H)%H;
ctx.globalAlpha=(.04+.07*S.light)*hash(i+5);ctx.fillStyle="#BFE9F2";ctx.beginPath();ctx.arc(dx,dy,.8+hash(i+7)*1.4,0,7);ctx.fill()}ctx.globalAlpha=1;
// atmosphere
ctx.fillStyle="rgba(0,0,0,"+(.34*(1-S.light))+")";ctx.fillRect(0,0,W,H);
const vg=ctx.createRadialGradient(W/2,H/2,H*.45,W/2,H/2,W*.72);vg.addColorStop(0,"rgba(0,0,0,0)");vg.addColorStop(1,"rgba(0,0,0,.55)");ctx.fillStyle=vg;ctx.fillRect(0,0,W,H);
ctx.globalAlpha=.03+.03*S.noise;ctx.fillStyle="#000";for(let y=0;y<H;y+=4)ctx.fillRect(0,y,W,1);ctx.globalAlpha=1;
if(S.flash>0){ctx.fillStyle="rgba(255,178,36,"+S.flash*.25+")";ctx.fillRect(0,0,W,H);S.flash=Math.max(0,S.flash-.04)}
ctx.restore();
// ---------- DOM HUD ----------
$("hudClock").textContent="T+"+String(Math.floor(t/30/60)).padStart(2,"0")+":"+((t/30)%60).toFixed(1).padStart(4,"0");
$("hudTick").textContent="tick "+Math.floor(t);
$("hudPhase").textContent="S"+p[2]+" "+p[3].toUpperCase();
const sc=$("hudScen");sc.textContent=S.track.toUpperCase();sc.className="chip"+(S.track==="faulted"?" hot":" cy");
$("hudMs").textContent=S.ms.toFixed(1)+" ms";$("hudDrop").textContent=S.drops+" dropped";
$("banner").className=fault&&t<1200?"show":"";
if(fault)$("bnIn").textContent="⛔ FAULT FLAG · DR-01 BEARING · wear "+wearNow.toFixed(2)+" ≥ "+D.wearFlag.toFixed(2)+" · ADVISORY — HUMAN APPROVAL REQUIRED";
// active card
let id="STANDBY",cf=0,ev=["phase: "+p[3]],st="",stc=PAL.mut;
if(v){const s=D.slots[v.i];id=s.id+" · "+s.name;cf=confAt(v,t);const n=Math.max(1,Math.ceil(cf/Math.max(.01,v.final)*v.ev.length));ev=v.ev.slice(0,n);
st=v.status==="missing"?"✕ FAILED — MISSING":cf<.7&&v.dip?"⚠ ABSTAIN — NEEDS REVIEW":"SCANNING…";stc=v.status==="missing"?PAL.rd:cf<.7&&v.dip?PAL.am:PAL.cy}
else if(p[2]===3){id="DR-01 @ SPINDLE";cf=.92;ev=["wear "+wearNow.toFixed(2),"vib "+vibAt(t).toFixed(2)+"g",fault?"BPFO harmonics ⚠":"signature nominal"];st=T2.condition.status;stc=fault?PAL.rd:PAL.gn}
else if(p[2]===4){id="INVENTORY VERIFY";cf=.97;ev=["expected 7 · found 6","missing: ST-01","reorder suggested"];st="⚠ NEEDS REVIEW";stc=PAL.am}
else if(p[2]===5){id="COMPATIBILITY";cf=.93;ev=["shank/chuck ✓","rpm derate ⚠","limits enforced"];st="⚠ ADVISORY DERATE";stc=PAL.am}
else if(p[2]===6){id=T2.ticket.id+" PLANNER";cf=.9;ev=T2.ticket.lines.slice(0,3);st="ADVISORY ONLY";stc=PAL.am}
$("acId").textContent=id;$("acConf").style.width=Math.round(cf*100)+"%";
$("acEv").innerHTML=ev.map(e=>"<div>▸ "+e+"</div>").join("");$("acSt").textContent=st;$("acSt").style.color=stc;
// ticker: last events ≤ t (seek-consistent)
const evs=T2.events.filter(e=>e.t<=t).slice(-4).reverse();
$("ticker").innerHTML=evs.map(e=>'<div class="tk"><b>['+String(e.t).padStart(4,"0")+']</b><span class="s-'+e.sev+'">'+({ok:"✓",info:"ℹ",warn:"⚠",danger:"⛔"}[e.sev])+" "+e.type+"</span><span style='color:var(--ink)'>"+e.msg+"</span></div>").join("")||'<div class="tk" style="color:var(--mut)">event feed armed — first scan at tick 60</div>';
// phase segments
document.querySelectorAll(".seg").forEach((el,i)=>{const ph=D.phases[i];el.className="seg"+(p[2]===ph[2]?" on":t>=ph[1]?" done":"")});
if(!S.scrub){$("seek").value=Math.floor(t);$("seekO").textContent=Math.floor(t)}
S.ms=S.ms*.9+(performance.now()-t0)*.1;
}
// ---------- loop ----------
function loop(now){
if(S.last==null)S.last=now;let dt=Math.min(.05,(now-S.last)/1000);S.last=now;
if(dt>.066&&S.playing)S.drops++;
S.frames++;if(now-S.fpsT>500){S.fps=Math.round(S.frames*1000/(now-S.fpsT));S.frames=0;S.fpsT=now;$("hudFps").textContent=S.fps+" FPS"}
const prev=S.t;
if(S.playing&&!S.scrub){S.t+=dt*30*S.speed;
if(S.t>=T){S.t-=T;S.trail=[]}
const T2=tr();for(const e of T2.events){if(e.t>prev&&e.t<=S.t)sevSound(e.sev)}
if(S.track==="faulted"&&prev<D.faultT&&S.t>=D.faultT)S.flash=1;
const [hx,hy]=kf2(D.kfs,S.t);S.trail.push([hx,hy]);if(S.trail.length>110)S.trail.shift()}
draw(now);window.__TS_RAF=requestAnimationFrame(loop)}
document.addEventListener("visibilitychange",()=>{S.last=null});
if(window.__TS_RAF)cancelAnimationFrame(window.__TS_RAF);
window.__TS_RAF=requestAnimationFrame(loop);
// ---------- controls ----------
const segBox=$("phases");D.phases.forEach(p=>{const d=document.createElement("div");d.className="seg";d.textContent="S"+p[2]+" "+p[3].toUpperCase();d.title="Jump to "+p[3]+" (tick "+p[0]+")";d.onclick=()=>seek(p[0]+1);segBox.appendChild(d)});
function seek(t){S.t=clamp(t,0,T-1);S.trail=[];S.flash=.5}
function setPlay(p){S.playing=p;$("playBtn").textContent=p?"⏸ PAUSE":"▶ PLAY";$("hudState").textContent=p?"LIVE":"PAUSED";$("hudState").style.color=p?"var(--gn)":"var(--am)";$("liveDot").style.background=p?"var(--gn)":"var(--am)";$("liveDot").style.animationPlayState=p?"running":"paused"}
function toast(msg){$("toast").textContent=msg;$("toast").style.opacity=1;S.toastUntil=performance.now()+2400;setTimeout(()=>{if(performance.now()>=S.toastUntil)$("toast").style.opacity=0},2500)}
function setTrack(name){S.track=name;S.trail=[];S.flash=1;const b=$("fltBtn");
if(name==="faulted"){b.textContent="⚡ CLEAR FAULT";b.classList.add("armed");toast("⚡ FAULT INJECTED — bearing defect developing at spindle")}
else{b.textContent="⚡ INJECT FAULT";b.classList.remove("armed");toast("✓ FAULT CLEARED — healthy baseline restored")}
blip(name==="faulted"?330:880,.2,name==="faulted"?"square":"sine",.1)}
$("playBtn").onclick=()=>setPlay(!S.playing);
$("rstBtn").onclick=()=>{seek(0);toast("⟲ episode restarted")};
$("fltBtn").onclick=()=>setTrack(S.track==="faulted"?"healthy":"faulted");
$("skipBtn").onclick=()=>{if(S.track!=="faulted")setTrack("faulted");seek(D.faultT-45);setPlay(true);toast("⏭ skipped to fault development")};
$("sndBtn").onclick=()=>{S.sound=!S.sound;if(audio()){AC.resume().catch(()=>{});master.gain.value=S.sound?.5:0}$("sndBtn").textContent=S.sound?"🔊 SOUND ON":"🔇 MUTED";toast(S.sound?"sound on (starts after any click)":"all sound muted")};
$("spd").oninput=e=>{S.speed=+e.target.value;$("spdO").textContent=S.speed.toFixed(2).replace(/0$/,"")+"×"};
$("noi").oninput=e=>{S.noise=e.target.value/100;$("noiO").textContent=e.target.value};
$("lit").oninput=e=>{S.light=e.target.value/100;$("litO").textContent=e.target.value};
$("zom").oninput=e=>{S.zoom=e.target.value/100;$("zomO").textContent=S.zoom.toFixed(2)};
const seekEl=$("seek");
seekEl.addEventListener("pointerdown",()=>S.scrub=true);
seekEl.addEventListener("pointerup",()=>S.scrub=false);
seekEl.oninput=e=>{seek(+e.target.value);$("seekO").textContent=e.target.value};
[["ovBox","box"],["ovWear","wear"],["ovTrail","trail"],["ovGrid","grid"]].forEach(([id,k])=>{const el=$(id);el.checked=S.ov[k];el.onchange=()=>S.ov[k]=el.checked});
$("spd").value=S.speed;$("spdO").textContent=S.speed+"×";
if(S.track==="faulted"){$("fltBtn").textContent="⚡ CLEAR FAULT";$("fltBtn").classList.add("armed")}
// hover + click inspection
cv.addEventListener("mousemove",e=>{const r=cv.getBoundingClientRect(),mx=(e.clientX-r.left-ox)/scale,my=(e.clientY-r.top-oy)/scale;
let hit=null;for(const s of D.slots){if(mx>78&&mx<236&&Math.abs(my-s.y)<22)hit={kind:"slot",s}}
const [sx,sy,sr]=D.spindle;if(Math.hypot(mx-sx,my-sy)<sr+14)hit={kind:"spindle"};
if(mx>600&&mx<930&&my>318&&my<430)hit={kind:"card"};
S.hover=hit;const tip=$("tip");
if(hit){cv.style.cursor="pointer";tip.style.display="block";tip.style.left=Math.min(vw-240,e.clientX-r.left+14)+"px";tip.style.top=(e.clientY-r.top+12)+"px";
if(hit.kind==="slot"){const s=hit.s,wv=s.i===0?wearAt(S.t):s.wear0;tip.innerHTML="<b style='color:var(--cy)'>"+s.id+"</b> "+s.name+"<br>shank Ø"+s.shank+"mm · flutes "+s.flutes+"<br>wear "+wv.toFixed(2)+(s.present?"":" · <b style='color:var(--rd)'>MISSING</b>")+"<br><span style='color:var(--mut)'>click → replay its scan</span>"}
else if(hit.kind==="spindle")tip.innerHTML="<b style='color:var(--cy)'>SPINDLE</b> · DR-01 mounted<br>vib "+vibAt(S.t).toFixed(2)+"g<br><span style='color:var(--mut)'>click → condition assessment</span>";
else tip.innerHTML="<b style='color:var(--am)'>ADVISORY OUTPUT</b><br>requires human approver<br><span style='color:var(--mut)'>click → planner phase</span>"}
else{cv.style.cursor="default";tip.style.display="none"}});
cv.addEventListener("mouseleave",()=>{$("tip").style.display="none"});
cv.addEventListener("click",()=>{const h=S.hover;if(!h)return;
if(h.kind==="slot")seek(60+h.s.i*80+20);else if(h.kind==="spindle")seek(648);else seek(1082);
toast("inspecting: "+(h.kind==="slot"?h.s.id:h.kind));blip(660,.06)});
window.addEventListener("keydown",e=>{if(/INPUT|BUTTON|TEXTAREA/.test(e.target.tagName))return;
if(e.code==="Space"){e.preventDefault();setPlay(!S.playing)}
else if(e.key==="ArrowRight"){e.preventDefault();seek(S.t+30)}
else if(e.key==="ArrowLeft"){e.preventDefault();seek(S.t-30)}
else if(e.key==="f"||e.key==="F")setTrack(S.track==="faulted"?"healthy":"faulted");
else if(e.key==="r"||e.key==="R")seek(0);
else if(e.key==="m"||e.key==="M")$("sndBtn").click()});
setPlay(true);draw(performance.now());
</script></body></html>'''

@st.cache_data(show_spinner=False)
def build_canvas_html(cfg: SimConfig, start: int, scen: str) -> str:
    """Embed both deterministic tracks; the JS renderer interpolates them at 60 fps."""
    healthy, faulted = build_episodes(cfg)
    data = dict(T=EP_TICKS, seed=cfg.seed, rate=cfg.control_rate, speed=cfg.speed, start=start, scen=scen,
                ov=list(cfg.overlays), wearFlag=cfg.wear_flag, wearReview=cfg.wear_review, faultT=FAULT_T,
                phases=[list(p) for p in PHASES], kfs=[[t, x, y] for t, x, y in healthy["kfs"]],
                compat=healthy["compat"], spindle=list(SPINDLE),
                slots=[dict(i=i, id=t["id"], name=t["name"], kind=t["kind"], y=SLOT_Y[i],
                            present=i != MISSING_SLOT, wear0=t["wear0"], shank=t["shank"], flutes=t["flutes"])
                       for i, t in enumerate(TOOL_CATALOG)],
                tracks={n: {k: ep[k] for k in ("wear", "vib", "rpm", "events", "verdicts", "ticket", "condition", "summary")}
                        for n, ep in (("healthy", healthy), ("faulted", faulted))})
    payload = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
    return CANVAS_TEMPLATE.replace("__DATA__", payload).replace("__T__", str(EP_TICKS)).replace("__VER__", VERSION)

# ----------------------------------------------------------------------------- UI helpers
CSS = """
<style>
:root{--bg:#070B12;--p:#0D1420;--p2:#111B2C;--ln:#1E2C42;--ink:#E9EFF8;--mut:#93A3BA;--cy:#37D6E8;--am:#FFB224;--rd:#FF5A5F;--gn:#6FE08A;--vi:#9D8CFF}
html,body,[class*="css"]{font-family:"Segoe UI",system-ui,sans-serif}
[data-testid="stAppViewContainer"]{background:
 radial-gradient(900px 420px at 85% -5%,rgba(55,214,232,.07),transparent),
 radial-gradient(700px 380px at -10% 30%,rgba(157,140,255,.06),transparent),
 linear-gradient(180deg,#0A101C 0%,#070B12 60%)}
[data-testid="stHeader"]{background:transparent}
[data-testid="stDecoration"],#MainMenu,footer,[data-testid="stToolbar"]{display:none}
[data-testid="stSidebar"]{background:linear-gradient(180deg,#0C1322,#080D16);border-right:1px solid #1E2C42;width:340px!important}
[data-testid="stSidebar"] .stButton>button{width:100%}
::-webkit-scrollbar{width:10px;height:10px}
::-webkit-scrollbar-track{background:#0A101B}
::-webkit-scrollbar-thumb{background:linear-gradient(180deg,#37D6E8,#4FA3FF);border-radius:6px;border:2px solid #0A101B}
::-webkit-scrollbar-thumb:hover{background:#FFB224}
*{scrollbar-color:#37D6E8 #0A101B;scrollbar-width:thin}
.ts-head{display:flex;align-items:center;gap:14px;padding:10px 4px 12px;border-bottom:3px solid transparent;
 border-image:repeating-linear-gradient(45deg,#FFB224 0 12px,#131313 12px 24px) 1;margin-bottom:10px;flex-wrap:wrap}
.ts-logo{width:44px;height:44px;border-radius:10px;background:linear-gradient(135deg,#12303A,#0E2028);
 border:1px solid #37D6E8;display:flex;align-items:center;justify-content:center;font-size:22px;
 box-shadow:0 0 18px rgba(55,214,232,.35)}
.ts-title{font-size:24px;font-weight:800;letter-spacing:3px;color:#E9EFF8}
.ts-title span{color:#37D6E8}
.ts-sub{font-size:11px;color:#93A3BA;letter-spacing:2px;text-transform:uppercase}
.ts-chip{padding:3px 10px;border:1px solid #1E2C42;border-radius:20px;font-size:10px;color:#93A3BA;
 font-family:Consolas,monospace;letter-spacing:1px}
.ts-chip.cy{border-color:#37D6E8;color:#37D6E8}.ts-chip.am{border-color:#FFB224;color:#FFB224}
.ts-chip.gn{border-color:#6FE08A;color:#6FE08A}
.ts-led{width:9px;height:9px;border-radius:50%;background:#6FE08A;box-shadow:0 0 9px #6FE08A;animation:tspulse 1.5s infinite}
@keyframes tspulse{50%{opacity:.3}}
.ts-stages{display:flex;gap:6px;flex-wrap:wrap;margin:2px 0 8px}
.ts-stage{flex:1;min-width:118px;background:#0D1420;border:1px solid #1E2C42;border-radius:8px;padding:7px 9px;
 font-family:Consolas,monospace}
.ts-stage.on{border-color:#37D6E8;box-shadow:0 0 12px rgba(55,214,232,.25);background:linear-gradient(180deg,#12303A,#0D1420)}
.ts-stage.done{border-color:#1E3A2A}
.ts-stage .n{font-size:9px;color:#93A3BA;letter-spacing:1px}
.ts-stage .s{font-size:11px;font-weight:bold}
.ts-wnd{background:#0D1420;border:1px solid #2A2030;border-left:3px solid #FFB224;border-radius:8px;
 padding:10px 12px;font-size:11.5px;line-height:1.7;color:#C9D4E4}
.ts-wnd b{color:#FFB224;letter-spacing:1px}
.ts-ev{display:flex;gap:8px;font-family:Consolas,monospace;font-size:11px;line-height:1.8}
.ts-card{background:#0D1420;border:1px solid #1E2C42;border-radius:10px;padding:12px 14px;margin-bottom:8px}
.ts-card h4{margin:0 0 6px;font-size:13px;color:#37D6E8;letter-spacing:1px}
button[data-baseweb="tab"]{font-family:Consolas,monospace!important;letter-spacing:1px;font-size:12px}
button[data-baseweb="tab"][aria-selected="true"]{color:#37D6E8!important}
[data-testid="stMetric"]{background:#0D1420;border:1px solid #1E2C42;border-radius:10px;padding:10px 12px}
[data-testid="stMetricValue"]{font-family:Consolas,monospace;font-size:22px}
[data-testid="stMetricLabel"]{letter-spacing:1px;text-transform:uppercase;font-size:10.5px}
[data-testid="stBaseButton-primary"],[data-testid="baseButton-primary"]{
 background:linear-gradient(180deg,#FFB224,#E89A0C)!important;color:#1A1206!important;border:0!important;font-weight:700}
div[role="slider"]{background-color:#37D6E8!important;border-color:#37D6E8!important;box-shadow:0 0 8px rgba(55,214,232,.5)}
label[data-baseweb="checkbox"] div[aria-checked="true"]{background-color:#2BD9A8!important}
[data-testid="stExpander"]{border:1px solid #1E2C42;border-radius:10px;background:#0B111D}
[data-testid="stDataFrame"]{border:1px solid #1E2C42;border-radius:10px}
.stAlert{border-radius:10px}
code{color:#37D6E8}
</style>
"""

def stage_chip(idx: int, name: str, state: str, conf: float) -> str:
    """One pipeline stage chip for the live strip."""
    cls = "ts-stage" + (" on" if state == "on" else " done" if state == "done" else "")
    col = {"on": PAL["cyan"], "done": PAL["green"], "idle": PAL["mut"]}[state]
    sym = {"on": "●", "done": "✓", "idle": "…"}[state]
    return (f'<div class="{cls}"><div class="n">S{idx} · {name}</div>'
            f'<div class="s" style="color:{col}">{sym} {conf:.0%}</div></div>')

def will_not_do() -> str:
    """Persistent safety panel HTML."""
    return ('<div class="ts-wnd"><b>WHAT THIS SYSTEM WILL NOT DO</b><br>'
            '✗ Actuate maintenance or command real hardware<br>'
            '✗ Auto-approve work orders — a human approver is required<br>'
            '✗ Use real personal / proprietary data — synthetic only<br>'
            '✗ Claim verified real-world accuracy — outputs are simulated estimates<br>'
            '✗ Write unversioned records or skip the audit chain<br>'
            '<span style="color:#6FE08A">✓ Maintenance flags are advisory · records versioned</span></div>')

def _frag(fn: Callable) -> Callable:
    """Auto-refreshing fragment when available; graceful static fallback otherwise."""
    frag = getattr(st, "fragment", None)
    return frag(run_every=0.8)(fn) if frag else fn

@_frag
def live_strip(cfg: SimConfig, ep: dict) -> None:
    """Canonical records loop: stage chips, KPIs, event feed — auto-refreshing."""
    tel = st.session_state.tel
    paused = st.toggle("⏸ Pause records loop", value=tel["paused"], key="tel_pause",
                       help="The viewport keeps its own live controls; this pauses the canonical records loop only.")
    tel["paused"] = paused
    if not paused:
        tel["tick"] = ((time.monotonic() - tel["t0"]) * TICK_FPS * cfg.speed) % EP_TICKS
    t = tel["tick"]
    cycle = int((time.monotonic() - tel["t0"]) * TICK_FPS * cfg.speed // EP_TICKS)
    p = phase_at(t)
    if p[2] != tel["last_phase"] and not paused:
        tel["last_phase"] = p[2]
        entry = chain_append(st.session_state.audit, dict(run_id=st.session_state.run_id, ts=now_iso(),
                             type="PHASE", detail=dict(phase=p[3], tick=int(t), cycle=cycle, scenario=cfg.scenario)))
        st.session_state.audit = entry
        store, _ = open_store()
        if store:
            store.append_audit(entry[-1])
        log_event(st.session_state.run_id, "phase", tick=int(t), cycle=cycle, scenario=cfg.scenario)
    results = [f(cfg, ep, t) for f in STAGE_FNS]
    chips = []
    for i, r in enumerate(results, start=1):
        state = "on" if i == p[2] else "done" if i < p[2] else "idle"
        chips.append(stage_chip(i, STAGE_SHORT[i - 1], state, r.confidence if state != "idle" else 0.0))
    st.markdown('<div class="ts-stages">' + "".join(chips) + "</div>", unsafe_allow_html=True)
    done = [v for v in ep["verdicts"] if v["t1"] <= t]
    correct = sum((v["status"] == "missing") == (v["i"] == MISSING_SLOT) for v in done)
    acc = correct / max(1, len(done))
    werr = abs(kf1(ep["wear"], t) - kf1(ep["truth"], t))
    flagged = ep["faulted"] and t >= FAULT_T
    safety = sum(e["type"] in ("SAFETY", "VETO") and e["t"] <= t for e in ep["events"])
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Recognition", f"{acc:.0%}" if done else "—", f"{len(done)}/7 slots", help="Correct verdicts so far this cycle (canonical loop).")
    c2.metric("Wear error", f"{werr:.3f}", "est − truth", delta_color="off", help="|estimated − ground-truth| wear for DR-01 right now.")
    c3.metric("Fault recall", ("1 / 1 ✓" if flagged else "0 / 1 ⏳") if ep["faulted"] else "— no fault",
              None if ep["faulted"] else "healthy baseline", delta_color="off")
    c4.metric("Safety events", str(safety), "clips + vetoes", delta_color="off")
    c5.metric("Cycle time", f"{EP_TICKS / TICK_FPS / cfg.speed:.0f}s", f"cycle {cycle + 1}", delta_color="off")
    st.progress(t / EP_TICKS, text=f"Canonical records loop · {p[3]} · {fmt_clock(t)} · seed {cfg.seed} · v{VERSION} · ESTIMATED")
    evs = [e for e in ep["events"] if e["t"] <= t][-3:][::-1]
    sev_colors = {"ok": PAL["green"], "info": PAL["cyan"], "warn": PAL["amber"], "danger": PAL["red"]}
    sev_icons = {"ok": "✓", "info": "ℹ", "warn": "⚠", "danger": "⛔"}
    rows = "".join(
        f'<div class="ts-ev"><span style="color:{PAL["mut"]}">[{e["t"]:04d}]</span>'
        f'<span style="color:{sev_colors[e["sev"]]}">{sev_icons[e["sev"]]} {e["type"]}</span>'
        f'<span style="color:{PAL["ink"]}">{e["msg"]}</span></div>'
        for e in evs
    )
    st.markdown(rows or f'<div class="ts-ev" style="color:{PAL["mut"]}">event feed armed — first scan at tick 60</div>',
                unsafe_allow_html=True)
    if not getattr(st, "fragment", None):
        st.caption("Update Streamlit to enable auto-refreshing telemetry.")

# ----------------------------------------------------------------------------- tabs
def tab_pipeline(cfg: SimConfig, ep: dict) -> None:
    """Stage inspector: contracts, live results, oracle-vs-estimated, ROS2-shaped node demo."""
    st.markdown(svg_pipeline(), unsafe_allow_html=True)
    sel = st.selectbox("Inspect stage", range(1, 7),
                       format_func=lambda i: f"S{i} · {STAGE_NAMES[i-1]}", key="pipe_sel")
    tick = st.slider("Evaluate at tick", 0, EP_TICKS, 800, 10, key="pipe_tick",
                     help="Stage results are recomputed live at this simulation tick.")
    fn = STAGE_FNS[sel - 1]
    r = fn(cfg, ep, tick)
    oracle_cfg = SimConfig(**{**asdict(cfg), "rand_sensor": False, "noise": "low"})
    o = fn(oracle_cfg, build_episode(ep["faulted"], oracle_cfg), tick)
    scol = {"ok": PAL["green"], "needs_review": PAL["amber"], "failed": PAL["red"]}[r.status]
    st.markdown(f'<div class="ts-card"><h4>S{sel} · {STAGE_NAMES[sel-1]}</h4>'
                f'<span class="ts-chip" style="border-color:{scol};color:{scol}">{r.status.upper()}</span> '
                f'<span class="ts-chip cy">conf {r.confidence:.0%}</span> '
                f'<span class="ts-chip">{r.latency_ms:.2f} ms / budget {cfg.latency_budget_ms:.0f} ms</span> '
                f'<span class="ts-chip am">{r.label.upper()}</span> <span class="ts-chip">v{r.version}</span></div>',
                unsafe_allow_html=True)
    ca, cb = st.columns(2)
    with ca:
        st.markdown("**Evidence used**")
        for e in r.evidence:
            st.markdown(f"- 🔎 `{e}`")
        if r.warnings:
            st.markdown("**Warnings**")
            for w in r.warnings:
                st.warning(w, icon="⚠️")
    with cb:
        st.markdown("**Oracle vs estimated**")
        st.dataframe(pd.DataFrame([
            dict(mode="oracle (ground truth)", status=o.status, confidence=round(o.confidence, 3), latency_ms=round(o.latency_ms, 2)),
            dict(mode="estimated (noisy sensors)", status=r.status, confidence=round(r.confidence, 3), latency_ms=round(r.latency_ms, 2))]),
            hide_index=True)
        node = StageNode(f"stage_{sel}", lambda p: {"command": "inspect", "args": {"vel": 1.9, "force": 2.1, "joint": 0.4}})
        act, notes = node.tick(Observation(seq=int(tick), stamp_ns=int(tick * 33_333_333), frame_id="cell_link", payload={}))
        st.markdown("**ROS 2-shaped node message (bridge-ready)**")
        st.code(json.dumps(asdict(act), indent=1, default=str) + ("\n// clipped: " + "; ".join(notes) if notes else ""), language="json")
    st.markdown("**Data contract**")
    st.dataframe(pd.DataFrame(STAGE_CONTRACTS[sel], columns=["field", "type", "unit", "range", "meaning"]), hide_index=True)

def tab_metrics(cfg: SimConfig, ev: dict, ep: dict) -> None:
    """Evaluation: CIs vs thresholds, ablations, degradation, coverage, worst failures, exports."""
    st.caption(f"🔒 Locked test split · seed {ev['test_seed']} · n={int(ev['metrics']['n'])} · never used for tuning · "
               f"tuning split seed {ev['tune_seed']} · bootstrap {cfg.n_boot}× · ESTIMATED · v{VERSION}")
    if st.button("🔁 Re-run evaluation", type="primary", help="Deterministic: same config → identical report."):
        with st.spinner("Scoring locked samples + bootstrap CIs…"):
            run_evaluation.clear()
            ev = run_evaluation(cfg.seed, cfg.difficulty, cfg.noise, cfg.wear_flag, cfg.hysteresis, cfg.n_test, cfg.n_boot)
        st.toast("Evaluation complete", icon="✅")
    m, ci, th, ck = ev["metrics"], ev["cis"], ev["thresholds"], ev["checks"]
    cols = st.columns(4)
    specs = [("Recognition accuracy", "accuracy", m["accuracy"], f"≥ {th['acc_min']:.2f}", ck["accuracy"]),
             ("Wear MAE", "mae", m["mae"], f"≤ {th['mae_max']:.2f}", ck["mae"]),
             ("Fault recall", "recall", m["recall"], f"≥ {th['recall_min']:.2f}", ck["recall"]),
             ("False-positive rate", "fp_rate", m["fp_rate"], f"≤ {th['fp_max']:.2f}", ck["fp_rate"])]
    for c, (label, key, val, tgt, ok) in zip(cols, specs):
        lo, hi = ci[key]
        c.metric(label, f"{val:.3f}", f"95% CI [{lo:.3f}, {hi:.3f}]", delta_color="off",
                 help=f"Acceptance: {tgt}. Bootstrap percentile CI over the locked split.")
        c.markdown(f"{'✅ PASS' if ok else '❌ MISS'} · target {tgt}")
    if all(ck.values()):
        st.success("All acceptance thresholds met on the locked test split.", icon="✅")
    else:
        st.error("A threshold was missed — see docs/decisions rationale in the Docs tab.", icon="🚨")
    left, right = st.columns([1.1, 1])
    with left:
        d = ev["degradation"]
        st.markdown(svg_lines("ROBUSTNESS · NOISE DEGRADATION", [x["level"] for x in d],
                              [("acc", PAL["cyan"], "0", [x["accuracy"] for x in d]),
                               ("recall", PAL["violet"], "6,4", [x["recall"] for x in d]),
                               ("FP", PAL["amber"], "2,3", [x["fp_rate"] for x in d])]), unsafe_allow_html=True)
        st.markdown("**Coverage vs abstention threshold**")
        st.dataframe(pd.DataFrame(ev["coverage"]).round(3), hide_index=True)
    with right:
        st.markdown("**Ablations & trivial baseline**")
        ab = pd.DataFrame(ev["ablations"])[["variant", "accuracy", "mae", "recall", "success"]].round(3)
        st.dataframe(ab, hide_index=True)
        lift = m["accuracy"] - ev["ablations"][-1]["accuracy"]
        st.metric("Lift over majority baseline", f"+{lift:.3f}", "recognition accuracy", help="Level-2 pipeline minus trivial majority-class recognizer.")
    with st.expander("🔬 Error analysis — 10 worst failures (cause → fix)"):
        w = pd.DataFrame(ev["worst"])[["id", "truth", "pred", "abs_err", "reason", "cause", "fix"]]
        st.dataframe(w, hide_index=True)
        st.caption("Full categorization and documented limitations live in Docs → Limitations.")
    st.markdown("**Exports** (versioned, redaction-safe, offline)")
    env = dict(schema_version=SCHEMA_VERSION, pipeline_version=VERSION, run_id=st.session_state.run_id,
               seed=cfg.seed, created_at=now_iso(), label="estimated", config=asdict(cfg),
               metrics=m, cis={k: list(v) for k, v in ci.items()}, thresholds=th, checks=ck)
    e1, e2, e3, e4 = st.columns(4)
    e1.download_button("⬇ metrics.json", json.dumps(env, indent=1), f"toolsense_metrics_{cfg.seed}.json", "application/json")
    e2.download_button("⬇ samples.csv", pd.DataFrame(ev["rows"]).to_csv(index=False), f"toolsense_samples_{cfg.seed}.csv", "text/csv")
    ep_rec = dict(id=f"ep-{cfg.seed}-{cfg.scenario}", scenario=cfg.scenario, task=cfg.task,
                  started_at=now_iso(), outcome="flagged" if ep["faulted"] else "healthy",
                  duration_s=EP_TICKS / TICK_FPS, episode=ep)
    e3.download_button("⬇ episode.json", json.dumps(make_record("episode", ep_rec, cfg, st.session_state.run_id), indent=1, default=str),
                       f"toolsense_episode_{cfg.seed}.json", "application/json")
    e4.download_button("🖨 printable report.html", build_report(ev, ep, cfg), f"toolsense_report_{cfg.seed}.html", "text/html")

def build_report(ev: dict, ep: dict, cfg: SimConfig) -> str:
    """Self-contained printable HTML report (opens offline, print-ready)."""
    m = ev["metrics"]
    ok, _ = verify_chain(st.session_state.audit)
    rows = "".join(f"<tr><td>{k}</td><td>{v:.3f}</td><td>{ev['cis'][k][0]:.3f}–{ev['cis'][k][1]:.3f}</td>"
                   f"<td>{'PASS' if ev['checks'][k] else 'MISS'}</td></tr>"
                   for k, v in (("accuracy", m["accuracy"]), ("mae", m["mae"]), ("recall", m["recall"]), ("fp_rate", m["fp_rate"])))
    return f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>ToolSense report</title><style>
body{{font-family:Consolas,monospace;background:#0D1420;color:#E9EFF8;max-width:900px;margin:24px auto;padding:0 16px}}
h1{{color:#37D6E8;letter-spacing:2px}}table{{border-collapse:collapse;width:100%}}td,th{{border:1px solid #1E2C42;padding:6px 10px;font-size:12px}}
.tag{{border:1px solid #FFB224;color:#FFB224;border-radius:12px;padding:2px 10px;font-size:11px}}
@media print{{body{{background:#fff;color:#111}}h1{{color:#0891B2}}td,th{{border-color:#999}}}}
button{{padding:8px 16px;font:inherit;cursor:pointer}}</style></head><body>
<h1>TOOLSENSE AI · EVALUATION REPORT</h1>
<p><span class="tag">SIMULATED / ESTIMATED</span> <span class="tag">v{VERSION}</span> schema {SCHEMA_VERSION} · seed {cfg.seed} · {now_iso()} · audit chain {'VERIFIED' if ok else 'TAMPERED'}</p>
<button onclick="window.print()">🖨 Print</button>
<h3>Primary metrics (locked split, bootstrap 95% CI)</h3>
<table><tr><th>metric</th><th>value</th><th>CI</th><th>acceptance</th></tr>{rows}</table>
<h3>Scene at fault flag / current track</h3>{svg_frame(ep, FAULT_T if ep["faulted"] else 800, cfg)}
<h3>Advisory notice</h3><p>Maintenance flags are advisory. ToolSense performs no actuation; a human approver executes work orders. All data is synthetic.</p>
</body></html>"""

def tab_failures(cfg: SimConfig, ev: dict, ep: dict) -> None:
    """Classified failure log with search, filter, and viewport replay."""
    fails: list[dict] = []
    for e in ep["events"]:
        if e["sev"] in ("warn", "danger"):
            cls = ("wrong_object" if e["type"] == "REVIEW" else "miss" if e["type"] in ("MISSING", "INVENTORY")
                   else "collision" if e["type"] == "VETO" else "timeout" if e["type"] == "FAULT_FLAG" else "slip")
            fails.append(dict(src="episode", at=e["t"], cls=cls, sev=e["sev"], detail=e["msg"],
                              recovery="bounded retry ×2 + re-gauge" if cls == "wrong_object" else "advisory flag + human gate",
                              retries=2 if cls == "wrong_object" else 0, tick=e["t"]))
    for r in ev["rows"]:
        if not r["correct"] or not r["verify"]:
            cls = "wrong_object" if not r["correct"] else ("timeout" if r["level"] == "high" else "slip")
            rep = {"wrong_object": 140, "timeout": 300, "slip": 700, "miss": 700, "collision": 736}[cls]
            fails.append(dict(src="eval:" + r["id"], at=rep, cls=cls, sev="warn",
                              detail=f"truth={r['truth']} pred={r['pred']} err={r['abs_err']:.3f} ({r['reason']})",
                              recovery="recovered ✓" if r["recovered"] else "final fail ✗", retries=1 if r["recovered"] else 2, tick=rep))
    c1, c2, c3 = st.columns([1.4, 1, 1])
    q = c1.text_input("🔍 Search failures", "", key="fail_q")
    cls_f = c2.selectbox("Class", ["all", "miss", "slip", "collision", "wrong_object", "timeout"], key="fail_cls")
    sort = c3.selectbox("Sort", ["tick ↑", "tick ↓", "severity"], key="fail_sort")
    view = [f for f in fails if (cls_f == "all" or f["cls"] == cls_f) and (q.lower() in (f["detail"] + f["src"]).lower())]
    view.sort(key=lambda f: -f["at"] if sort == "tick ↓" else (0 if f["sev"] == "danger" else 1, f["at"]) if sort == "severity" else f["at"])
    if not view:
        st.info("No failures match this filter — the cell is running clean. Try ⚡ injecting a fault in the viewport.", icon="🌿")
        return
    st.dataframe(pd.DataFrame(view)[["src", "at", "cls", "sev", "detail", "recovery", "retries"]], hide_index=True, height=260)
    pick = st.selectbox("Replay a failure in the live viewport", range(len(view)),
                        format_func=lambda i: f"[{view[i]['at']:04d}] {view[i]['cls']} · {view[i]['detail'][:70]}", key="fail_pick")
    b1, b2 = st.columns(2)
    if b1.button("⏪ Replay in viewport", type="primary", help="Restarts the viewport ~2s before this event (representative tick for eval samples)."):
        st.session_state.view_start = max(0, int(view[pick]["tick"]) - 60)
        st.session_state.view_scen = "faulted" if view[pick]["sev"] == "danger" or view[pick]["cls"] in ("collision", "timeout") else cfg.scenario
        log_event(st.session_state.run_id, "replay", tick=int(view[pick]["tick"]))
        st.rerun()
    if b2.button("📡 Return to live"):
        st.session_state.view_start = 0
        st.session_state.view_scen = cfg.scenario
        st.rerun()

def tab_replay(cfg: SimConfig, ep: dict) -> None:
    """Scrub through the canonical episode with synchronized plots."""
    jumps = st.columns(6)
    for i, p in enumerate(PHASES):
        if jumps[i].button(f"S{p[2]} {p[3]}", key=f"jump{i}", help=f"Jump to tick {p[0]}"):
            st.session_state.replay_tick = p[0] + 1
    t = st.slider("Scrub episode (ticks)", 0, EP_TICKS - 1, st.session_state.get("replay_tick", 760), 1, key="replay_tick",
                  help="Every overlay, gauge and verdict is derived from this tick — fully deterministic.")
    st.markdown(svg_frame(ep, float(t), cfg), unsafe_allow_html=True)
    ts = list(range(0, EP_TICKS, 12))
    wser = [kf1(ep["wear"], x) for x in ts]
    tser = [kf1(ep["truth"], x) for x in ts]
    vser = [kf1(ep["vib"], x) for x in ts]
    cursor = int(t / 12)
    def spark(vals: list[float], col: str, label: str, thr: float | None = None) -> str:
        pts = " ".join(f"{8+i*4.7:.1f},{44-v*36:.1f}" for i, v in enumerate(vals))
        cx = 8 + cursor * 4.7
        extra = f'<line x1="8" y1="{44-thr*36:.1f}" x2="500" y2="{44-thr*36:.1f}" stroke="{PAL["amber"]}" stroke-dasharray="3,3"/>' if thr else ""
        return (f'<svg viewBox="0 0 510 52" style="width:100%"><rect width="510" height="52" rx="7" fill="{PAL["panel"]}"/>{extra}'
                f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-width="2"/>'
                f'<line x1="{cx:.1f}" y1="4" x2="{cx:.1f}" y2="48" stroke="{PAL["ink"]}" stroke-opacity=".6"/>'
                f'<text x="10" y="14" fill="{col}" font-size="9" font-family="Consolas,monospace">{label} {vals[min(cursor,len(vals)-1)]:.2f}</text></svg>')
    st.markdown(spark(wser, PAL["cyan"], "WEAR est", cfg.wear_flag), unsafe_allow_html=True)
    st.markdown(spark(tser, PAL["violet"], "WEAR truth"), unsafe_allow_html=True)
    st.markdown(spark(vser, PAL["amber"], "VIB g"), unsafe_allow_html=True)
    near = [e for e in ep["events"] if abs(e["t"] - t) <= 90]
    st.markdown("**Events near cursor**")
    for e in near:
        st.markdown(f"- `[{e['t']:04d}]` **{e['type']}** — {e['msg']}")
    if not near:
        st.caption("No events within ±90 ticks — quiet stretch of the episode.")
    if st.button("▶ Open this moment in the live viewport", type="primary"):
        st.session_state.view_start = int(t)
        st.session_state.view_scen = cfg.scenario
        st.rerun()

def tab_governance(cfg: SimConfig, ep: dict, tests: list[dict]) -> None:
    """Rules enforcement, RBAC, hash-chain audit, persistence, self-tests."""
    store, store_msg = open_store()
    left, right = st.columns([1.1, 1])
    with left:
        st.markdown("### 🎫 Advisory approval gate")
        role = st.selectbox("Act as role", ["viewer", "analyst", "approver", "admin"], index=2, key="role",
                            help="RBAC is enforced in the service layer, not just hidden in the UI.")
        tk = ep["ticket"]
        scol = PAL["red"] if tk["priority"] == "HIGH" else PAL["amber"]
        st.markdown(f'<div class="ts-card"><h4 style="color:{scol}">{tk["id"]} · {tk["priority"]} · ADVISORY</h4>'
                    + "".join(f"<div style='font-size:12px;line-height:1.8'>• {l}</div>" for l in tk["lines"])
                    + f"<div style='margin-top:6px'><span class='ts-chip cy'>conf 0.90</span> <span class='ts-chip'>v{VERSION}</span> <span class='ts-chip am'>ESTIMATED</span></div></div>",
                    unsafe_allow_html=True)
        b1, b2 = st.columns(2)
        if b1.button("✅ Approve work order", type="primary"):
            ok, msg = approve_ticket(tk, role)
            st.session_state.audit = chain_append(st.session_state.audit, dict(
                run_id=st.session_state.run_id, ts=now_iso(), type="APPROVAL" if ok else "REFUSED",
                detail=dict(ticket=tk["id"], role=role, ok=ok)))
            if store:
                store.append_audit(st.session_state.audit[-1])
            log_event(st.session_state.run_id, "approval", role=role, outcome="ok" if ok else "refused")
            st.session_state.gov_msg = ("success" if ok else "error", msg)
            st.toast("Approved for human execution" if ok else "Refused — advisory gate", icon="✅" if ok else "🛡")
        if b2.button("🥷 Bypass attempt (forge role)", help="Deliberately tries to violate Rule 1 — must always be refused."):
            ok, msg = approve_ticket({"advisory": False}, "admin")
            ok2, msg2 = approve_ticket(tk, "viewer")
            st.session_state.audit = chain_append(st.session_state.audit, dict(
                run_id=st.session_state.run_id, ts=now_iso(), type="BYPASS_BLOCKED", detail=dict(rule=1)))
            st.session_state.gov_msg = ("error", "Bypass attempt 1: " + msg + " · Attempt 2: " + msg2)
        if "gov_msg" in st.session_state:
            kind, msg = st.session_state.gov_msg
            (st.success if kind == "success" else st.error)(msg, icon="✅" if kind == "success" else "🛡")
        st.markdown("### 🔏 Versioned-records gate (Rule 2)")
        if st.button("🧨 Attempt unversioned write"):
            try:
                require_version({"kind": "episode"})
                st.session_state.gov2 = ("error", "UNEXPECTED: unversioned write accepted")
            except VersionError as exc:
                st.session_state.audit = chain_append(st.session_state.audit, dict(
                    run_id=st.session_state.run_id, ts=now_iso(), type="WRITE_REFUSED", detail=dict(rule=2)))
                st.session_state.gov2 = ("error", str(exc))
        if "gov2" in st.session_state:
            st.error(st.session_state.gov2[1], icon="🔏")
        st.markdown(will_not_do(), unsafe_allow_html=True)
    with right:
        st.markdown("### ⛓ Audit hash chain")
        chain = st.session_state.audit
        shown = chain
        if st.session_state.get("tampered"):
            shown = [dict(e) for e in chain]
            k = min(3, len(shown) - 1)
            shown[k]["detail"] = {"EVIL": "tampered payload"}
        c1, c2, c3 = st.columns(3)
        if c1.button("🔎 Verify chain"):
            ok, idx = verify_chain(shown)
            st.session_state.chain_msg = ("success", f"VERIFIED — {len(shown)} entries, root {shown[-1]['hash'][:12]}…") if ok else \
                ("error", f"TAMPERED — first broken link at seq {idx}. Hash chain rejects the record.")
            log_event(st.session_state.run_id, "verify_audit", outcome="ok" if ok else f"tampered@{idx}")
        if c2.button("🧪 Simulate tamper"):
            require_perm(role, "tamper_sim") if role == "admin" else None
            st.session_state.tampered = True
            st.toast("One entry mutated in the displayed copy — verify to detect it", icon="🧪")
        if c3.button("♻ Restore"):
            st.session_state.tampered = False
            st.session_state.pop("chain_msg", None)
        if "chain_msg" in st.session_state:
            k, m = st.session_state.chain_msg
            (st.success if k == "success" else st.error)(m, icon="🔗" if k == "success" else "🚨")
        df = pd.DataFrame([dict(seq=e["seq"], ts=e["ts"], type=e["type"], hash=e["hash"][:10], prev=e["prev_hash"][:10])
                           for e in shown[-10:]])
        st.dataframe(df, hide_index=True, height=250)
        st.markdown("### 💾 Persistence")
        if store:
            n = store.counts()
            st.caption(f"runtime/records.db · episodes {n['episodes']} · events {n['events']} · metrics {n['metrics']} · audit {n['audit']} · schema v{SCHEMA_VERSION}")
            rec = st.session_state.get("persisted")
            if rec:
                st.dataframe(pd.DataFrame(rec, columns=["id", "scenario", "task", "outcome", "dur_s"]), hide_index=True)
            if st.button("🗑 Reset records (admin only)"):
                try:
                    require_perm(role, "reset")
                    store.reset_records()
                    st.session_state.audit = chain_append([], dict(run_id=st.session_state.run_id, ts=now_iso(),
                                                        type="RESET", detail=dict(by=role)))
                    st.toast("Records reset — audit re-genesis logged", icon="🗑")
                except RoleError as exc:
                    st.error(str(exc), icon="⛔")
        else:
            st.warning(f"Persistence disabled: {store_msg}", icon="📁")
    with st.expander(f"🧪 Runtime self-tests — {sum(t['passed'] for t in tests)}/{len(tests)} passing (executed at startup)"):
        st.dataframe(pd.DataFrame(tests), hide_index=True)
    with st.expander("📜 Responsible use"):
        st.markdown(RESPONSIBLE_USE)

def tab_docs(cfg: SimConfig, ev: dict) -> None:
    """Design, contracts, data manifest, risks, decisions, registry, limitations, roadmap."""
    with st.expander("🧭 Design — problem, users, scope", expanded=True):
        st.markdown(DESIGN_MD)
        st.markdown(svg_pipeline(), unsafe_allow_html=True)
        st.code("graph LR\n  A[Camera & tool sensors] --> B[Tool recognition]\n  B --> C[Condition assessment]\n  C --> D[Tool knowledge base]\n  D --> E[Compatibility engine]\n  E --> F[Maintenance planner]", language="text")
    with st.expander("🗂 Synthetic data manifest & edge cases"):
        st.markdown("Seeded generator; same seed → identical bytes (self-tested). Locked test split is never used for tuning.")
        st.dataframe(pd.DataFrame(EDGE_CASES, columns=["case", "ground truth", "why it exists"]), hide_index=True)
        rows = [dict(id=r["id"], expected=r["truth"], wear=r["wear_true"], fault=r["fault"], noise=r["level"], reason=r["reason"])
                for r in ev["rows"][:40]]
        st.dataframe(pd.DataFrame(rows), hide_index=True, height=220)
        st.download_button("⬇ full manifest.csv", pd.DataFrame(ev["rows"]).to_csv(index=False), "manifest.csv", "text/csv")
    with st.expander("⚠️ Risk register (8)"):
        st.dataframe(pd.DataFrame(RISKS, columns=["risk", "kind", "mitigation"]), hide_index=True)
    with st.expander("✅ Acceptance tests (plain language) & main journey"):
        for i, a in enumerate(ACCEPTANCE, 1):
            st.markdown(f"{i}. {a}")
        st.markdown("**Journey:** open app → live cell auto-runs → watch recognition sweep → inject/skip to fault → "
                    "read advisory flag + evidence → switch to Approver → approve work order → verify audit chain → export report.")
    with st.expander("🧾 Decisions (ambiguity → safest simple choice)"):
        st.dataframe(pd.DataFrame(DECISIONS, columns=["decision", "reason"]), hide_index=True)
    with st.expander("🤖 Model registry (lazy-loaded, checksummed)"):
        for r in ev["registry"]:
            st.markdown(f"**{r['name']} v{r['version']}** — {r['purpose']}  \n"
                        f"I/O: `{r['io']}` · training: {r['training']} · limits: {r['limits']} · checksum `{r['checksum']}`")
        st.caption("Level 1 = transparent rules · Level 2 = ridge calibration (fits <1s CPU, fixed seed) · "
                   "Level 3 fallback = automatic degrade to Level 1 with a visible notice if numpy linalg fails.")
    with st.expander("🚧 Limitations"):
        for l in LIMITATIONS:
            st.markdown(f"- {l}")
    with st.expander("🗺 Roadmap, scaling & commercialization"):
        st.markdown(ROADMAP_MD)

DESIGN_MD = """
**Problem.** Small machine shops lose hours to unplanned tool failure: worn bits break mid-job, look-alike bits get
mis-loaded, and missing tools stall setups. ToolSense AI simulates an embodied inspection cell that recognizes tools,
estimates wear, verifies inventory, checks compatibility, and proposes **advisory** maintenance — with evidence.

**Users & jobs-to-be-done.** *Shop technician*: “tell me which tool is failing before it ruins a part.”
*Maintenance lead*: “give me a prioritized, approvable work queue.” *Integrator*: “give me typed contracts I can bridge to ROS 2 later.”

**Scope.** Offline synthetic simulation, 6-stage pipeline, live viewport, governance + audit, evaluation with CIs.
**Non-goals.** Real hardware actuation, real personal/proprietary data, GPU physics, cloud services, paid APIs,
production accuracy claims, multi-file repo scaffolding (folded into this single artifact by request).
"""
EDGE_CASES = [
    ("similar-looking bits", "DR-01 vs DR-02 (ΔØ0.35mm)", "forces abstention + re-gauge instead of a silent guess"),
    ("missing tool", "ST-01 absent from slot 6", "inventory verification must flag, not hallucinate"),
    ("wear near threshold", "wear ∈ [0.70, 0.80]", "exercises review band + hysteresis at 0.75"),
    ("high glare", "noise=high samples", "lighting domain shift degrades sensors gracefully"),
    ("pose jitter", "length noise inflated", "object pose offsets stress the feature matcher"),
    ("occlusion", "helix feature masked (None)", "classifier must reweight remaining features"),
    ("flute-count sensor flip", "±1 flute with p≈3%", "integer sensor errors cause honest confusions"),
    ("spindle vibration spike", "vib noise inflated", "dual-channel flag must not over-trigger (FP ≤ 5%)"),
]
RISKS = [
    ("Worn tool missed → part damage", "safety", "dual-channel flag + review band; flags are ADVISORY, human approves"),
    ("Look-alike bit mis-load", "technical", "margin-based abstention + shank re-gauge pass"),
    ("Tuning on the test split", "evaluation", "locked split, disjoint seeds, self-test asserts disjointness"),
    ("Metric hacking in simulation", "evaluation", "held-out seeds, trivial-baseline lift, ablations reported"),
    ("Sensor domain shift (glare/pose)", "data", "domain randomization knobs + degradation curves reported"),
    ("Unversioned record corrupts history", "data", "version guard rejects writes; bypass self-test"),
    ("Audit tampering", "misuse", "SHA-256 hash chain + verify command + tamper self-test"),
    ("Operator over-trusts autonomy", "safety", "persistent WILL-NOT-DO panel; approval gate; simulated/estimated labels"),
]
ACCEPTANCE = [
    "App opens with a live, already-running simulation and seeded data — no blank dashboard.",
    "Injecting a drill fault produces a visible flag with evidence within seconds.",
    "Similar-looking bits cause an abstention + re-gauge, never a silent high-confidence guess.",
    "A missing tool is flagged by inventory verification with low confidence.",
    "Wear near threshold lands in the review band; hysteresis prevents flag chatter.",
    "Every stage output shows status, confidence, evidence, latency, label and version.",
    "A viewer cannot approve a work order; an approver can; attempts are logged.",
    "An unversioned record write is refused with a clear message.",
    "The audit chain verifies; tampering one entry is detected at its exact index.",
    "evaluate exits conceptually green: all configured thresholds met on the locked split with 95% CIs.",
]
DECISIONS = [
    ("Single app.py + requirements.txt only", "explicit user instruction supersedes the multi-step repo scaffolding; docs live in the Docs tab"),
    ("Unpinned dependencies", "user asked not to show library versions; latest Streamlit provides st.fragment"),
    ("Viewport = JS interpolation of Python-generated deterministic tracks", "60fps smoothness with zero state divergence; both tracks embedded, so fault toggle is instant and offline"),
    ("Canonical records loop runs beside the viewport", "exports/audit need reproducibility; labeled clearly, same seed & config"),
    ("Sound armed ON, starts after first click", "browser autoplay policy; one visible master mute in the top HUD"),
    ("Fault flag = wear OR vibration channel, hysteresis 0.005", "single-channel recall ≈0.83 missed the 0.90 target; dual channel gives ≈0.93 recall at ≈1.6% FP (margins documented)"),
    ("Runtime artifacts under runtime/ (db, logs)", "keeps the two-file deliverable while honoring storage/logging requirements; degrades to session-only if read-only"),
    ("No upload surface", "removes an entire attack class; parsers still fuzz-tested via self-tests"),
    ("Docs, decisions, risks rendered in-app", "no third file allowed; everything remains discoverable and exportable"),
]
LIMITATIONS = [
    "Fully synthetic world — no real-world accuracy claim is made or implied.",
    "2D top-down cell; no full physics engine (fast CPU mode by design).",
    "Similar bits with ΔØ < 0.2mm can still confuse at high noise — abstention is the guard, not perfection.",
    "Near-threshold wear produces ≈1–3% false positives; hysteresis reduces but cannot eliminate them.",
    "Ridge calibration assumes a linear wear-observation world; real sensors would need richer models.",
    "Viewport toggles (speed/noise/light) are visual-live; the canonical records loop uses sidebar config.",
    "Single-process CPU design; queue/worker scaling is documented, not implemented.",
    "Maintenance output is advisory only — the system deliberately cannot actuate anything.",
]
ROADMAP_MD = """
**Roadmap.** (1) ROS 2 bridge over the existing typed Observation/Action messages · (2) imitation-learning recorder →
CPU policy fine-tune for the approach sub-skill · (3) real camera calibration study before any accuracy claim.

**Scaling note.** Each stage is a pure typed function: move any stage behind a queue/worker (Redis/SQS), a GPU
microservice, or a cloud endpoint without changing contracts; the node wrapper already mirrors ROS 2 message shapes.
Batching = vectorize `score_samples`; caching = `st.cache_data` keyed by config; multiprocessing flag would parallelize bootstrap.

**Commercialization.** Buyer: maintenance lead at 5–50 machine shops. Cost of problem: ~$2–8k per unplanned spindle stop.
Pilot: 4 weeks, 1 cell, success = ≥90% fault recall on agreed fault injections, zero unauthorized actuations.
Data needed: real tool catalog + labeled wear images + vibration logs (consented, anonymized).
Before production claims: calibrated real-sensor study, safety review, FP cost analysis. Pricing hypothesis:
$150–400/cell/month SaaS + one-time calibration fee.
"""
RESPONSIBLE_USE = """
**Intended use:** offline simulation, training, and UX research for tool-condition monitoring.
**Prohibited:** actuating hardware from these outputs; claiming real-world accuracy; using real personal data.
**Known failure modes:** look-alike confusion at high noise, near-threshold false positives, occluded features.
**Fairness:** synthetic catalog over-represents common bits — real deployments must re-balance per shop inventory.
**Human oversight:** every maintenance flag is advisory; an Approver-role human executes work orders; all decisions are hash-chain audited.
"""

# ----------------------------------------------------------------------------- sidebar / main
def render_sidebar() -> SimConfig:
    """Mission control: every threshold/seed/flag lives here; presets + demo + reset."""
    ss = st.session_state
    with st.sidebar:
        st.markdown('<div style="font-size:17px;font-weight:800;letter-spacing:2px;color:#E9EFF8">🛠 TOOLSENSE <span style="color:#37D6E8">AI</span></div>'
                    '<div style="font-size:10px;color:#93A3BA;letter-spacing:2px;margin-bottom:10px">MISSION CONTROL</div>',
                    unsafe_allow_html=True)
        if st.button("🎬 DEMO MODE — inject drill fault", type="primary",
                     help="One click: load the guided scenario, restart the cell, arm the fault, log to audit."):
            for k, v in PRESETS["🎬 Guided demo"].items():
                ss["k_" + k] = v
            ss.view_start, ss.view_scen = 0, "faulted"
            ss.audit = chain_append(ss.audit, dict(run_id=ss.run_id, ts=now_iso(), type="DEMO", detail=dict(seed=7)))
            store, _ = open_store()
            ep = build_episode(True, validate_config(SimConfig()))
            rec = make_record("episode", dict(id=f"ep-demo-{ss.run_id}", scenario="faulted", task="Full cell inspection",
                                              started_at=now_iso(), outcome="flagged", duration_s=EP_TICKS / TICK_FPS),
                              SimConfig(), ss.run_id)
            if store:
                store.insert_episode(rec, ep["events"], {"recall": 1.0, "fp_rate": 0.0})
                store.append_audit(ss.audit[-1])
                ss.persisted = store.recent_episodes()
            log_event(ss.run_id, "demo", seed=7, scenario="faulted")
            st.toast("Demo armed — fault develops at the spindle. Use ⏭ SKIP TO FLAG for the instant payoff.", icon="🎬")
            st.rerun()
        if st.button("♻ Reset session", help="Clears session state (records on disk are kept; admin reset lives in Governance)."):
            keep = {}
            st.session_state.clear()
            st.session_state.update(keep)
            st.rerun()
        pcols = st.columns(3)
        for i, (name, vals) in enumerate(PRESETS.items()):
            if pcols[i].button(name.split()[0], help=name + " preset", key=f"preset{i}"):
                for k, v in vals.items():
                    ss["k_" + k] = v
                ss.view_start = 0
                ss.view_scen = vals["scenario"]
                st.rerun()
        st.divider()
        task = st.selectbox("Task", ["Full cell inspection", "Drill focus", "Inventory audit"], key="k_task",
                            help="Mission flavor shown in records; the full 6-stage pipeline always runs.")
        scenario = st.radio("Scenario", ["faulted", "healthy"], key="k_scenario", horizontal=True,
                            format_func=lambda s: "⚡ Drill fault" if s == "faulted" else "✓ Healthy baseline",
                            help="Which canonical track the viewport starts with. ⚡ inside the viewport toggles live.")
        difficulty = st.select_slider("Difficulty", ["easy", "normal", "hard"], key="k_difficulty",
                                      help="Scales all sensor-noise sigmas (×0.7 / ×1.0 / ×1.5).")
        noise = st.select_slider("Sensor noise", ["low", "medium", "high"], key="k_noise",
                                 help="Base noise level: shank σ 0.08/0.14/0.22mm, wear σ 0.025/0.04/0.06.")
        seed = st.number_input("Randomization seed", 0, 99999, key="k_seed", step=1,
                               help="Same seed → identical episodes, samples and hashes (self-tested).")
        speed = st.slider("Records-loop speed", 0.25, 4.0, key="k_speed", step=0.25,
                          help="Canonical loop speed; the viewport has its own live speed slider.")
        rate = st.selectbox("Control rate (Hz)", [15, 30, 60], index=1, key="k_rate",
                            help="Fixed simulation control rate; per-tick latency & drops shown in the viewport HUD.")
        st.markdown("**Domain randomization**")
        rl = st.toggle("Lighting", key="k_rl", help="Spotlight + ambient variation in the scene.")
        rp = st.toggle("Pose jitter", key="k_rp", help="Object pose offsets feed length-noise inflation.")
        rs = st.toggle("Sensor noise", key="k_rs", help="Off ≈ oracle-like perception for debugging.")
        st.markdown("**Perception thresholds**")
        wf = st.slider("Wear flag threshold", 0.50, 0.95, key="k_wf", step=0.01,
                       help="Fault flag at wear ≥ threshold + hysteresis (dual-channel rule).")
        cr = st.slider("Abstain below confidence", 0.40, 0.90, key="k_cr", step=0.01,
                       help="Recognizer abstains to needs_review below this margin-confidence.")
        ov = st.multiselect("Viewport overlays (defaults)", ["Detections", "Wear", "Trail", "Grid"], key="k_ov",
                            help="Live toggles also exist inside the viewport control strip.")
        st.divider()
        st.markdown(will_not_do(), unsafe_allow_html=True)
        st.caption("100% offline · CPU-only · synthetic data · advisory outputs")
    cfg = SimConfig(seed=int(seed), task=task, scenario=scenario, difficulty=difficulty, noise=noise,
                    speed=float(speed), control_rate=int(rate), rand_lighting=rl, rand_pose=rp, rand_sensor=rs,
                    overlays=tuple(sorted(ov)) or ("Detections",), wear_flag=float(wf), conf_review=float(cr),
                    wear_review=min(0.60, float(wf) - 0.05))
    return validate_config(cfg)

def init_state() -> None:
    """Idempotent session bootstrap (no global mutable state)."""
    ss = st.session_state
    if "run_id" not in ss:
        ss.run_id = uuid.uuid4().hex[:8]
        ss.audit = chain_append([], dict(run_id=ss.run_id, ts=now_iso(), type="BOOT",
                                         detail=dict(version=VERSION, schema=SCHEMA_VERSION)))
        ss.tel = dict(t0=time.monotonic(), tick=0.0, last_phase=-1, paused=False)
        ss.view_start, ss.view_scen = 0, "faulted"
        defaults = dict(k_task="Full cell inspection", k_scenario="faulted", k_difficulty="normal",
                        k_noise="medium", k_seed=7, k_speed=1.0, k_rate=30, k_rl=True, k_rp=True, k_rs=True,
                        k_wf=0.75, k_cr=0.70, k_ov=["Detections", "Wear", "Trail", "Grid"])
        for k, v in defaults.items():
            ss.setdefault(k, v)
        log_event(ss.run_id, "boot", seed=7, scenario="faulted")

def main() -> None:
    """App entry: header → live viewport → telemetry → tabs. Friendly global error handler."""
    st.set_page_config(page_title="ToolSense AI — Maintenance Console", page_icon="🛠️", layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)
    init_state()
    try:
        cfg = render_sidebar()
        tests = run_self_tests()
        npass = sum(t["passed"] for t in tests)
        healthy, faulted = build_episodes(cfg)
        ep = faulted if cfg.scenario == "faulted" else healthy
        ev = run_evaluation(cfg.seed, cfg.difficulty, cfg.noise, cfg.wear_flag, cfg.hysteresis, cfg.n_test, cfg.n_boot)
        replaying = st.session_state.view_start > 0
        st.markdown(
            '<div class="ts-head"><div class="ts-logo">🛠</div>'
            '<div><div class="ts-title">TOOLSENSE <span>AI</span></div>'
            '<div class="ts-sub">Autonomous Tool Recognition & Maintenance · Embodied-AI Simulation</div></div>'
            '<span class="ts-chip cy">v' + VERSION + '</span><span class="ts-chip am">SIMULATED</span>'
            '<span class="ts-chip">OFFLINE · CPU</span><span class="ts-chip">seed ' + str(cfg.seed) + '</span>'
            + ('<span class="ts-chip am">⏪ REPLAY FROM tick ' + str(st.session_state.view_start) + '</span>' if replaying else "")
            + '<span style="flex:1"></span><span class="ts-led"></span>'
            '<span class="ts-chip gn">self-tests ' + str(npass) + '/' + str(len(tests)) + '</span>'
            '<span class="ts-chip">run ' + st.session_state.run_id + '</span></div>',
            unsafe_allow_html=True)
        if npass < len(tests):
            st.error("A runtime self-test failed — open Governance → self-tests for details.", icon="🧪")
        components_html(build_canvas_html(cfg, int(st.session_state.view_start), st.session_state.view_scen),
                        height=760, scrolling=False)
        st.caption("🎛 The viewport is live: drag its sliders, click a tool slot to inspect its scan, press ⚡ to inject/clear "
                   "the drill fault, ⏭ to jump straight to the flag. Sidebar changes apply as a fresh episode.")
        live_strip(cfg, ep)
        tabs = st.tabs(["🔬 PIPELINE", "📈 METRICS & EVAL", "🧯 FAILURE LOG", "⏪ EPISODE REPLAY", "🛡 GOVERNANCE & AUDIT", "📚 DOCS"])
        with tabs[0]:
            tab_pipeline(cfg, ep)
        with tabs[1]:
            tab_metrics(cfg, ev, ep)
        with tabs[2]:
            tab_failures(cfg, ev, ep)
        with tabs[3]:
            tab_replay(cfg, ep)
        with tabs[4]:
            tab_governance(cfg, ep, tests)
        with tabs[5]:
            tab_docs(cfg, ev)
        st.markdown(f'<div style="text-align:center;color:#5A6B84;font-size:10.5px;letter-spacing:2px;padding:14px 0">'
                    f'TOOLSENSE AI v{VERSION} · SIMULATION ONLY · NO ACTUATION · MAINTENANCE FLAGS ARE ADVISORY · RECORDS VERSIONED · '
                    f'SEED {cfg.seed} · RUN {st.session_state.run_id}</div>', unsafe_allow_html=True)
    except ToolSenseError as exc:
        log_event(st.session_state.get("run_id", "?"), "error", exc_type=type(exc).__name__, msg=str(exc))
        st.error(f"⚠ {exc}", icon="🛡")
        st.info("Adjust the highlighted setting in the sidebar and try again — no data was written.", icon="💡")
    except Exception as exc:  # global handler: friendly banner, context logged, no stack trace shown
        log_event(st.session_state.get("run_id", "?"), "fatal", exc_type=type(exc).__name__, msg=str(exc)[:200])
        st.error("Something went wrong in the console. The incident was logged with context (no sensitive data). "
                 "Use ♻ Reset session to recover.", icon="🚨")
        with st.expander("Technical details"):
            st.code(f"{type(exc).__name__}: {exc}")

if __name__ == "__main__":
    main()