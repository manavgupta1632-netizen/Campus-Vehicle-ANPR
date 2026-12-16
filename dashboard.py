"""
Professional Streamlit dashboard for the Smart University Vehicle Monitoring System.

Provides 8 operational views backed by live SQLite records:
1. Overview Dashboard
2. Live / Video Monitor
3. Vehicle Search
4. Vehicle Event History
5. Manual Review Queue
6. System Settings
7. Campus Analytics
8. Administration
"""

from __future__ import annotations

from html import escape
import sqlite3
import shutil
import tempfile
import threading
import time
from dataclasses import dataclass, field, replace
from datetime import date, datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import altair as alt
import pandas as pd
import streamlit as st


import config
import access
import maintenance
import database
import visits
from detector import get_model_status, load_detector
from ocr import get_ocr_reader
from utils import get_logger, get_process_memory_mb, normalize_plate_text, review_candidates
from video_processor import CrossingLine, VideoInputError, VideoPipeline

logger = get_logger("dashboard")


def _inject_custom_css() -> None:
    """Apply clean campus-security dashboard styling over Streamlit components."""
    st.markdown(
        """
        <style>
        .stMainBlockContainer {max-width:1500px;padding-top:4.5rem;padding-bottom:3rem}
        [data-testid="stSidebar"] [role="radiogroup"] {gap:5px}
        [data-testid="stSidebar"] [role="radiogroup"] label {
            padding:9px 12px;border-radius:9px;width:100%;margin:0;color:#c4d7df}
        [data-testid="stSidebar"] [role="radiogroup"] label:hover {background:#1b4054}
        [data-testid="stSidebar"] label:has(input:checked) {
            background:#204b58;color:white;box-shadow:inset 3px 0 #59dfbf}
        .brand {display:flex;align-items:center;gap:12px;margin-bottom:22px}
        .brand b {font-size:20px;letter-spacing:-.6px}
        .brand small,.eyebrow {display:block;font-size:11px;letter-spacing:1.6px;font-weight:700}
        .brand small {color:#9abac8}
        .eyebrow {color:#08786f}
        .page-title {font-size:clamp(26px,3vw,37px);font-weight:750;letter-spacing:-1.2px;
                     line-height:1.25;margin:6px 0}
        .metric-card,[data-testid="stMetric"],[data-testid="stVerticalBlockBorderWrapper"] {
            background:white;border:1px solid #dce6ec;border-radius:15px;
            box-shadow:0 3px 9px #102b3d05}
        .metric-card,[data-testid="stMetric"] {padding:15px 17px}
        .metric-label {font-size:13px;font-weight:600;color:#536b7c;line-height:1.35}
        .metric-value {overflow-wrap:anywhere;font-size:clamp(20px,2.3vw,30px);font-weight:730;letter-spacing:-1px;font-variant-numeric:tabular-nums}
        .gate {display:flex;justify-content:space-between;align-items:center;padding:12px 0;
               border-bottom:1px solid #e8eef2;font-size:13px;gap:6px;overflow-wrap:anywhere}
        .gate span {background:#e0f5ef;color:#046454;padding:3px 9px;border-radius:20px;font-weight:650}
        .gate .exit {background:#e7edff;color:#3856ad}
        [data-testid="stDataFrame"] {border-radius:12px;overflow:hidden}
        @media(max-width:700px){.stMainBlockContainer{padding-inline:1rem}
          .metric-card{display:flex;align-items:center;justify-content:space-between;padding:9px 14px}}
        [data-testid="stForm"],[data-testid="stFileUploaderDropzone"] {
            background:white;border:1px solid #dce6ec;border-radius:14px}
        [data-testid="stFileUploaderDropzone"] {border:1px dashed #81aba8;padding:24px}
        .stMainBlockContainer:has(.login-brand) {max-width:560px;padding:clamp(5rem,14vh,11rem) 24px 3rem}
        .login-brand {display:flex;align-items:center;gap:14px;margin-bottom:6px}
        .login-brand b {font-size:30px;letter-spacing:-1px;line-height:1.3}
        .login-brand small {display:block;color:#08786f;font-weight:700;letter-spacing:1.8px}
        .gate-mark {display:grid;place-items:center;background:#59dfbf;color:#102b3d;
                    height:48px;width:48px;border-radius:14px;flex-shrink:0}
        .gate-mark::before {content:"";width:26px;height:21px;border:3px solid;
            border-radius:5px;background:linear-gradient(currentColor,currentColor) center/60% 3px no-repeat}
        .stMainBlockContainer:has(.login-brand) [data-testid="stForm"] {
            padding:clamp(18px,3vw,30px);box-shadow:0 12px 36px #153c5010}
        .stMainBlockContainer [data-testid="stCaptionContainer"] p {color:#536b7c}
        .stMainBlockContainer [data-testid="stVerticalBlock"][class*="st-emotion-cache-"][style*="border: 1px"] {
            background:white;border-radius:14px}
        .stats-strip {display:grid;grid-auto-columns:1fr;grid-auto-flow:column;gap:12px;margin:4px 0 14px}
        .stats-strip .metric-card {min-width:0}
        @media(max-width:1050px) {
            .stats-strip {grid-auto-flow:row;grid-template-columns:repeat(2,minmax(0,1fr));gap:8px}
            .stats-strip .metric-card {display:block;padding:12px 14px}
            .stats-strip .metric-card:last-child:nth-child(odd) {grid-column:1/-1;display:flex;
                align-items:center;justify-content:space-between}
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _metric_card(label: str, value: Any, accent_hex: str = "#2563eb") -> None:
    st.markdown(
        f"""
        <div class="metric-card" >
            <div class="metric-label">{label}</div>
            <div class="metric-value" style="color:{accent_hex}">{value}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _split_iso_date_time(iso_str: str) -> tuple[str, str]:
    """Extract clean local date and time strings from an ISO 8601 timestamp."""
    if not iso_str:
        return ("", "")
    try:
        dt = datetime.fromisoformat(iso_str)
        return dt.strftime("%Y-%m-%d"), dt.strftime("%H:%M:%S")
    except ValueError:
        parts = iso_str.split("T", 1)
        return (parts[0], parts[1][:8] if len(parts) > 1 else "")


def _events_to_dataframe(events: List[Dict[str, Any]]) -> pd.DataFrame:
    """Convert raw SQLite event dicts into a clean DataFrame for tables."""
    if not events:
        return pd.DataFrame()
    rows = []
    for ev in events:
        d_str, t_str = _split_iso_date_time(ev.get("event_time", ""))
        rows.append(
            {
                "Event ID": ev["event_id"],
                "Plate Number": ev["plate_number"],
                "Event Type": ev["event_type"],
                "Date": d_str,
                "Time": t_str,
                "Camera ID": ev["camera_id"],
                "YOLO Conf": round(float(ev["detection_confidence"]), 3)
                if ev.get("detection_confidence") is not None
                else None,
                "OCR Conf": round(float(ev["ocr_confidence"]), 3)
                if ev.get("ocr_confidence") is not None
                else None,
                "Review Status": ev["review_status"],
                "Raw OCR": ev.get("raw_ocr_text") or "",
            }
        )
    return pd.DataFrame(rows)


@st.cache_resource(show_spinner=False)
def get_shared_detector(model_path_str: str) -> Any:
    """Load and cache the plate-specific YOLO model once per model path across sessions."""
    return load_detector(model_path_str)


@st.cache_resource(show_spinner=False)
def get_shared_ocr_reader() -> Any:
    """Load and cache a single shared EasyOCR reader across all Streamlit sessions."""
    return get_ocr_reader()


def _get_cached_detector(model_path_str: str) -> Any:
    """Delegate detector retrieval to the shared Streamlit resource cache."""
    return get_shared_detector(model_path_str)


def _get_cached_ocr() -> Any:
    """Delegate EasyOCR retrieval to the shared Streamlit resource cache."""
    return get_shared_ocr_reader()


def save_uploaded_file_safely(
    uploaded_file: Any,
    allowed_extensions: Sequence[str],
    max_size_mb: int = config.MAX_UPLOAD_MB,
) -> Path:
    """
    Validate an uploaded Streamlit file (extension, non-empty, size limit) and stream
    it to a temporary file in 1 MB chunks without duplicating large buffers in memory.
    """
    if uploaded_file is None:
        raise VideoInputError("No file was uploaded.")

    file_name = str(getattr(uploaded_file, "name", "") or "")
    suffix = Path(file_name).suffix.lower()
    allowed = tuple(ext.lower() for ext in allowed_extensions)
    if suffix not in allowed:
        raise VideoInputError(
            f"Unsupported file format '{suffix or 'unknown'}'. Allowed: {', '.join(allowed)}"
        )

    file_size = getattr(uploaded_file, "size", None)
    if file_size is None:
        try:
            uploaded_file.seek(0, 2)
            file_size = uploaded_file.tell()
            uploaded_file.seek(0)
        except Exception:
            file_size = 0

    if int(file_size) <= 0:
        raise VideoInputError(f"Uploaded file '{file_name}' is empty (0 bytes).")

    max_bytes = max(1, int(max_size_mb)) * 1024 * 1024
    if int(file_size) > max_bytes:
        size_mb = int(file_size) / (1024.0 * 1024.0)
        raise VideoInputError(
            f"Uploaded file '{file_name}' ({size_mb:.1f} MB) exceeds the configured {max_size_mb} MB limit."
        )

    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    tmp_path = Path(tmp.name)
    try:
        uploaded_file.seek(0)
        shutil.copyfileobj(uploaded_file, tmp, length=1024 * 1024)
        tmp.flush()
    except Exception as exc:
        tmp.close()
        tmp_path.unlink(missing_ok=True)
        raise VideoInputError(f"Failed to buffer uploaded file '{file_name}': {exc}") from exc
    finally:
        if not tmp.closed:
            tmp.close()

    return tmp_path


@dataclass
class VideoWorkerJob:
    """Manages a background video-processing thread with cooperative cancellation."""

    camera_id: str
    event_role: str
    display_interval: int = config.DISPLAY_UPDATE_INTERVAL
    temp_file_path: Optional[Path] = None
    recording_start: Optional[datetime] = None
    crossing_line: Optional[CrossingLine] = None
    saved_entries: int = 0
    saved_exits: int = 0
    stop_event: threading.Event = field(default_factory=threading.Event)
    lock: threading.Lock = field(default_factory=threading.Lock)
    thread: Optional[threading.Thread] = None
    status: str = "idle"  # idle | running | completed | stopped | error
    started_at: float = 0.0
    elapsed_s: float = 0.0
    current_frame_index: int = 0
    total_frames: Optional[int] = None
    analyzed_frames: int = 0
    plates_detected: int = 0
    saved_events: int = 0
    pending_reviews: int = 0
    fps: float = 0.0
    yolo_ms: float = 0.0
    ocr_ms: float = 0.0
    latest_frame_rgb: Optional[Any] = None
    latest_frame_caption: str = ""
    latest_observations: List[Dict[str, Any]] = field(default_factory=list)
    error_message: Optional[str] = None

    def is_running(self) -> bool:
        with self.lock:
            return self.status == "running" and self.thread is not None and self.thread.is_alive()

    def request_stop(self) -> None:
        self.stop_event.set()
        logger.info("Operator requested cancellation of active video job (camera=%s).", self.camera_id)

    def snapshot(self) -> Dict[str, Any]:
        with self.lock:
            return {
                "status": self.status,
                "camera_id": self.camera_id,
                "event_role": self.event_role,
                "elapsed_s": round(
                    (time.perf_counter() - self.started_at) if self.status == "running" else self.elapsed_s,
                    1,
                ),
                "current_frame_index": self.current_frame_index,
                "total_frames": self.total_frames,
                "analyzed_frames": self.analyzed_frames,
                "plates_detected": self.plates_detected,
                "saved_events": self.saved_events,
                "saved_entries": self.saved_entries,
                "saved_exits": self.saved_exits,
                "pending_reviews": self.pending_reviews,
                "fps": self.fps,
                "yolo_ms": self.yolo_ms,
                "ocr_ms": self.ocr_ms,
                "latest_frame_rgb": self.latest_frame_rgb,
                "latest_frame_caption": self.latest_frame_caption,
                "latest_observations": list(self.latest_observations),
                "error_message": self.error_message,
            }

    def start(
        self,
        pipeline: VideoPipeline,
        video_source: Any,
        frame_skip: int,
    ) -> None:
        """Launch video processing in a daemon worker thread."""
        with self.lock:
            if self.status != "idle":
                raise RuntimeError("This job has already started.")
            self.started_at = time.perf_counter()
            self.status = "running"

        def _worker() -> None:
            try:
                for result in pipeline.stream_video(
                    video_source,
                    camera_id=self.camera_id,
                    fallback_event_type=self.event_role,
                    frame_skip=frame_skip,
                    stop_event=self.stop_event,
                    recording_start=self.recording_start,
                ):
                    obs_count = result.detection_count
                    saved_here = sum(1 for o in result.observations if o.decision.action == "saved")
                    pending_here = sum(
                        1
                        for o in result.observations
                        if o.decision.action == "saved" and o.decision.review_status == "pending"
                    )

                    should_update_display = (
                        self.analyzed_frames == 0
                        or (result.total_frames and result.frame_index + frame_skip >= result.total_frames)
                        or ((self.analyzed_frames + 1) % max(1, self.display_interval) == 0)
                    )

                    rgb_snapshot = None
                    obs_snapshots: Optional[List[Dict[str, Any]]] = None
                    if should_update_display:
                        preview = result.annotated_frame
                        h, w = preview.shape[:2]
                        scale = min(960 / w, 540 / h)
                        if scale < 1:
                            preview = cv2.resize(preview, (max(1, round(w * scale)), max(1, round(h * scale))))
                        rgb_snapshot = cv2.cvtColor(preview, cv2.COLOR_BGR2RGB)
                        obs_snapshots = []
                        for o in result.observations:
                            orig_rgb = (
                                cv2.cvtColor(o.original_crop, cv2.COLOR_BGR2RGB)
                                if o.original_crop is not None
                                else None
                            )
                            prep_img = None
                            if o.preprocessed_crop is not None:
                                prep_img = (
                                    o.preprocessed_crop.copy()
                                    if len(o.preprocessed_crop.shape) == 2
                                    else cv2.cvtColor(o.preprocessed_crop, cv2.COLOR_BGR2RGB)
                                )
                            obs_snapshots.append(
                                {
                                    "normalized_text": o.normalized_text,
                                    "raw_text": o.raw_text,
                                    "yolo_conf": o.detection.detection_confidence,
                                    "ocr_conf": o.ocr_confidence,
                                    "event_type": o.decision.event_type,
                                    "camera_id": o.decision.camera_id,
                                    "review_status": o.decision.review_status,
                                    "reason": o.decision.reason,
                                    "orig_rgb": orig_rgb,
                                    "prep_img": prep_img,
                                }
                            )

                    with self.lock:
                        self.analyzed_frames += 1
                        self.current_frame_index = result.frame_index
                        if result.total_frames is not None:
                            self.total_frames = result.total_frames
                        self.plates_detected += obs_count
                        self.saved_events += saved_here
                        entries = sum(o.decision.action == "saved" and o.decision.event_type == "ENTRY"
                                      for o in result.observations)
                        self.saved_entries += entries
                        self.saved_exits += saved_here - entries
                        self.pending_reviews += pending_here
                        self.fps = result.fps
                        self.yolo_ms = result.yolo_ms
                        self.ocr_ms = result.ocr_ms
                        self.elapsed_s = time.perf_counter() - self.started_at
                        if rgb_snapshot is not None:
                            self.latest_frame_rgb = rgb_snapshot
                            self.latest_frame_caption = (
                                f"Frame #{result.frame_index} | {result.fps:.1f} FPS "
                                f"(YOLO {result.yolo_ms:.0f}ms, OCR {result.ocr_ms:.0f}ms)"
                            )
                        if obs_snapshots is not None:
                            self.latest_observations = obs_snapshots

                with self.lock:
                    self.elapsed_s = time.perf_counter() - self.started_at
                    self.status = "stopped" if self.stop_event.is_set() else "completed"
            except Exception as exc:
                logger.exception("Background video worker failed: %s", exc)
                with self.lock:
                    self.elapsed_s = time.perf_counter() - self.started_at
                    self.status = "error"
                    self.error_message = str(exc)
            finally:
                if self.temp_file_path is not None:
                    try:
                        self.temp_file_path.unlink(missing_ok=True)
                        logger.info("Cleaned up temporary uploaded video: %s", self.temp_file_path)
                    except OSError as cleanup_exc:
                        logger.warning(
                            "Could not delete temporary file %s: %s", self.temp_file_path, cleanup_exc
                        )
                    self.temp_file_path = None

        self.thread = threading.Thread(target=_worker, daemon=True, name="anpr-video-worker")
        self.thread.start()


def _navigate(page: str) -> None:
    st.session_state["navigation"] = page


def _stats_strip(cards):
    tiles = "".join(
        f'<div class="metric-card"><div class="metric-label">{escape(label)}</div>'
        f'<div class="metric-value" style="color:{color}">{escape(str(value))}</div></div>'
        for label, value, color in cards
    )
    st.html(f'<div class="stats-strip">{tiles}</div>')


def _traffic_chart(frame):
    """Group directions side by side so one count cannot cover the other."""
    label = frame.index.name
    data = frame.reset_index().melt(id_vars=label, var_name="Direction", value_name="Count")
    chart = alt.Chart(data).mark_bar(cornerRadiusTopLeft=2, cornerRadiusTopRight=2).encode(
        x=alt.X(f"{label}:N", sort=None, title=None, axis=alt.Axis(labelAngle=0, labelOverlap=True)),
        xOffset="Direction:N",
        y=alt.Y("Count:Q", title=None, axis=alt.Axis(tickMinStep=1)),
        color=alt.Color("Direction:N", scale=alt.Scale(domain=["Entries", "Exits"],
                        range=["#08786f", "#6782de"]), legend=alt.Legend(title=None, orient="bottom")),
        tooltip=[label, "Direction", "Count"],
    ).properties(height=190)
    st.altair_chart(chart, width="stretch")


def _render_overview_page(settings: config.RuntimeSettings, stats: dict) -> None:
    st.caption("All time · Traffic counts use confirmed readings only. Open entries have no later confirmed exit.")
    cards = [
        ("Entries", "total_entries", "#08786f"),
        ("Exits", "total_exits", "#4563c7"),
        ("Unique plates", "unique_plates", "#132d42"),
        ("Open entries", "unresolved_entries", "#132d42"),
        ("Awaiting review", "pending_reviews", "#a35b05"),
    ]
    _stats_strip([(label, stats[key], color) for label, key, color in cards])

    st.button("Explore campus analytics", on_click=_navigate, args=("Campus Analytics",), icon=":material/analytics:")
    traffic, queue = st.columns([2, 1])
    with traffic, st.container(border=True):
        st.markdown("#### Gate activity")
        if stats["confirmed_events"]:
            daily = pd.DataFrame(stats["daily_counts"]).rename(columns={
                "event_date": "Date", "entries": "Entries", "exits": "Exits"
            })
            daily["Date"] = pd.to_datetime(daily["Date"])
            history = daily.set_index("Date").asfreq("D", fill_value=0).tail(14)
            st.caption("Up to 14 days ending on the latest recorded date")
            history.index = history.index.strftime("%d %b")
            _traffic_chart(history[["Entries", "Exits"]])
        else:
            st.info("The chart will appear after the first confirmed passage.")
            st.button("Open monitor", icon=":material/videocam:", on_click=_navigate,
                      args=("Live / Video Monitor",))
    with queue, st.container(border=True):
        st.markdown("#### Review queue")
        st.write(f"**{stats['pending_reviews']}** pending · **{stats['rejected_events']}** rejected")
        st.button("Review readings", icon=":material/fact_check:", type="primary",
                  width="stretch", on_click=_navigate, args=("Manual Review Queue",))
        st.markdown("#### Configured gates")
        for camera, role in settings.camera_roles.items():
            st.html(f'<div class="gate">{escape(camera)}<span class="{role.lower()}">{role}</span></div>')

    with st.container(border=True):
        title, link = st.columns([3, 1])
        title.markdown("#### Recent readings")
        link.button("All events", icon=":material/arrow_forward:", on_click=_navigate,
                    args=("Vehicle Event History",), width="stretch")
        recent = database.get_recent_events(limit=8)
        if recent:
            columns = ["Plate Number", "Event Type", "Camera ID", "Date", "Time", "Review Status", "OCR Conf"]
            st.dataframe(_events_to_dataframe(recent)[columns], width="stretch", hide_index=True,
                         column_config={"OCR Conf": st.column_config.ProgressColumn(
                             "OCR confidence", min_value=0.0, max_value=1.0, format="percent")})
        else:
            st.caption("No readings yet. Upload an image or video in the monitor to begin.")


def _render_analytics_page() -> None:
    st.html('<div class="page-title">Campus analytics</div>')
    st.caption("Confirmed readings only · Local time · Estimated occupancy can include missed exits.")
    left, right = st.columns(2)
    period = left.radio("Report period", ["Daily", "Weekly"], horizontal=True)
    end = right.date_input("Through date", value=date.today(), max_value=date.today())
    if not end:
        return
    days = 7 if period == "Weekly" else 1
    cutoff = min(datetime.now(), datetime.combine(end, datetime.max.time()))
    report = visits.load_report(cutoff, days)
    active = report["active"]
    summary = pd.DataFrame(report["daily"])
    mean = report["mean_minutes"]
    st.caption(f"{summary.iloc[0]['Date']} through {cutoff:%Y-%m-%d %H:%M} · "
               "Estimates include entries before this period. Visits count on the exit date.")
    cards = [("Estimated on campus", len(active)), ("Open overnight", sum(r["Overnight"] for r in active)),
             ("Completed visits", len(report["completed"])), ("Mean stay", f"{mean:g} min" if mean is not None else "—")]
    _stats_strip([(label, value, "#08786f") for label, value in cards])
    with st.container(border=True):
        st.markdown("#### Traffic by hour")
        if report["peaks"]:
            st.caption(f"Busiest hour starts · {', '.join(report['peaks'])} · "
                       f"{report['peak_count']} movements per peak hour across the selected dates")
            _traffic_chart(pd.DataFrame(report["hourly"]).set_index("Hour"))
        else:
            st.info("No confirmed movements in this period.")
    tabs = st.tabs(["Open visits", "Completed visits", "Pairing issues", "Daily totals"])
    for tab, key in zip(tabs, ("active", "completed", "issues")):
        with tab:
            rows = report[key]
            if key == "active":
                if st.checkbox("Overnight only"):
                    rows = [r for r in rows if r["Overnight"]]
            if key == "issues":
                st.caption("Repeated entries restart the visit. Exits without an entry do not create a stay.")
            if rows:
                st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
            else:
                st.caption("No matching records.")
    with tabs[3]:
        st.dataframe(summary, hide_index=True, width="stretch")
    st.download_button(f"Download {period.lower()} report", visits.export_summary(report),
                       file_name=f"traffic_{period.lower()}_{end}.csv", mime="text/csv",
                       icon=":material/download:")
    st.caption("CSV contains daily totals and mean durations without plates or camera identifiers.")


def _render_observation_details(observations: List[Any], fps: float) -> None:
    """Display recognized plate text, confidence scores, crops, and event status."""
    st.caption(f"Processing speed: **{fps:.2f} FPS** | Plates detected in frame: **{len(observations)}**")
    if not observations:
        st.info("No license plates detected in the current frame.")
        return

    for idx, obs in enumerate(observations, start=1):
        with st.container(border=True):
            cols = st.columns([1.2, 1.2, 2.6])
            with cols[0]:
                if obs.original_crop is not None:
                    rgb_crop = cv2.cvtColor(obs.original_crop, cv2.COLOR_BGR2RGB)
                    st.image(rgb_crop, caption="Original Crop", width="stretch")
            with cols[1]:
                if obs.preprocessed_crop is not None:
                    if len(obs.preprocessed_crop.shape) == 2:
                        st.image(obs.preprocessed_crop, caption="Preprocessed", width="stretch")
                    else:
                        st.image(
                            cv2.cvtColor(obs.preprocessed_crop, cv2.COLOR_BGR2RGB),
                            caption="Preprocessed",
                            width="stretch",
                        )
            with cols[2]:
                plate_label = obs.normalized_text or "UNREADABLE"
                st.markdown(f"**Plate #{idx}: `{plate_label}`**")
                st.write(f"- **Raw OCR:** `{obs.raw_text or '(empty)'}`")
                st.write(
                    f"- **YOLO Confidence:** `{obs.detection.detection_confidence * 100:.1f}%` | "
                    f"**OCR Confidence:** `{obs.ocr_confidence * 100:.1f}%`"
                )
                st.write(
                    f"- **Event:** `{obs.decision.event_type}` from `{obs.decision.camera_id}` | "
                    f"**Status:** `{obs.decision.review_status}`"
                )
                st.caption(obs.decision.reason)
                if obs.suggestion:
                    st.caption(f"Unverified district re-read: {obs.suggestion}. Check against the image.")


def _render_job(job: VideoWorkerJob, polling: bool = False) -> None:
    data = job.snapshot()
    status = data["status"]
    if polling and status != "running":
        st.rerun()
    mode = job.event_role
    if job.crossing_line:
        mode = f"Entry {job.crossing_line.entry} · line at {job.crossing_line.percent}%"
    st.markdown(f"#### {job.camera_id} · {mode} · {status.capitalize()}")
    st.caption(f"Saved readings including pending · {data['saved_entries']} entry · {data['saved_exits']} exit")
    if status == "completed" and not data["plates_detected"]:
        st.warning("No plates detected. Try a closer view or increase the detector size.")
    elif status == "completed" and job.crossing_line and not data["saved_events"]:
        st.info("No new crossing saved. Check that plates stay visible on both sides of the line.")
    memory = get_process_memory_mb()
    if memory is not None:
        st.caption(f"Process memory {memory:.0f} MB · Timings show the latest analyzed frame")
    if status == "running":
        st.button("Stop Processing", on_click=job.request_stop, disabled=job.stop_event.is_set())
        if job.stop_event.is_set():
            st.caption("Stopping after the current frame...")
    elif status == "error":
        st.error(data["error_message"])

    total = data["total_frames"]
    if total:
        fraction = min(1.0, data["current_frame_index"] / total)
        st.progress(1.0 if status == "completed" else fraction, text=f"Source frame {data['current_frame_index'] + 1} of {total}")
    for row in (
        [("Average FPS", round(data["analyzed_frames"] / max(0.1, data["elapsed_s"]), 1)), ("YOLO (ms)", round(data["yolo_ms"])),
         ("OCR (ms)", round(data["ocr_ms"])), ("Elapsed (s)", data["elapsed_s"])],
        [("Analyzed", data["analyzed_frames"]), ("Detections", data["plates_detected"]),
         ("Events saved", data["saved_events"]), ("Pending review", data["pending_reviews"])],
    ):
        for column, (label, value) in zip(st.columns(4), row):
            column.metric(label, value)
    if status == "completed" and data["pending_reviews"]:
        st.button("Review pending readings", on_click=_navigate, args=("Manual Review Queue",))
    if data["latest_frame_rgb"] is not None:
        st.image(data["latest_frame_rgb"], caption=data["latest_frame_caption"])
    for obs in data["latest_observations"]:
        st.write(f"{obs['normalized_text']} / OCR {obs['ocr_conf']:.0%} / {obs['reason']}")
        for col, key in zip(st.columns(2), ("orig_rgb", "prep_img")):
            if obs[key] is not None:
                col.image(obs[key])


@st.fragment(run_every=0.5)
def _poll_job(job: VideoWorkerJob) -> None:
    if not access.valid(st.session_state.get("identity")):
        _sign_out()
        st.rerun()
    _render_job(job, polling=True)


def _render_live_monitor_page(settings: config.RuntimeSettings) -> None:
    st.subheader("Vehicle monitor")
    st.caption("Use a fixed role for dedicated gates or a crossing line for shared lanes.")

    model_info = get_model_status(settings.resolved_model_path())
    if not model_info["exists"]:
        st.error(
            f"License-plate YOLO model weights not found at `{model_info['model_path']}`.\n\n"
            "This system requires a plate-specific YOLO model and will **not** substitute a general car detector. "
            "Follow `models/README.md` to download a compatible license-plate model "
            "(e.g., `Koushim/yolov8-license-plate-detection`) and place it at `models/license_plate_detector.pt`."
        )

    st.caption(f"English OCR · {settings.plate_validation_mode.title()} format checks. "
               "English OCR can miss characters in other writing systems.")
    review_only = st.checkbox("Require manual review for every reading", key="review_only",
                              help="Recommended for unfamiliar plates or unverified footage.")
    col_cfg1, col_cfg2, col_cfg3 = st.columns(3)
    with col_cfg1:
        input_mode = st.selectbox(
            "Input Source Mode",
            ["Upload Image", "Upload Video", "Sample Video", "Webcam (Optional)"],
        )
    with col_cfg2:
        camera_options = list(settings.camera_roles.keys())
        selected_camera = st.selectbox("Camera / Gate Source ID", camera_options)
    crossing = None
    with col_cfg3:
        auto = input_mode != "Upload Image" and st.toggle("Count line crossings only")
        configured_role = settings.camera_roles.get(selected_camera, "ENTRY")
        role_override = st.selectbox(
            "Assigned Event Role",
            ["ENTRY", "EXIT"],
            index=0 if configured_role == "ENTRY" else 1, disabled=auto,
        )
    if auto:
        direction, position = st.columns(2)
        entry = direction.selectbox("Motion into campus", ["down", "up", "right", "left"])
        edge = "top" if entry in ("up", "down") else "left"
        percent = position.slider(f"Line from {edge} (%)", 5, 95, 75)
        crossing = CrossingLine(entry, percent)
        st.caption("Only tracked crossings are saved. Reverse motion counts as exit. "
                   "Use a fixed camera and choose a line with visible plates on both sides.")
    image_size = st.select_slider("Detector size (pixels)",
                                  options=sorted({480, 640, 960, 1280, settings.yolo_image_size}),
                                  value=settings.yolo_image_size,
                                  help="Larger sizes help with distant plates but increase processing time.")

    frame_skip = st.slider(
        "Frame Skipping (process every Nth frame in video/webcam)",
        min_value=1,
        max_value=30,
        value=int(settings.frame_skip),
    ) if input_mode != "Upload Image" else settings.frame_skip

    uploaded_image = None
    uploaded_video = None
    selected_sample_video: Optional[Path] = None
    webcam_index = 0

    if input_mode == "Upload Image":
        uploaded_image = st.file_uploader(
            "Upload vehicle image (JPG, JPEG, PNG)",
            max_upload_size=settings.max_upload_mb,
            type=["jpg", "jpeg", "png"],
        )
    elif input_mode == "Upload Video":
        uploaded_video = st.file_uploader(
            "Upload recorded vehicle video (MP4)",
            max_upload_size=settings.max_upload_mb,
            type=["mp4"],
        )


    elif input_mode == "Sample Video":
        sample_files = sorted(config.SAMPLE_VIDEOS_DIRECTORY.glob("*.mp4"))
        if not sample_files:
            st.warning(
                f"No `.mp4` files found in `{config.SAMPLE_VIDEOS_DIRECTORY}`. "
                "Place an authorized sample MP4 video there or use **Upload Video**."
            )
        else:
            selected_name = st.selectbox("Select Sample Video", [f.name for f in sample_files])
            selected_sample_video = config.SAMPLE_VIDEOS_DIRECTORY / selected_name


    else:
        webcam_index = int(st.number_input("Webcam Device Index", min_value=0, max_value=5, value=0))
        st.caption("Webcam capture is optional and only starts when you click Start Processing.")

    recording_start = None
    if input_mode in ("Upload Video", "Sample Video"):
        if st.checkbox("Use recording start time", help="Enter the local time at the beginning of the video."):
            recording_start = st.datetime_input("Recording started", step=60)
        else:
            st.caption("Event times use processing time. Video offsets are included in review notes.")
    job = st.session_state.get("video_job")
    running = job is not None and job.snapshot()["status"] == "running"
    start = st.button("Start Processing", type="primary", disabled=running)
    if running:
        _poll_job(job)
        return
    if not start:
        if job:
            _render_job(job)
        return

    st.session_state.pop("video_job", None)
    tmp_path = None
    try:
        if input_mode == "Upload Image":
            tmp_path = save_uploaded_file_safely(uploaded_image, config.SUPPORTED_IMAGE_EXTENSIONS, settings.max_upload_mb)
        elif input_mode == "Upload Video":
            tmp_path = save_uploaded_file_safely(uploaded_video, config.SUPPORTED_VIDEO_EXTENSIONS, settings.max_upload_mb)
        elif input_mode == "Sample Video" and selected_sample_video is None:
            return

        run_settings = config.RuntimeSettings(**vars(settings))
        run_settings.camera_roles = {**settings.camera_roles, selected_camera: role_override}
        run_settings.frame_skip = frame_skip
        run_settings.yolo_image_size = image_size
        with st.spinner("Preparing detector and OCR..."):
            pipeline = VideoPipeline(
                settings=run_settings,
                crossing_line=crossing,
                detector=_get_cached_detector(str(settings.resolved_model_path())),
                ocr_reader=_get_cached_ocr(),
            )
        pipeline.event_processor.require_manual_review_for_all = review_only
        if input_mode == "Upload Image":
            result = pipeline.process_image_file(tmp_path, camera_id=selected_camera, fallback_event_type=role_override)
            st.image(result.annotated_frame, channels="BGR", caption="Annotated Detection Result")
            _render_observation_details(result.observations, fps=result.fps)
            return

        job = VideoWorkerJob(selected_camera, role_override, settings.display_update_interval, tmp_path, recording_start, crossing)
        job.start(pipeline, tmp_path or selected_sample_video or webcam_index, frame_skip)
        tmp_path = None  # Worker owns the upload until capture is released.
        st.session_state["video_job"] = job
        st.rerun()
    except Exception as exc:
        logger.exception("Monitor processing failed")
        st.error(str(exc))
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)


def _render_vehicle_search_page() -> None:
    st.subheader("Vehicle Registration Search")
    query = st.text_input(
        "Enter Vehicle Registration Number",
        placeholder="e.g., OD02AB1234",
    )

    if not query.strip():
        st.info("Enter a vehicle registration number above to view its summary and entry/exit timeline.")
        return

    normalized = normalize_plate_text(query)
    result = database.search_vehicle(normalized)

    if result is None:
        st.warning(f"No records found for registration number `{normalized or query.strip()}`.")
        return

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        _metric_card("Normalized Plate", result["plate_number"], "#2563eb")
    with c2:
        _metric_card("Total Events", result["total_events"], "#0284c7")
    with c3:
        first_d, first_t = _split_iso_date_time(result["first_observation"] or "")
        _metric_card("First Observation", f"{first_d} {first_t}".strip() or "N/A", "#16a34a")
    with c4:
        last_d, last_t = _split_iso_date_time(result["last_observation"] or "")
        _metric_card("Most Recent", f"{last_d} {last_t}".strip() or "N/A", "#7c3aed")

    st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)
    st.info(f"**Current Record Status:** {result['campus_status']}")

    visits = []
    arrived = None
    for event in reversed(result["events"]):
        if event["review_status"] != "confirmed":
            continue
        when = datetime.fromisoformat(event["event_time"]).astimezone()
        if event["event_type"] == "ENTRY":
            arrived = when
        elif arrived is not None:
            visits.append({"Entry": arrived.strftime("%d %b %Y %H:%M:%S"),
                           "Exit": when.strftime("%d %b %Y %H:%M:%S"),
                           "Duration": str(when - arrived)})
            arrived = None
    if visits:
        st.markdown("#### Completed visits")
        st.caption("Each confirmed exit is paired with the latest unmatched confirmed entry.")
        st.dataframe(pd.DataFrame(visits[::-1]), hide_index=True, width="stretch")
    st.markdown("#### All readings")
    df_history = _events_to_dataframe(result["events"])
    st.dataframe(df_history, width="stretch", hide_index=True)


def _render_event_history_page(settings: config.RuntimeSettings) -> None:
    st.subheader("Vehicle Event History & Export")

    all_existing = database.get_event_statistics()["camera_counts"]
    known_cameras = sorted({ev["camera_id"] for ev in all_existing} | set(settings.camera_roles.keys()))

    f1, f2, f3 = st.columns(3)
    with f1:
        use_date_filter = st.checkbox("Filter by Date Range", value=False)
        start_d = st.date_input("Start Date", value=date.today()) if use_date_filter else None
        end_d = st.date_input("End Date", value=date.today()) if use_date_filter else None
    with f2:
        plate_filter = st.text_input("Plate Contains", placeholder="e.g., OD02")
        event_filter = st.selectbox("Event Type", ["ALL", "ENTRY", "EXIT"])
    with f3:
        camera_filter = st.selectbox("Camera / Source", ["ALL"] + known_cameras)
        status_filter = st.selectbox("Review Status", ["ALL", "confirmed", "pending", "rejected"])

    if start_d and end_d and start_d > end_d:
        st.error("Choose an end date on or after the start date.")
        return
    filtered = database.get_all_events(
        start_date=start_d.isoformat() if start_d else None,
        end_date=end_d.isoformat() if end_d else None,
        plate_query=plate_filter or None,
        event_type=None if event_filter == "ALL" else event_filter,
        camera_id=None if camera_filter == "ALL" else camera_filter,
        review_status=None if status_filter == "ALL" else status_filter,
    )

    st.caption(f"Showing **{len(filtered)}** matching event records.")
    if not filtered:
        st.info("No vehicle events match the selected filters.")
        return

    pages = (len(filtered) + 49) // 50
    page = st.number_input("History page", 1, pages, 1) if pages > 1 else 1
    df = _events_to_dataframe(filtered[(page - 1) * 50:page * 50])
    st.dataframe(df, width="stretch", hide_index=True)

    if not access.valid(st.session_state.get("identity"), admin=True):
        return
    csv_data = database.export_events(
        start_date=start_d.isoformat() if start_d else None,
        end_date=end_d.isoformat() if end_d else None,
        plate_query=plate_filter or None,
        event_type=None if event_filter == "ALL" else event_filter,
        camera_id=None if camera_filter == "ALL" else camera_filter,
        review_status=None if status_filter == "ALL" else status_filter,
    )
    st.download_button(
        label="Export Filtered Records as CSV",
        data=csv_data,
        file_name=f"vehicle_events_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
        mime="text/csv",
        type="primary",
    )


def _render_manual_review_page(reviewer: str, mode: str) -> None:
    st.subheader("Manual Review Queue")
    st.caption(
        "Uncertain OCR readings and format mismatches are held here so an authorized operator "
        "can verify, correct, or reject them before relying on the record."
    )

    pending = database.get_pending_reviews()
    if not pending:
        st.success("All caught up! There are no pending vehicle readings awaiting manual review.")
    else:
        st.warning(f"**{len(pending)}** reading(s) awaiting operator verification.")
        pages = (len(pending) + 9) // 10
        page = st.number_input("Review page", 1, pages, 1) if pages > 1 else 1
        for ev in pending[(page - 1) * 10:page * 10]:
            eid = ev["event_id"]
            with st.container(border=True):
                col_img, col_info, col_act = st.columns([1.2, 2.0, 1.8])
                with col_img:
                    ev_path_raw = ev.get("evidence_path")
                    if ev_path_raw:
                        candidate = Path(ev_path_raw)
                        if not candidate.is_absolute():
                            candidate = config.BASE_DIR / candidate
                        if (candidate.resolve().parent == config.EVIDENCE_DIRECTORY.resolve()
                                and candidate.suffix.lower() == ".jpg" and candidate.is_file()):
                            st.image(str(candidate), caption=f"Evidence #{eid}", width="stretch")
                        else:
                            st.caption("Evidence image file not found on disk.")
                    else:
                        st.caption("No evidence crop saved.")

                with col_info:
                    d_str, t_str = _split_iso_date_time(ev.get("event_time", ""))
                    yolo_c = ev.get("detection_confidence")
                    ocr_c = ev.get("ocr_confidence")
                    st.markdown(f"**Event #{eid} — `{ev['event_type']}` at `{ev['camera_id']}`**")
                    st.write(f"- **Raw OCR Result:** `{ev.get('raw_ocr_text') or '(empty)'}`")
                    st.write(f"- **Normalized OCR Result:** `{ev['plate_number']}`")
                    st.write(
                        f"- **Detection Confidence:** `{yolo_c * 100:.1f}%` | **OCR Confidence:** `{ocr_c * 100:.1f}%`"
                        if yolo_c is not None and ocr_c is not None
                        else f"- **Detection Conf:** `{yolo_c}` | **OCR Conf:** `{ocr_c}`"
                    )
                    st.write(f"- **Timestamp:** `{d_str} {t_str}`")
                    if ev.get("review_notes"):
                        st.caption(ev["review_notes"])

                with col_act:
                    has_reread = "Unverified district re-read:" in (ev.get("review_notes") or "")
                    hints = [] if has_reread else review_candidates(ev["plate_number"], mode)
                    if hints:
                        with st.expander("Possible character mix-ups"):
                            st.caption("Check the original image first. These guesses can be wrong.")
                            for hint in hints:
                                st.code(hint, language=None)
                    corrected_input = st.text_input(
                        "Corrected Plate",
                        value="" if ev["plate_number"] == "UNREADABLE" else ev["plate_number"],
                        key=f"corr_input_{eid}",
                    )
                    b1, b2 = st.columns(2)
                    with b1:
                        if st.button("Confirm As-Is", key=f"confirm_{eid}", disabled=ev["plate_number"] == "UNREADABLE", width="stretch"):
                            database.update_review_status(
                                eid,
                                "confirmed",
                                reviewer_note=f"{reviewer} confirmed normalized OCR reading.",
                            )
                            st.rerun()
                    with b2:
                        if st.button("Reject", key=f"reject_{eid}", width="stretch"):
                            database.update_review_status(
                                eid,
                                "rejected",
                                reviewer_note=f"{reviewer} rejected uncertain reading.",
                            )
                            st.rerun()

                    if st.button("Save Corrected Plate & Confirm", key=f"save_corr_{eid}", type="primary", width="stretch"):
                        cleaned = normalize_plate_text(corrected_input)
                        if not cleaned or cleaned == "UNREADABLE":
                            st.error("Enter a valid alphanumeric plate before saving.")
                        else:
                            database.update_corrected_plate(eid, cleaned, new_status="confirmed",
                                                            reviewer_note=f"{reviewer} corrected and confirmed the plate.")
                            st.rerun()

    with st.expander("Review & Correction Audit Log"):
        audits = database.get_audit_history(limit=30)
        if audits:
            st.dataframe(pd.DataFrame(audits), width="stretch", hide_index=True)
        else:
            st.caption("No manual review actions logged yet.")


def _render_settings_page(settings: config.RuntimeSettings) -> None:
    st.subheader("System Settings & Privacy Policy")

    with st.form("system_settings_form"):
        st.markdown("#### Model & Recognition Thresholds")
        c1, c2, c3 = st.columns(3)
        with c1:
            model_path_val = st.text_input("YOLO Model Path", value=settings.model_path)
            validation_mode = st.selectbox(
                "Registration Format Mode",
                ["indian", "generic"],
                index=0 if settings.plate_validation_mode == "indian" else 1,
            )
        with c2:
            yolo_conf = st.slider("YOLO Confidence Threshold", 0.05, 0.95, float(settings.yolo_confidence), 0.05)
            ocr_conf = st.slider("OCR Confidence Threshold", 0.05, 0.95, float(settings.ocr_confidence), 0.05)
        with c3:
            cooldown_sec = st.number_input(
                "Duplicate Cooldown (seconds)",
                min_value=0,
                max_value=3600,
                value=int(settings.duplicate_cooldown_seconds),
            )
            frame_skip_val = st.number_input(
                "Default Frame Skip",
                min_value=1,
                max_value=30,
                value=int(settings.frame_skip),
            )

        st.markdown("#### Processing, Uploads & Evidence Storage")
        p1, p2, p3 = st.columns(3)
        with p1:
            interval = st.number_input("Preview every N analyzed frames", 1, value=settings.display_update_interval)
            image_size = st.number_input("YOLO image size (pixels)", 160, value=settings.yolo_image_size, step=32)
            upload_mb = st.number_input("Maximum upload (MB)", 1, value=settings.max_upload_mb)
            prep_gray = st.checkbox("Convert Crop to Grayscale", value=settings.preprocessing.convert_grayscale)
            prep_resize = st.checkbox("Upscale Small Crops", value=settings.preprocessing.resize_enabled)
        with p2:
            prep_clahe = st.checkbox("Apply CLAHE Contrast Enhancement", value=settings.preprocessing.apply_clahe)
            prep_thresh = st.checkbox("Apply Adaptive Thresholding", value=settings.preprocessing.apply_threshold)
        with p3:
            save_evidence = st.checkbox("Save Plate Evidence Crops Locally", value=settings.save_evidence_images)
            retention_days = st.number_input(
                "Evidence Retention (days, 0 = keep)",
                min_value=0,
                max_value=365,
                value=int(settings.evidence_retention_days),
            )

        st.markdown("#### Camera / Gate Source Roles (`CAMERA_ID=ENTRY|EXIT`, one per line)")
        roles_text_default = "\n".join(f"{k}={v}" for k, v in settings.camera_roles.items())
        roles_text = st.text_area("Configured Gate Sources", value=roles_text_default, height=100)

        submitted = st.form_submit_button("Save Settings", type="primary")
        if submitted:
            parsed_roles: Dict[str, str] = {}
            for line in roles_text.splitlines():
                clean = line.strip()
                if not clean or "=" not in clean:
                    continue
                cam, role = clean.split("=", 1)
                cam_clean = cam.strip()
                role_clean = role.strip().upper()
                if cam_clean and role_clean in config.VALID_EVENT_TYPES:
                    parsed_roles[cam_clean] = role_clean
            if not parsed_roles or len(parsed_roles) != sum(bool(line.strip()) for line in roles_text.splitlines()):
                st.error("Use a unique camera ID and ENTRY or EXIT on each line.")
                return

            updated = config.RuntimeSettings(
                model_path=model_path_val.strip() or settings.model_path,
                yolo_confidence=float(yolo_conf),
                ocr_confidence=float(ocr_conf),
                duplicate_cooldown_seconds=int(cooldown_sec),
                frame_skip=int(frame_skip_val),
                display_update_interval=interval,
                yolo_image_size=image_size,
                max_upload_mb=upload_mb,
                save_evidence_images=bool(save_evidence),
                evidence_retention_days=int(retention_days),
                plate_validation_mode=validation_mode,
                camera_roles=parsed_roles,
                preprocessing=config.PreprocessingConfig(
                    convert_grayscale=bool(prep_gray),
                    resize_enabled=bool(prep_resize),
                    min_width_px=settings.preprocessing.min_width_px,
                    scale_factor=settings.preprocessing.scale_factor,
                    apply_clahe=bool(prep_clahe),
                    apply_threshold=bool(prep_thresh),
                    denoise=settings.preprocessing.denoise,
                ),
            )
            config.save_runtime_settings(updated)
            st.success("Configuration saved to `database/runtime_settings.json`.")
            st.rerun()

    st.info(
        "**Privacy & Institutional Authorization Notice:**\n"
        "- All detections, crops, and SQLite records remain strictly local.\n"
        "- Live university CCTV / IP camera feeds are disabled by default (`ENABLE_IP_CAMERA=false`).\n"
        "- Obtain formal institutional authorization, define access controls, and keep human review active "
        "before deploying with real campus vehicle data."
    )


def _sign_out():
    job = st.session_state.get("video_job")
    if job and job.is_running():
        job.request_stop()
    st.session_state.clear()


@st.cache_data(ttl=3600, show_spinner=False)
def _hourly_cleanup():
    return maintenance.retain()


@st.fragment(run_every=30)
def _watch_session():
    if not access.valid(st.session_state.get("identity")):
        _sign_out()
        st.rerun()
    _hourly_cleanup()


def _sign_in():
    st.html("""<div class="login-brand"><span class="gate-mark"></span>
        <div><b>Campus Gate</b><small>VEHICLE MONITOR</small></div></div>""")
    if not access.STORE.exists():
        st.info("Create the first administrator in the project terminal, then refresh this page.")
        st.code(r".\venv\Scripts\python.exe access.py", language="powershell")
        return
    with st.form("login", clear_on_submit=True):
        st.subheader("Sign in to your account")
        name = st.text_input("Username", max_chars=40)
        password = st.text_input("Passphrase", type="password", max_chars=256)
        if st.form_submit_button("Sign in", type="primary", width="stretch"):
            session = access.authenticate(name, password)
            if session:
                st.session_state["identity"] = session
                st.rerun()
            st.error("Sign-in failed. After repeated attempts, wait one minute before retrying.")


def _administration(admin):
    access.require_admin(admin)
    st.subheader("Administration")
    st.caption("Operators can monitor gates and review readings. Settings, raw exports and backups require an administrator.")
    with st.form("new_operator", clear_on_submit=True):
        name = st.text_input("Operator username")
        password = st.text_input("Operator passphrase", type="password", max_chars=256,
                                 help="Use at least 15 characters.")
        if st.form_submit_button("Create operator", type="primary"):
            try:
                access.create_user(name, password, admin=admin)
                st.success("Operator created.")
            except ValueError as exc:
                st.error(str(exc))
    with access.accounts() as db:
        users = db.execute("SELECT name,enabled FROM accounts WHERE role='operator' ORDER BY name").fetchall()
    for username, enabled in users:
        label, action = st.columns([3, 1])
        label.text(f"{username} · {'Enabled' if enabled else 'Disabled'}")
        if action.button("Disable" if enabled else "Enable", key=f"user_{username}"):
            access.set_enabled(admin, username, not enabled)
            st.rerun()
    st.divider()
    st.subheader("Vehicle records")
    st.caption("Backups contain sensitive records and audit history. Keep them private. Accounts and image files are separate.")
    if st.button("Create verified backup"):
        st.success(f"Saved {maintenance.snapshot(admin).name}")
    files = sorted((f.name for f in maintenance.BACKUPS.glob("records_*.db")), reverse=True)
    if files:
        name = st.selectbox("Backup", files)
        if st.button("Restore to a separate database"):
            try:
                target = maintenance.restore_copy(admin, name)
                st.success("Verified copy created. The current database is unchanged.")
                st.code(f"DATABASE_PATH={target.as_posix()}")
                st.caption("To activate this copy, stop processing, update .env and restart the app.")
            except (OSError, ValueError, sqlite3.Error):
                st.error("Restore failed. Check backup integrity and available disk space.")


def render_dashboard() -> None:
    """Main entry point rendering the multi-page Streamlit monitoring dashboard."""
    st.set_page_config(
        page_title="Smart University Vehicle Monitoring System",
        page_icon="🚘",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _inject_custom_css()
    identity = st.session_state.get("identity")
    if identity is not None and not access.valid(identity):
        _sign_out()
        st.rerun()
    if identity is None:
        _sign_in()
        return
    st.session_state["identity"] = identity = replace(identity, active=time.monotonic())
    _watch_session()
    settings = config.load_runtime_settings()
    model_info = get_model_status(settings.resolved_model_path())
    stats = database.get_event_statistics()

    st.sidebar.html("""
        <div class="brand">
          <span class="gate-mark"></span><div><b>Campus Gate</b><small>VEHICLE MONITOR</small></div>
        </div>""")
    page = st.sidebar.radio(
        "Navigation",
        [
            "Overview Dashboard",
            "Live / Video Monitor",
            "Campus Analytics",
            "Vehicle Search",
            "Vehicle Event History",
            "Manual Review Queue",
        ] + (["System Settings", "Administration"] if identity.role == "admin" else []),
        key="navigation",
    )
    st.sidebar.divider()
    st.sidebar.text(f"{identity.name} · {identity.role}")
    st.sidebar.button("Sign out", on_click=_sign_out)
    st.sidebar.caption("Idle timeout · 15 minutes")
    st.sidebar.markdown("**Local system**")
    st.sidebar.caption(f"Detector weights {'available' if model_info['exists'] else 'missing'} · {model_info['device'].upper()}")
    st.sidebar.caption(f"{stats['total_events']} readings · {stats['pending_reviews']} pending")
    st.sidebar.button("Refresh data", icon=":material/refresh:", width="stretch")
    current = st.session_state.get("video_job")
    if current and current.is_running() and page != "Live / Video Monitor":
        st.sidebar.button("Return to active monitor", on_click=_navigate, args=("Live / Video Monitor",))
        st.sidebar.button("Stop processing", on_click=current.request_stop)
    st.html(f'<div class="eyebrow">CAMPUS OPERATIONS &nbsp; / &nbsp; {date.today():%d %b %Y}</div>')
    if page == "Overview Dashboard":
        st.html('<div class="page-title">Gate overview</div>')
        _render_overview_page(settings, stats)
    elif page == "Live / Video Monitor":
        _render_live_monitor_page(settings)
    elif page == "Campus Analytics":
        _render_analytics_page()
    elif page == "Vehicle Search":
        _render_vehicle_search_page()
    elif page == "Vehicle Event History":
        _render_event_history_page(settings)
    elif page == "Manual Review Queue":
        _render_manual_review_page(identity.name, settings.plate_validation_mode)
    elif page == "System Settings":
        access.require_admin(identity)
        _render_settings_page(settings)
    elif page == "Administration":
        _administration(identity)
