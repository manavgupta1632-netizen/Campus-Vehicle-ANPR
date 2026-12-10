"""
Professional Streamlit dashboard for the Smart University Vehicle Monitoring System.

Provides 6 operational views backed by live SQLite records:
1. Overview Dashboard
2. Live / Video Monitor
3. Vehicle Search
4. Vehicle Event History
5. Manual Review Queue
6. System Settings
"""

from __future__ import annotations

import shutil
import tempfile
import threading
import time
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import pandas as pd
import streamlit as st
from PIL import Image

import config
import database
from detector import ModelNotFoundError, get_model_status, load_detector
from ocr import OCRError, get_ocr_reader
from utils import get_logger, normalize_plate_text
from video_processor import VideoInputError, VideoPipeline

logger = get_logger("dashboard")


def _inject_custom_css() -> None:
    """Apply clean campus-security dashboard styling over Streamlit components."""
    st.markdown(
        """
        <style>
        .stApp {
            background-color: #f8fafc;
            color: #0f172a;
        }
        section[data-testid="stSidebar"] {
            background-color: #0f172a;
            color: #f8fafc;
        }
        section[data-testid="stSidebar"] * {
            color: #e2e8f0;
        }
        section[data-testid="stSidebar"] .stSelectbox label,
        section[data-testid="stSidebar"] .stRadio label {
            color: #cbd5e1 !important;
        }
        .header-banner {
            background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 100%);
            padding: 1.25rem 1.5rem;
            border-radius: 12px;
            color: #ffffff;
            margin-bottom: 1.25rem;
            box-shadow: 0 4px 12px rgba(15, 23, 42, 0.12);
        }
        .header-banner h1 {
            margin: 0;
            font-size: 1.65rem;
            font-weight: 700;
            color: #ffffff;
        }
        .header-banner p {
            margin: 0.35rem 0 0 0;
            font-size: 0.95rem;
            color: #bfdbfe;
        }
        .metric-card {
            background-color: #ffffff;
            border: 1px solid #e2e8f0;
            border-radius: 10px;
            padding: 1rem 1.1rem;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05);
        }
        .metric-label {
            font-size: 0.80rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: #64748b;
            margin-bottom: 0.25rem;
        }
        .metric-value {
            font-size: 1.75rem;
            font-weight: 700;
            color: #0f172a;
            font-variant-numeric: tabular-nums;
        }
        .badge-entry {
            display: inline-block;
            padding: 0.2rem 0.6rem;
            border-radius: 9999px;
            font-size: 0.78rem;
            font-weight: 600;
            background-color: #dcfce7;
            color: #166534;
        }
        .badge-exit {
            display: inline-block;
            padding: 0.2rem 0.6rem;
            border-radius: 9999px;
            font-size: 0.78rem;
            font-weight: 600;
            background-color: #fee2e2;
            color: #991b1b;
        }
        .badge-pending {
            display: inline-block;
            padding: 0.2rem 0.6rem;
            border-radius: 9999px;
            font-size: 0.78rem;
            font-weight: 600;
            background-color: #fef3c7;
            color: #92400e;
        }
        .status-card {
            background-color: #ffffff;
            border: 1px solid #e2e8f0;
            border-radius: 10px;
            padding: 1rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _metric_card(label: str, value: Any, accent_hex: str = "#2563eb") -> None:
    st.markdown(
        f"""
        <div class="metric-card" style="border-top: 3px solid {accent_hex};">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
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
                ):
                    obs_count = len(result.observations)
                    saved_here = sum(1 for o in result.observations if o.decision.action == "saved")
                    pending_here = sum(
                        1
                        for o in result.observations
                        if o.decision.action == "saved" and o.decision.review_status == "pending"
                    )

                    should_update_display = (
                        self.analyzed_frames == 0
                        or ((self.analyzed_frames + 1) % max(1, self.display_interval) == 0)
                        or obs_count > 0
                    )

                    rgb_snapshot = None
                    obs_snapshots: Optional[List[Dict[str, Any]]] = None
                    if should_update_display:
                        rgb_snapshot = cv2.cvtColor(result.annotated_frame, cv2.COLOR_BGR2RGB)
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


def _render_overview_page(settings: config.RuntimeSettings) -> None:
    st.subheader("Campus Gate Overview")
    stats = database.get_event_statistics()
    model_info = get_model_status(settings.resolved_model_path())

    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        _metric_card("Total Vehicle Events", stats["total_events"], "#2563eb")
    with c2:
        _metric_card("Total Entries", stats["total_entries"], "#16a34a")
    with c3:
        _metric_card("Total Exits", stats["total_exits"], "#dc2626")
    with c4:
        _metric_card("Unique Plates", stats["unique_plates"], "#0284c7")
    with c5:
        _metric_card("Pending Reviews", stats["pending_reviews"], "#d97706")

    st.markdown("<div style='height: 1rem;'></div>", unsafe_allow_html=True)

    if stats["total_events"] == 0:
        st.info(
            "No vehicle events have been recorded in the SQLite database yet. "
            "Open **Live / Video Monitor** from the sidebar to process a sample image or MP4 video."
        )
    else:
        col_left, col_right = st.columns(2)
        with col_left:
            st.markdown("#### Entry vs Exit Distribution")
            type_df = pd.DataFrame(
                {
                    "Event Type": ["ENTRY", "EXIT"],
                    "Count": [stats["total_entries"], stats["total_exits"]],
                }
            ).set_index("Event Type")
            st.bar_chart(type_df)

        with col_right:
            st.markdown("#### Daily Gate Activity")
            if stats["daily_counts"]:
                daily_df = pd.DataFrame(stats["daily_counts"]).rename(
                    columns={"event_date": "Date", "entries": "Entries", "exits": "Exits"}
                )
                daily_df = daily_df.set_index("Date")
                st.bar_chart(daily_df[["Entries", "Exits"]])
            else:
                st.caption("Daily chart will populate once events are logged.")

    col_recent, col_status = st.columns([2, 1])
    with col_recent:
        st.markdown("#### Recent Vehicle Events")
        recent = database.get_recent_events(limit=10)
        if recent:
            df_recent = _events_to_dataframe(recent)
            st.dataframe(df_recent, use_container_width=True, hide_index=True)
        else:
            st.caption("No recent detections recorded.")

    with col_status:
        st.markdown("#### System & Source Status")
        st.markdown(
            f"""
            <div class="status-card">
                <p><strong>Database:</strong> Connected (<code>{config.DATABASE_PATH.name}</code>)</p>
                <p><strong>Confirmed Events:</strong> {stats['confirmed_events']}</p>
                <p><strong>Rejected Events:</strong> {stats['rejected_events']}</p>
                <p><strong>Unresolved Entries:</strong> {stats['unresolved_entries']}</p>
                <p><strong>Plate YOLO Model:</strong> {'Ready' if model_info['exists'] else 'Missing Weights'}</p>
                <p><strong>Compute Device:</strong> {model_info['device'].upper()}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown("**Configured Sources**")
        for cam_id, role in settings.camera_roles.items():
            badge_cls = "badge-entry" if role == "ENTRY" else "badge-exit"
            st.markdown(
                f"- `{cam_id}` <span class='{badge_cls}'>{role}</span>",
                unsafe_allow_html=True,
            )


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
                    st.image(rgb_crop, caption="Original Crop", use_container_width=True)
            with cols[1]:
                if obs.preprocessed_crop is not None:
                    if len(obs.preprocessed_crop.shape) == 2:
                        st.image(obs.preprocessed_crop, caption="Preprocessed", use_container_width=True)
                    else:
                        st.image(
                            cv2.cvtColor(obs.preprocessed_crop, cv2.COLOR_BGR2RGB),
                            caption="Preprocessed",
                            use_container_width=True,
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


def _render_live_monitor_page(settings: config.RuntimeSettings) -> None:
    st.subheader("Live / Offline Video & Image Monitor")

    model_info = get_model_status(settings.resolved_model_path())
    if not model_info["exists"]:
        st.error(
            f"License-plate YOLO model weights not found at `{model_info['model_path']}`.\n\n"
            "This system requires a plate-specific YOLO model and will **not** substitute a general car detector. "
            "Follow `models/README.md` to download a compatible license-plate model "
            "(e.g., `Koushim/yolov8-license-plate-detection`) and place it at `models/license_plate_detector.pt`."
        )

    col_cfg1, col_cfg2, col_cfg3 = st.columns(3)
    with col_cfg1:
        input_mode = st.selectbox(
            "Input Source Mode",
            ["Upload Image", "Upload Video", "Sample Video", "Webcam (Optional)"],
        )
    with col_cfg2:
        camera_options = list(settings.camera_roles.keys())
        selected_camera = st.selectbox("Camera / Gate Source ID", camera_options)
    with col_cfg3:
        configured_role = settings.camera_roles.get(selected_camera, "ENTRY")
        role_override = st.selectbox(
            "Assigned Event Role",
            ["ENTRY", "EXIT"],
            index=0 if configured_role == "ENTRY" else 1,
        )

    frame_skip = st.slider(
        "Frame Skipping (process every Nth frame in video/webcam)",
        min_value=1,
        max_value=15,
        value=int(settings.frame_skip),
    )

    uploaded_image = None
    uploaded_video = None
    selected_sample_video: Optional[Path] = None
    webcam_index = 0

    if input_mode == "Upload Image":
        uploaded_image = st.file_uploader(
            "Upload vehicle image (JPG, JPEG, PNG)",
            type=["jpg", "jpeg", "png"],
        )
        if uploaded_image is not None:
            preview_img = Image.open(uploaded_image)
            st.image(preview_img, caption="Selected Input Image", use_container_width=True)

    elif input_mode == "Upload Video":
        uploaded_video = st.file_uploader(
            "Upload recorded vehicle video (MP4)",
            type=["mp4"],
        )
        if uploaded_video is not None:
            st.video(uploaded_video)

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
            st.video(str(selected_sample_video))

    else:
        webcam_index = int(st.number_input("Webcam Device Index", min_value=0, max_value=5, value=0))
        st.caption("Webcam capture is optional and only starts when you click Start Processing.")

    btn_col1, btn_col2 = st.columns(2)
    with btn_col1:
        start_clicked = st.button("Start Processing", type="primary", use_container_width=True)
    with btn_col2:
        stop_clicked = st.button("Stop Processing", use_container_width=True)

    if stop_clicked:
        st.session_state["stop_video_processing"] = True
        st.warning("Processing stopped by operator.")

    if not start_clicked:
        return

    st.session_state["stop_video_processing"] = False

    try:
        detector = _get_cached_detector(str(settings.resolved_model_path()))
        ocr_reader = _get_cached_ocr()
    except ModelNotFoundError as exc:
        st.error(str(exc))
        return
    except OCRError as exc:
        st.error(f"EasyOCR initialization error: {exc}")
        return
    except Exception as exc:
        st.error(f"Model initialization error: {exc}")
        return

    # Update effective role map for this run without mutating saved defaults unless saved in Settings
    run_settings = config.RuntimeSettings(**vars(settings))
    run_settings.camera_roles = dict(settings.camera_roles)
    run_settings.camera_roles[selected_camera] = role_override
    run_settings.frame_skip = frame_skip

    pipeline = VideoPipeline(
        settings=run_settings,
        detector=detector,
        ocr_reader=ocr_reader,
    )

    if input_mode == "Upload Image":
        if uploaded_image is None:
            st.warning("Please upload a JPG, JPEG, or PNG image first.")
            return
        with tempfile.NamedTemporaryFile(delete=False, suffix=Path(uploaded_image.name).suffix) as tmp:
            tmp.write(uploaded_image.getvalue())
            tmp_path = Path(tmp.name)
        try:
            with st.spinner("Running YOLO license plate detection and EasyOCR..."):
                result = pipeline.process_image_file(
                    tmp_path,
                    camera_id=selected_camera,
                    fallback_event_type=role_override,
                )
            annotated_rgb = cv2.cvtColor(result.annotated_frame, cv2.COLOR_BGR2RGB)
            st.image(annotated_rgb, caption="Annotated Detection Result", use_container_width=True)
            _render_observation_details(result.observations, fps=result.fps)
        except (VideoInputError, Exception) as exc:
            st.error(f"Image processing error: {exc}")
        finally:
            tmp_path.unlink(missing_ok=True)
        return

    # Video or Webcam stream processing
    video_source: Any = None
    temp_video_path: Optional[Path] = None

    if input_mode == "Upload Video":
        if uploaded_video is None:
            st.warning("Please upload an MP4 video file first.")
            return
        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp:
            tmp.write(uploaded_video.getvalue())
            temp_video_path = Path(tmp.name)
        video_source = temp_video_path
    elif input_mode == "Sample Video":
        if selected_sample_video is None:
            st.warning("No sample video is selected.")
            return
        video_source = selected_sample_video
    else:
        video_source = webcam_index

    frame_placeholder = st.empty()
    status_placeholder = st.empty()
    details_placeholder = st.empty()

    processed_frames = 0
    saved_events = 0
    try:
        for result in pipeline.stream_video(
            video_source,
            camera_id=selected_camera,
            fallback_event_type=role_override,
            frame_skip=frame_skip,
        ):
            if st.session_state.get("stop_video_processing"):
                break

            processed_frames += 1
            for obs in result.observations:
                if obs.decision.action == "saved":
                    saved_events += 1

            rgb_frame = cv2.cvtColor(result.annotated_frame, cv2.COLOR_BGR2RGB)
            frame_placeholder.image(
                rgb_frame,
                caption=f"Frame #{result.frame_index} | {result.fps:.1f} FPS",
                use_container_width=True,
            )
            status_placeholder.info(
                f"Source: `{selected_camera}` ({role_override}) | "
                f"Analyzed Frames: **{processed_frames}** | "
                f"Saved Events: **{saved_events}** | "
                f"Speed: **{result.fps:.2f} FPS**"
            )
            if result.observations:
                with details_placeholder.container():
                    _render_observation_details(result.observations, fps=result.fps)
        st.success(f"Completed processing ({processed_frames} frames analyzed, {saved_events} events saved).")
    except VideoInputError as exc:
        st.error(str(exc))
    except Exception as exc:
        logger.exception("Video stream error: %s", exc)
        st.error(f"Video processing error: {exc}")
    finally:
        if temp_video_path is not None:
            temp_video_path.unlink(missing_ok=True)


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

    df_history = _events_to_dataframe(result["events"])
    st.dataframe(df_history, use_container_width=True, hide_index=True)


def _render_event_history_page(settings: config.RuntimeSettings) -> None:
    st.subheader("Vehicle Event History & Export")

    all_existing = database.get_all_events()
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

    df = _events_to_dataframe(filtered)
    st.dataframe(df, use_container_width=True, hide_index=True)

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


def _render_manual_review_page() -> None:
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
        for ev in pending:
            eid = ev["event_id"]
            with st.container(border=True):
                col_img, col_info, col_act = st.columns([1.2, 2.0, 1.8])
                with col_img:
                    ev_path_raw = ev.get("evidence_path")
                    if ev_path_raw:
                        candidate = Path(ev_path_raw)
                        if not candidate.is_absolute():
                            candidate = config.BASE_DIR / candidate
                        if candidate.is_file():
                            st.image(str(candidate), caption=f"Evidence #{eid}", use_container_width=True)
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
                        st.caption(f"Flags: {ev['review_notes']}")

                with col_act:
                    corrected_input = st.text_input(
                        "Corrected Plate",
                        value="" if ev["plate_number"] == "UNREADABLE" else ev["plate_number"],
                        key=f"corr_input_{eid}",
                    )
                    b1, b2 = st.columns(2)
                    with b1:
                        if st.button("Confirm As-Is", key=f"confirm_{eid}", use_container_width=True):
                            database.update_review_status(
                                eid,
                                "confirmed",
                                reviewer_note="Operator confirmed normalized OCR reading.",
                            )
                            st.rerun()
                    with b2:
                        if st.button("Reject", key=f"reject_{eid}", use_container_width=True):
                            database.update_review_status(
                                eid,
                                "rejected",
                                reviewer_note="Operator rejected uncertain reading.",
                            )
                            st.rerun()

                    if st.button("Save Corrected Plate & Confirm", key=f"save_corr_{eid}", type="primary", use_container_width=True):
                        cleaned = normalize_plate_text(corrected_input)
                        if not cleaned:
                            st.error("Enter a valid alphanumeric plate before saving.")
                        else:
                            database.update_corrected_plate(eid, cleaned, new_status="confirmed")
                            st.rerun()

    with st.expander("Review & Correction Audit Log"):
        audits = database.get_audit_history(limit=30)
        if audits:
            st.dataframe(pd.DataFrame(audits), use_container_width=True, hide_index=True)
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

        st.markdown("#### Image Preprocessing & Evidence Storage")
        p1, p2, p3 = st.columns(3)
        with p1:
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
            if not parsed_roles:
                parsed_roles = dict(config.DEFAULT_CAMERA_ROLES)

            updated = config.RuntimeSettings(
                model_path=model_path_val.strip() or settings.model_path,
                yolo_confidence=float(yolo_conf),
                ocr_confidence=float(ocr_conf),
                duplicate_cooldown_seconds=int(cooldown_sec),
                frame_skip=int(frame_skip_val),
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


def render_dashboard() -> None:
    """Main entry point rendering the multi-page Streamlit monitoring dashboard."""
    st.set_page_config(
        page_title="Smart University Vehicle Monitoring System",
        page_icon="🚘",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _inject_custom_css()
    settings = config.load_runtime_settings()
    model_info = get_model_status(settings.resolved_model_path())
    stats = database.get_event_statistics()

    st.sidebar.markdown("## 🎓 Campus Gate ANPR")
    st.sidebar.caption("University Entry/Exit Control")

    page = st.sidebar.radio(
        "Navigation",
        [
            "Overview Dashboard",
            "Live / Video Monitor",
            "Vehicle Search",
            "Vehicle Event History",
            "Manual Review Queue",
            "System Settings",
        ],
    )

    st.sidebar.markdown("---")
    st.sidebar.markdown("**System Health**")
    st.sidebar.write(f"YOLO Model: {'✅ Ready' if model_info['exists'] else '⚠️ Missing'}")
    st.sidebar.write(f"SQLite Events: **{stats['total_events']}**")
    st.sidebar.write(f"Pending Reviews: **{stats['pending_reviews']}**")
    st.sidebar.caption(f"Device: {model_info['device'].upper()} | Offline Prototype")

    st.markdown(
        """
        <div class="header-banner">
            <h1>Smart University Vehicle Monitoring System</h1>
            <p>AI-Powered Number Plate Recognition and Entry/Exit Management</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if page == "Overview Dashboard":
        _render_overview_page(settings)
    elif page == "Live / Video Monitor":
        _render_live_monitor_page(settings)
    elif page == "Vehicle Search":
        _render_vehicle_search_page()
    elif page == "Vehicle Event History":
        _render_event_history_page(settings)
    elif page == "Manual Review Queue":
        _render_manual_review_page()
    elif page == "System Settings":
        _render_settings_page(settings)
