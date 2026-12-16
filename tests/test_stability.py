from io import BytesIO
from threading import Event
from unittest.mock import Mock

import pytest

import dashboard
import video_processor


def test_shared_models(monkeypatch):
    detector, reader = Mock(), Mock()
    monkeypatch.setattr(dashboard, "load_detector", detector)
    monkeypatch.setattr(dashboard, "get_ocr_reader", reader)
    for cache in (dashboard.get_shared_detector, dashboard.get_shared_ocr_reader):
        cache.clear()
    try:
        for _ in range(2):
            assert dashboard.get_shared_detector("test.pt") is detector.return_value
            assert dashboard.get_shared_ocr_reader() is reader.return_value
        detector.assert_called_once_with("test.pt")
        reader.assert_called_once_with()
    finally:
        dashboard.get_shared_detector.clear()
        dashboard.get_shared_ocr_reader.clear()


@pytest.mark.parametrize("name,size,reason", [
    ("empty.mp4", 0, "empty"),
    ("big.mp4", 1048577, "exceeds"),
    ("invalid.txt", 1, "Unsupported"),
])
def test_invalid_upload(name, size, reason):
    upload = BytesIO(bytes(size))
    upload.name = name
    with pytest.raises(video_processor.VideoInputError, match=reason):
        dashboard.save_uploaded_file_safely(upload, [".mp4"], 1)


@pytest.mark.parametrize("method", ["get", "grab"])
def test_capture_release(monkeypatch, method):
    capture = Mock()
    capture.get.return_value = 1
    getattr(capture, method).side_effect = RuntimeError("capture failure")
    monkeypatch.setattr(video_processor, "open_video_capture", lambda source: capture)
    with pytest.raises(RuntimeError, match="capture failure"):
        pipeline = video_processor.VideoPipeline(detector=Mock(), ocr_reader=Mock())
        list(pipeline.stream_video(0, camera_id="ENTRY_GATE_1"))
    capture.release.assert_called_once_with()


@pytest.mark.parametrize("outcome", ["completed", "error", "stopped"])
def test_worker_cleanup(outcome):
    started = Event()

    def stream(source, *, stop_event, **kwargs):
        assert source.read_bytes() == b"video"
        started.set()
        if outcome == "error":
            raise RuntimeError("decode failure")
        if outcome == "stopped":
            assert stop_event.wait(5)
        return iter(())

    upload = BytesIO(b"video")
    upload.name = "sample.MP4"
    path = dashboard.save_uploaded_file_safely(upload, [".mp4"])
    pipeline = Mock(stream_video=stream)
    job = dashboard.VideoWorkerJob("ENTRY_GATE_1", "ENTRY", temp_file_path=path)
    job.start(pipeline, path, 1)
    assert started.wait(5)
    if outcome == "stopped":
        with pytest.raises(RuntimeError, match="already started"):
            job.start(pipeline, path, 1)
        job.request_stop()
    job.thread.join(5)
    assert not job.thread.is_alive()
    assert job.snapshot()["status"] == outcome
    assert not path.exists()
