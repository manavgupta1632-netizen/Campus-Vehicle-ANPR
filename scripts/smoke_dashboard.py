"""Check local Streamlit startup with no user settings, accounts, or private media."""
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from urllib.request import ProxyHandler, build_opener

from streamlit.proto.BackMsg_pb2 import BackMsg
from streamlit.proto.ForwardMsg_pb2 import ForwardMsg
from websockets.sync.client import connect


ROOT = Path(__file__).resolve().parents[1]


def check_session(client):
    request = BackMsg()
    request.rerun_script.SetInParent()
    client.send(request.SerializeToString())
    setup_seen = False
    session_id = None
    deadline = time.monotonic() + 35
    while time.monotonic() < deadline:
        message = ForwardMsg.FromString(client.recv(timeout=35))
        if message.HasField("new_session"):
            session_id = message.new_session.initialize.session_id
        if message.HasField("delta"):
            element = message.delta.new_element
            if element.HasField("exception"):
                raise RuntimeError(element.exception.message)
            if element.HasField("code") and "access.py" in element.code.code_text:
                setup_seen = True
        if message.HasField("script_finished"):
            if message.script_finished != ForwardMsg.FINISHED_SUCCESSFULLY or not setup_seen or not session_id:
                raise RuntimeError("Expected the first-run administrator setup screen")
            return session_id
    raise TimeoutError("Dashboard session did not finish")


def check_websockets(port):
    def open_session():
        return connect(f"ws://127.0.0.1:{port}/_stcore/stream", proxy=None,
                       origin=f"http://127.0.0.1:{port}", subprotocols=["streamlit"],
                       open_timeout=10, close_timeout=3)

    with open_session() as first, open_session() as second:
        first_id = check_session(first)
        if first_id == check_session(second):
            raise RuntimeError("Two clients shared a session")
        if not first.ping().wait(5):
            raise TimeoutError("First session stopped responding")
    with open_session() as fresh:
        check_session(fresh)
    print("Two separate WebSocket sessions and a fresh connection passed.")


def smoke(*, setup=None, inspect_page=None):
    with tempfile.TemporaryDirectory() as directory:
        work = Path(directory)
        for module in ROOT.glob("*.py"):
            shutil.copyfile(module, work / module.name)
        (work / ".streamlit").mkdir()
        shutil.copyfile(ROOT / ".streamlit/config.toml", work / ".streamlit/config.toml")
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        env = dict(os.environ, DATABASE_PATH=str(work / "records.db"),
                   LOG_DIRECTORY=str(work / "logs"), EVIDENCE_DIRECTORY=str(work / "crops"),
                   STREAMLIT_BROWSER_GATHER_USAGE_STATS="false")
        if setup:
            setup(work, env)
        server = subprocess.Popen(
            [sys.executable, "-m", "streamlit", "run", "app.py",
             "--server.headless=true", "--server.address=127.0.0.1",
             f"--server.port={port}", "--server.fileWatcherType=none"],
            cwd=work, env=env,
        )
        try:
            opener = build_opener(ProxyHandler({}))
            url = f"http://127.0.0.1:{port}"
            deadline = time.monotonic() + 45
            while time.monotonic() < deadline:
                if server.poll() is not None:
                    raise RuntimeError(f"Streamlit exited with code {server.returncode}")
                try:
                    with opener.open(url + "/_stcore/health", timeout=2) as response:
                        healthy = response.read().strip() == b"ok"
                    if healthy:
                        with opener.open(url, timeout=3) as response:
                            if response.status == 200 and b"<html" in response.read().lower():
                                print("Streamlit health and HTML checks passed.")
                                break
                except OSError:
                    pass
                time.sleep(0.5)
            else:
                raise TimeoutError("Streamlit did not become ready within 45 seconds")
            if inspect_page:
                inspect_page(url)
            else:
                check_websockets(port)
        finally:
            server.terminate()
            try:
                server.wait(timeout=10)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait()


if __name__ == "__main__":
    smoke()
