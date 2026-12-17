import argparse
import threading
import webbrowser

import uvicorn

if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Start the HeartSense app.")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--no-browser", action="store_true", help="don't open a browser window")
    a = p.parse_args()
    if not a.no_browser:
        threading.Timer(2.0, webbrowser.open, (f"http://127.0.0.1:{a.port}",)).start()
    uvicorn.run("heartsense.web.server:app", host=a.host, port=a.port, log_level="info")
