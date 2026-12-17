import argparse
import socket
import threading
import time
import webbrowser


def open_when_ready(port: int, wait: float = 300) -> None:
    """Open the browser once the server answers. Loading PyTorch can take a minute or more."""
    end = time.time() + wait
    while time.time() < end:
        try:
            socket.create_connection(("127.0.0.1", port), timeout=1).close()
        except OSError:
            time.sleep(0.5)
        else:
            print(f"\nHeartSense is ready: http://127.0.0.1:{port}  (press Ctrl+C here to stop)\n", flush=True)
            webbrowser.open(f"http://127.0.0.1:{port}")
            return


def port_in_use(host: str, port: int) -> bool:
    with socket.socket() as s:
        s.settimeout(1)
        return s.connect_ex(("127.0.0.1" if host == "0.0.0.0" else host, port)) == 0


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Start the HeartSense app.")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--no-browser", action="store_true", help="don't open a browser window")
    a = p.parse_args()
    if port_in_use(a.host, a.port):
        p.exit(1, f"Port {a.port} is already in use. HeartSense may already be running: try http://127.0.0.1:{a.port}\n"
                  f"Or start it on another port: python -m heartsense.web --port {a.port + 10}\n")
    print("Starting HeartSense. The first start can take a minute or two...", flush=True)
    if not a.no_browser:
        threading.Thread(target=open_when_ready, args=(a.port,), daemon=True).start()

    import uvicorn

    uvicorn.run("heartsense.web.server:app", host=a.host, port=a.port, log_level="info")
