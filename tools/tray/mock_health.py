"""mock_health.py - a stand-in for the ChonkStream server, to try nc_tray.exe without the model.

    python mock_health.py --port 18471 --state-file state.txt

Answers GET /health on 127.0.0.1 like the engine (200, "busy") or the chat-page relay (503 "loading" / "down"). The
state is read from --state-file at every request: one word, loading | idle | generating | down. Python standard
library only.
"""
import argparse
import http.server
import json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--state-file", required=True)
    o = ap.parse_args()

    last = ["down"]

    class H(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            try:
                with open(o.state_file, encoding="utf-8-sig") as f:
                    st = f.read().strip()
            except OSError:
                st = ""
            st = st or last[0]          # an empty read: the file is being rewritten
            last[0] = st
            if self.path != "/health":
                code, body = 404, {"error": "not found"}
            elif st in ("idle", "generating"):
                code, body = 200, {"status": "ok", "model": "mock", "busy": st == "generating", "queued": 0}
            elif st == "loading":
                code, body = 503, {"status": "loading", "detail": "Loading the experts into VRAM and RAM", "relay": True}
            else:
                code, body = 503, {"status": "down", "relay": True}
            data = json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *a):
            pass

    http.server.ThreadingHTTPServer(("127.0.0.1", o.port), H).serve_forever()


if __name__ == "__main__":
    main()
