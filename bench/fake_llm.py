"""Fake OpenAI-compatible provider: fixed plan and synthesis, no delay."""
import json, sys, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PLAN = {"steps": [{"id": "s1", "type": "tool", "name": "spatial.query_layer",
                   "args": {"layer": "demo_points", "limit": 20,
                            "bbox": {"west": -6.0605, "south": 37.3205, "east": -6.053, "north": 37.3275}}},
                  {"type": "final"}]}
SYN = {"final_text": "There are points in the map area."}

class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    def log_message(self, *a): pass
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        text = json.dumps(body)
        name = ((body.get("response_format") or {}).get("json_schema") or {}).get("name")
        content = SYN if name == "synthesis" else PLAN
        out = json.dumps({"id": "x", "object": "chat.completion", "created": int(time.time()),
                          "model": body.get("model", "fake"),
                          "choices": [{"index": 0, "finish_reason": "stop",
                                       "message": {"role": "assistant", "content": json.dumps(content)}}],
                          "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}).encode()
        head = ("HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: %d\r\n\r\n" % len(out)).encode()
        self.wfile.write(head + out); self.wfile.flush()

    def setup(self):
        super().setup()
        import socket
        self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

ThreadingHTTPServer(("127.0.0.1", int(sys.argv[1])), H).serve_forever()
