"""Run-pipeline benchmark: POST /api/runs/ + POST /api/runs/{id}/execute/ per iteration."""
import os, subprocess, socket, http.client, json, statistics, sys, threading, time

port, token, agent = int(sys.argv[1]), sys.argv[2], int(sys.argv[3])
BBOX = {"west": -6.0605, "south": 37.3205, "east": -6.053, "north": 37.3275}
CASES = {
    "tool_query_layer": {"tool_call": {"name": "spatial.query_layer", "args": {"layer": "demo_points", "bbox": BBOX, "limit": 50}}},
    "tool_spatial_join": {"tool_call": {"name": "spatial.spatial_join", "args": {"source_layer": "demo_points", "join_layer": "demo_polygons", "join_fields": ["name"], "bbox": BBOX}}},
    "tool_network_trace": {"tool_call": {"name": "spatial.network_trace", "args": {"layer": "demo_lines", "bbox": BBOX,
        "start_point": {"lon": -6.0595, "lat": 37.321}, "end_point": {"lon": -6.054, "lat": 37.327}}}},
    "planned_run_fake_llm": {"goal": "List the points in the map", "map_context": {"bbox": BBOX, "zoom": 18}},
}
class Conn(http.client.HTTPConnection):
    def connect(self):
        super().connect()
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

def connect():
    return Conn("127.0.0.1", port)

H = {"Authorization": f"Token {token}", "Content-Type": "application/json"}

def one(conn, payload):
    t = time.perf_counter()
    conn.request("POST", "/api/runs/", json.dumps({"agent": agent, "input_json": payload}), H)
    r = conn.getresponse(); run = json.loads(r.read()); assert r.status == 201, (r.status, run)
    conn.request("POST", f"/api/runs/{run['id']}/execute/", "{}", H)
    r = conn.getresponse(); out = json.loads(r.read())
    dt = (time.perf_counter() - t) * 1000
    out["_ok"] = r.status == 200 and out.get("status") == "succeeded"
    if not out["_ok"]: ERR.append(str(out.get("error"))[:160])
    return dt, out

def pct(xs, p): xs = sorted(xs); return xs[min(len(xs) - 1, int(len(xs) * p))]

res = {}
ERR = []
ONLY = sys.argv[4:]
TCK = os.sysconf("SC_CLK_TCK")
def server_cpu_s():
    pgid = subprocess.run(["ps", "-o", "pgid=", "-p", os.environ["SERVER_PID"]], capture_output=True, text=True).stdout.strip()
    pids = subprocess.run(["ps", "-o", "pid=", "-g", pgid], capture_output=True, text=True).stdout.split()
    total = 0
    for pid in pids:
        try:
            f = open(f"/proc/{pid}/stat").read().rsplit(")", 1)[1].split()
            total += int(f[11]) + int(f[12])
        except OSError: pass
    return total / TCK
for name, payload in CASES.items():
    if ONLY and name not in ONLY: continue
    subprocess.run(os.environ["RESET_CMD"], shell=True, check=True, stdout=subprocess.DEVNULL)
    conn = connect()
    _, out = one(conn, payload)
    eo = (out.get("output_json") or {})
    ok = eo.get("ok", True)
    for _ in range(10): one(conn, payload)              # warm-up
    seq = [one(conn, payload)[0] for _ in range(150)]
    # concurrent: 16 clients for 8 s
    seq_err = len(ERR); ERR.clear()
    lat, stop = [], time.time() + 8
    def worker():
        c = connect()
        while time.time() < stop:
            lat.append(one(c, payload)[0])
    cpu0 = server_cpu_s(); t0 = time.time(); ths = [threading.Thread(target=worker) for _ in range(16)]
    [t.start() for t in ths]; [t.join() for t in ths]; el = time.time() - t0; cpu = server_cpu_s() - cpu0
    res[name] = {"seq_p50_ms": round(statistics.median(seq), 2), "seq_p95_ms": round(pct(seq, .95), 2),
                 "conc16_rps": round(len(lat) / el, 1), "conc16_p50_ms": round(statistics.median(lat), 2),
                 "conc16_p95_ms": round(pct(lat, .95), 2), "cpu_ms_per_run": round(cpu * 1000 / max(1, len(lat)), 2), "server_cpu_cores": round(cpu / el, 2), "seq_errors": seq_err, "conc16_requests": len(lat), "conc16_errors": len(ERR), "error_sample": ERR[:1]}
    ERR.clear()
    print(name, res[name], file=sys.stderr)
print(json.dumps(res))
