"""Build a JSON developer toolbox from concurrent chat streams. Python 3.10+.

Use only with a trusted server in a disposable, resource limited environment.
The syntax filter and child processes are safeguards, not a security sandbox.
The mock uses canned solutions and synthetic token units. Live requests never
include these solutions. Run the resulting directory with Python to list tools.
"""
import argparse
import ast
import contextlib
import html
import http.client
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import NamedTuple
from urllib.parse import urlsplit


class Task(NamedTuple):
    name: str
    spec: str
    expr: str  # Loopback fixture only.
    example: tuple
    extra: tuple


TASKS = [
    Task("slugify", "Join lowercase ASCII alphanumeric runs with hyphens.",
         "re.sub('[^a-z0-9]+', '-', x.lower()).strip('-')", ("Hello, World!", "hello-world"), ("  New_42", "new-42")),
    Task("json_pretty", "Serialize a dict as JSON with sorted keys and indent 2.",
         "json.dumps(x, sort_keys=True, indent=2)", ({"z": 1}, '{\n  "z": 1\n}'), ({"b": 1, "a": 2}, '{\n  "a": 2,\n  "b": 1\n}')),
    Task("semver_sort", "Sort plain major.minor.patch strings by numeric version ascending.",
         "sorted(x, key=lambda v: tuple(map(int, v.split('.'))))", (["1.10.0","1.2.0"], ["1.2.0","1.10.0"]), (["2.0.0","1.1.10","1.1.2"], ["1.1.2","1.1.10","2.0.0"])),
    Task("csv_stats", "Return min, max and sum as a list for a nonempty comma separated integer string.",
         "[f(list(map(int, x.split(',')))) for f in (min, max, sum)]", ("1,2,3", [1,3,6]), ("8,-2,0", [-2,8,6])),
    Task("word_count", "Count lowercase whitespace separated words into a dict, keeping punctuation.",
         "{w:x.lower().split().count(w) for w in x.lower().split()}", ("A b a", {"a":2,"b":1}), ("ok! ok!", {"ok!":2})),
    Task("dedupe", "Remove duplicates from a list of strings preserving first occurrence.",
         "list(dict.fromkeys(x))", (["b","a","b"], ["b","a"]), (["z","z","y","x"], ["z","y","x"])),
    Task("markdown_toc", "Return stripped heading titles for lines starting with one or more # then a space.",
         "[s.lstrip('#').strip() for s in x.splitlines() if re.match('^#+ ', s)]", ("# A\nbody\n## B",["A","B"]), ("#bad\n###  C ", ["C"])),
    Task("url_host", "Return the lowercase hostname of an absolute URL without port.",
         "urlsplit(x).hostname", ("https://EXAMPLE.org:443/a", "example.org"), ("http://a.test/x?q=1","a.test")),
    Task("hex_rgb", "Convert a #rrggbb color string into a list of three integers.",
         "[int(x[i:i+2],16) for i in (1,3,5)]", ("#00ff10",[0,255,16]), ("#FFA001",[255,160,1])),
    Task("json_flatten", "Flatten one level of nested dicts into dotted keys. Each outer value is a dict.",
         "{a+'.'+b:v for a,d in x.items() for b,v in d.items()}", ({"a":{"b":1}},{"a.b":1}), ({"c":{},"d":{"e":2,"f":3}},{"d.e":2,"d.f":3})),
    Task("line_diff", "Given two lists of strings, return sorted unique additions in the second.",
         "sorted(set(x[1])-set(x[0]))", ([["a"],["b","a"]],["b"]), ([[],["z","a","z"]],["a","z"])),
    Task("chunk_list", "Given [list, positive size], split list into consecutive groups including any short tail.",
         "[x[0][i:i+x[1]] for i in range(0,len(x[0]),x[1])]", ([[1,2,3],2],[[1,2],[3]]), ([[],3],[])),
    Task("html_escape", "Escape HTML including both quote types using html.escape.",
         "html.escape(x)", ("<b>&", "&lt;b&gt;&amp;"), ("'\"", "&#x27;&quot;")),
    Task("url_encode", "Percent encode a string as a single path segment including slashes and spaces.",
         "quote(x, safe='')", ("a/b c","a%2Fb%20c"), ("a+b","a%2Bb")),
    Task("key_index", "Index a list of dicts by string id, keeping entire last record for each id.",
         "{r['id']:r for r in x}", ([{"id":"a"}],{"a":{"id":"a"}}), ([{"id":"x"},{"id":"x","v":2}],{"x":{"id":"x","v":2}})),
    Task("snake_case", "Convert lowerCamelCase ASCII to lowercase with underscores before uppercase letters.",
         "re.sub('([A-Z])', r'_\\1', x).lower()", ("oneTwo","one_two"), ("xYZa","x_y_za")),
    Task("log_errors", "Extract stripped lines containing the exact substring ERROR in original order.",
         "[s.strip() for s in x.splitlines() if 'ERROR' in s]", ("INFO\n ERROR x ", ["ERROR x"]), ("error\nxERROR\ny",["xERROR"])),
    Task("file_types", "Return sorted unique lowercase final extensions without dot for filenames containing dots.",
         "sorted({s.rsplit('.',1)[1].lower() for s in x if '.' in s})", (["a.PY","b.py","c"],["py"]), (["a.tar.gz","x.C"],["c","gz"])),
    Task("prefix_find", "Given [words,prefix], list case sensitive prefix matches sorted ascending.",
         "sorted(w for w in x[0] if w.startswith(x[1]))", ([["cat","dog"],"c"],["cat"]), ([["za","z","Z"],"z"],["z","za"])),
    Task("mask_email", "Keep the first character of an email, append three stars and the full @domain.",
         "x[0]+'***@'+x.split('@')[1]", ("alice@test.org","a***@test.org"), ("x@a.b","x***@a.b")),
    Task("matrix_flip", "Transpose a rectangular list of lists into lists.",
         "[list(row) for row in zip(*x)]", ([[1,2],[3,4]],[[1,3],[2,4]]), ([[1,2,3]],[[1],[2],[3]])),
    Task("run_lengths", "Return consecutive character runs as lists [character, count] for a string.",
         "[[k,len(list(g))] for k,g in groupby(x)]", ("aaba",[["a",2],["b",1],["a",1]]), ("",[])),
    Task("median", "Return median of a nonempty numeric list using statistics.median.",
         "statistics.median(x)", ([4,2,3],3), ([7,1,4,2],3)),
    Task("checksum", "Return lowercase SHA256 hex digest of a UTF8 string using hashlib.",
         "hashlib.sha256(x.encode()).hexdigest()", ("abc","ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"), ("","e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855")),
    Task("query_dict", "Parse a URL query string without ? into a dict, keeping blanks and last duplicate.",
         "dict(parse_qsl(x, keep_blank_values=True))", ("a=1&b=",{"a":"1","b":""}), ("x=a&x=b+c",{"x":"b c"})),
    Task("sort_size", "Sort a list of records by numeric size descending, stable.",
         "sorted(x,key=lambda r:r['size'],reverse=True)", ([{"size":1},{"size":2}],[{"size":2},{"size":1}]), ([{"size":0},{"size":-1}],[{"size":0},{"size":-1}])),
    Task("trim_lines", "Strip both ends of each line and drop empty lines. Return a list.",
         "[s.strip() for s in x.splitlines() if s.strip()]", ("  a\n \nb ",["a","b"]), ("\t",[])),
    Task("merge_config", "Shallow merge two dicts given as a list, second wins.",
         "{**x[0],**x[1]}", ([{"a":1},{"a":2}],{"a":2}), ([{"b":0},{"c":3}],{"b":0,"c":3})),
    Task("timecode", "Format nonnegative integer seconds as zero padded HH:MM:SS.",
         "f'{x//3600:02d}:{x//60%60:02d}:{x%60:02d}'", (3661,"01:01:01"), (65,"00:01:05")),
    Task("base64_text", "Encode a UTF8 string as standard base64 text.",
         "base64.b64encode(x.encode()).decode()", ("hi","aGk="), ("abc","YWJj")),
    Task("tag_cloud", "Return sorted unique lowercase tags from a list of lists of strings.",
         "sorted({t.lower() for row in x for t in row})", ([["B","a"],["a"]],["a","b"]), ([[],["X","x"]],["x"])),
    Task("path_parts", "Split a slash separated path into nonempty components, discarding dot components.",
         "[s for s in x.split('/') if s and s!='.']", ("/a/./b/",["a","b"]), ("a//b/c",["a","b","c"])),
]

IMPORTS = """import base64, hashlib, html, json, re, statistics
from itertools import groupby
from urllib.parse import parse_qsl, quote, urlsplit
"""
CLI = '''"""Use a tool by name with one JSON argument, or pipe JSON to stdin."""
import json, runpy, sys
from pathlib import Path

root = Path(__file__).parent
tools = {p.stem:p for p in root.glob("*.py") if p.stem != "__main__"}
if len(sys.argv) == 1:
    print("Available tools\\n" + "\\n".join(sorted(tools)))
elif sys.argv[1] not in tools:
    raise SystemExit("Unknown tool")
else:
    data = json.loads(sys.argv[2]) if len(sys.argv) > 2 else json.load(sys.stdin)
    print(json.dumps(runpy.run_path(str(tools[sys.argv[1]]))["solve"](data)))
'''

# Only execute a small subset of Python. Rebuild the function from its AST,
# omitting decorators, defaults, annotations and any surrounding model text.
ALLOWED = set("abs all any bool dict enumerate filter float int len list map max min range reversed round set sorted str sum tuple zip base64 hashlib html json re statistics groupby parse_qsl quote urlsplit".split())
ATTRS = set("b64encode count decode dumps encode endswith escape findall fromkeys get hexdigest hostname items join keys lower lstrip match median replace rsplit rstrip search sha256 split splitlines startswith strip sub upper values".split())


def extract(text):
    blocks = re.findall(r"\x60{3}(?:python|py)?[ \t]*\r?\n(.*?)\x60{3}", text, re.S | re.I)
    return (blocks[0] if len(blocks) == 1 else text).strip()


def checked_function(source):
    tree = ast.parse(source)
    compile(tree, "<module>", "exec")
    if ast.get_docstring(tree) is not None:
        tree.body.pop(0)
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef):
        return
    fn = tree.body[0]
    if fn.name != "solve" or len(fn.args.args) != 1 or fn.args.args[0].arg != "x":
        return
    if ast.get_docstring(fn) is not None:
        fn.body.pop(0)
    if len(fn.body) != 1 or not isinstance(fn.body[0], ast.Return):
        return
    expr = fn.body[0]
    nodes = list(ast.walk(expr))
    local = {"x"} | {n.id for n in nodes if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
    local.update(n.arg for n in nodes if isinstance(n, ast.arg))
    for n in nodes:
        if isinstance(n, ast.Name) and n.id not in ALLOWED | local:
            return
        if isinstance(n, ast.Attribute) and n.attr not in ATTRS:
            return
        if isinstance(n, (ast.NamedExpr, ast.Yield, ast.YieldFrom, ast.Await, ast.Pow)):
            return
    return "def solve(x):\n    " + ast.unparse(expr) + "\n"


def verify(task, source, out, status):
    try:
        fn = checked_function(source)
    except (SyntaxError, ValueError, RecursionError):
        return status("SYNTAX ERR")
    if not fn:
        return status("REJECTED")
    module = f'"""{task.spec}"""\n{IMPORTS}\n{fn}\nif __name__ == "__main__":\n'
    for x, expected in (task.example, task.extra):
        module += f"    assert solve({x!r}) == {expected!r}\n"
    compile(module, "<tool>", "exec")
    status("SYNTAX OK")
    candidate = out / (task.name + ".candidate")
    candidate.write_text(module, encoding="utf8")
    try:
        result = subprocess.run([sys.executable, "-I", "-S", "-B", candidate.name],
                                cwd=out, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                stderr=subprocess.DEVNULL, timeout=6)
        if result.returncode:
            return status("TEST FAIL")
        candidate.rename(out / (task.name + ".py"))
        status("TESTS PASS")
    except subprocess.TimeoutExpired:
        status("TIMEOUT")


def prompt(task):
    return (f"Tool {task.name}. Write only def solve(x): followed by a single return expression. "
            "Python 3.10. No imports, tests or commentary. Comprehensions and lambdas OK. "
            f"Already available:\n{IMPORTS}{task.spec}\n"
            f"Example: solve({task.example[0]!r}) == {task.example[1]!r}")


class FixtureServer(ThreadingHTTPServer):
    request_queue_size = 64
    daemon_threads = True


class Fixture(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        if self.path != "/v1/chat/completions":
            return self.send_error(404)
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        task = next((t for t in TASKS if prompt(t) == req["messages"][-1]["content"]), None)
        if not task or req["stream"] is not True:
            return self.send_error(400)
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        self.server.ready.wait(timeout=12)
        code = "\x60\x60\x60python\ndef solve(x):\n    return " + task.expr + "\n\x60\x60\x60"
        units = re.findall(r"\w+|[^\w]", code)
        parts = units[:req["max_tokens"]]
        for i, s in enumerate(parts):
            data = {"choices":[{"delta":{"content":s}}], "timings":{"predicted_n":i+1}}
            self.wfile.write(b"data: " + json.dumps(data).encode() + b"\r\n\r\n")
            self.wfile.flush()
            time.sleep(0.016)
        end = {"choices":[{"delta":{}, "finish_reason":"stop" if parts == units else "length"}],
               "usage":{"completion_tokens":len(parts)}}
        self.wfile.write(b"data: " + json.dumps(end).encode() + b"\n\ndata: [DONE]\n\n")


@contextlib.contextmanager
def mock_server(n):
    with FixtureServer(("127.0.0.1", 0), Fixture) as server:
        server.ready = threading.Barrier(n)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}"
        finally:
            server.shutdown()
            thread.join()


def sse(response):
    lines = []
    for line in response:
        line = line.decode("utf8").rstrip("\r\n")
        if line.startswith("data:"):
            lines.append(line[5:].lstrip())
        elif not line and lines:
            yield "\n".join(lines)
            lines.clear()
    if lines:
        yield "\n".join(lines)


def stream(url, task, args, emit):
    addr = urlsplit(url)
    client = http.client.HTTPSConnection if addr.scheme == "https" else http.client.HTTPConnection
    path = addr.path.rstrip("/")
    if not path.endswith("/chat/completions"):
        path += "/chat/completions" if path.endswith("/v1") else "/v1/chat/completions"
    payload = dict(model=args.model, messages=[dict(role="user", content=prompt(task))],
                   temperature=0, stream=True, max_tokens=args.max_tokens,
                   stream_options={"include_usage":True}, timings_per_token=True,
                   return_tokens=True, chat_template_kwargs={"enable_thinking":False})
    chunks = []
    count = None
    source = "pending"
    truncated = False
    with contextlib.closing(client(addr.hostname, addr.port, timeout=args.timeout)) as conn:
        conn.request("POST", path, json.dumps(payload), {"Content-Type":"application/json",
                                                        "Accept":"text/event-stream"})
        with conn.getresponse() as response:
            if response.status != 200:
                raise ValueError("HTTP")
            for data in sse(response):
                if data.strip() == "[DONE]":
                    if not chunks or truncated:
                        raise ValueError("incomplete")
                    return "".join(chunks)
                event = json.loads(data)
                if "error" in event:
                    raise ValueError("server")
                choice = (event.get("choices") or [{}])[0]
                delta = choice.get("delta") or {}
                content = delta.get("content") or ""
                if content:
                    chunks.append(content)
                truncated |= choice.get("finish_reason") not in (None, "stop")
                usage = (event.get("usage") or {}).get("completion_tokens")
                predicted = (event.get("timings") or {}).get("predicted_n")
                ids = event.get("tokens") or choice.get("tokens") or delta.get("tokens")
                probs = (choice.get("logprobs") or {}).get("content")
                if usage is not None:
                    count, source = usage, "usage"
                elif predicted is not None:
                    count, source = predicted, "timings"
                elif (ids or probs) and source != "unavailable":
                    count, source = (count or 0) + len(ids or probs), "ids" if ids else "logprobs"
                elif content or delta.get("reasoning_content"):
                    count, source = None, "unavailable"
                if count is not None and (type(count) is not int or count < 0):
                    raise ValueError("bad count")
                emit(count, source, bool(content or delta.get("reasoning_content")))
    raise ValueError("missing terminator")


ERRORS = {"REJECTED","SYNTAX ERR","TEST FAIL","TIMEOUT","STREAM ERR","BUILD ERR"}
DONE = ERRORS | {"TESTS PASS"}


def new_trace(n, limit, mock, showcase):
    return dict(version=1, agents=n, limit=limit, mock=mock, showcase=showcase and not mock,
                names=[t.name for t in TASKS[:n]], events=[], peak_requests=0, end_us=0)


def build(args, url, trace, out, draw):
    n = trace["agents"]
    lock = threading.Lock()
    gate = threading.Barrier(n+1)
    active = 0

    def now():
        return (time.perf_counter_ns() - start) // 1000

    def worker(i):
        nonlocal active
        task = TASKS[i]
        row = dict(id=i, tokens=0, source="pending", chunks=0, generated=False, stop_us=0)

        def record(state, delta=False):
            stamp = now()
            if state == "REQUEST":
                row["start_us"] = stamp
            if state in ("GENERATED", "STREAM ERR"):
                row["stop_us"] = stamp
            trace["events"].append(dict(row, us=stamp, state=state, delta=delta))

        def emit(count, source, delta):
            with lock:
                row.update(tokens=count, source=source, chunks=row["chunks"] + int(delta))
                record("STREAMING", delta)

        def status(state):
            with lock:
                record(state)

        gate.wait()
        with lock:
            active += 1
            trace["peak_requests"] = max(active, trace["peak_requests"])
            record("REQUEST")
        try:
            text = stream(url, task, args, emit)
        except (OSError, ValueError, http.client.HTTPException, TypeError, KeyError, AttributeError, IndexError):
            with lock:
                active -= 1
                row["tokens"] = None
                record("STREAM ERR")
            return
        with lock:
            active -= 1
            row["generated"] = True
            record("GENERATED")
        try:
            verify(task, extract(text), out, status)
        except Exception:
            status("BUILD ERR")

    with ThreadPoolExecutor(n) as pool:
        jobs = [pool.submit(worker, i) for i in range(n)]
        start = time.perf_counter_ns()
        gate.wait()
        while not all(job.done() for job in jobs):
            if draw:
                with lock:
                    snapshot = dict(trace, events=trace["events"].copy())
                draw(snapshot, now())
            time.sleep(0.05)
        for job in jobs:
            job.result()
    trace["end_us"] = trace["events"][-1]["us"]


def header(t):
    n = t["agents"]
    if t["mock"]:
        return f"chonk.cpp v2.0  |  CPU MOCK  |  {n} Concurrent Agents  |  Fixture streams  |  Synthetic tokens"
    if t["showcase"]:
        return f"chonk.cpp v2.0 | NemoChonk-95B (Open GGUF) | {n} Concurrent Agents | 1x Consumer GPU | $0 API"
    return f"chonk.cpp v2.0  |  Developer toolkit  |  {n} Concurrent Agents  |  Live chat completions"


def rows(t):
    return [dict(id=i, state="QUEUED", tokens=0, start_us=0, stop_us=0,
                 chunks=0, generated=False) for i in range(t["agents"])]


def metrics(rs, us):
    n = len(rs)
    elapsed = us / 1e6
    wall = max(r["stop_us"] for r in rs) / 1e6 if all(r["stop_us"] for r in rs) else elapsed
    total = None if any(r["tokens"] is None for r in rs) else sum(r["tokens"] for r in rs)
    rate = total / wall if total is not None and wall else None
    return dict(generated=sum(r["generated"] for r in rs),
                passed=sum(r["state"] == "TESTS PASS" for r in rs),
                errors=sum(r["state"] in ERRORS for r in rs),
                completed=sum(r["state"] in DONE for r in rs),
                elapsed=elapsed, generation=wall, tokens=total,
                rate=rate, avg=rate/n if rate is not None else None)


def fmt(value):
    return "n/a" if value is None else f"{value:.1f}"


def details(r, us, limit):
    count = r["tokens"]
    dt = ((r["stop_us"] or us) - r["start_us"]) / 1e6
    value = f"{count}t" if count is not None else str(r["chunks"])+"d"
    speed = fmt(count/dt if count is not None and dt > 0 else None)
    progress = 1 if r["generated"] else min(1, (count or 0)/limit)
    return value, speed, progress


def tint(state):
    if state in ERRORS:
        return 1
    if state == "TESTS PASS":
        return 2
    if state in ("GENERATED","SYNTAX OK"):
        return 3
    return 4 if state == "STREAMING" else 0


PALETTE = ("#91a5bf","#ff7486","#54edb9","#ffca72","#69caff")
INK = "#eff6ff"


def terminal(t, us):
    def paint(text, color=INK):
        rgb = ";".join(str(int(color[i:i+2], 16)) for i in (1,3,5))
        return f"\033[38;2;{rgb}m{text}\033[0m"

    rs = rows(t)
    for e in t["events"]:
        rs[e["id"]] = e
    m = metrics(rs, us)
    n = len(rs)
    lines = ["", paint("  "+header(t), PALETTE[4]), "",
             paint("  PYTHON TOOLKIT     /     STREAM  >  COMPILE  >  TEST                 t = tokens    d = deltas    rates in tok/s", PALETTE[0]), ""]
    for j in range(0, n, 4):
        names, info = [], []
        for r in rs[j:j+4]:
            i, state = r["id"], r["state"]
            color = PALETTE[tint(state)]
            val, speed, frac = details(r, us, t["limit"])
            bar = "#" * int(frac*6)
            names.append(paint(f"  {i+1:02} {t['names'][i]:<14}") + paint(f"{state:<10}",color))
            info.append(paint(f"     {bar:.<6} {val:>5} {speed:>7}    "[:29],color))
        lines.extend(["".join(names),"".join(info),""])
    lines.extend([paint(f"  OUTPUT  {fmt(m['rate'])} tok/s      AVG  {fmt(m['avg'])} tok/s per agent      WALL  {m['elapsed']:.2f}s", PALETTE[4]),"",
                  paint(f"  Completed: {m['completed']}/{n}     Pass: {m['passed']}/{n}     Errors: {m['errors']}     Generated: {m['generated']}/{n}", PALETTE[1 if m["errors"] else 2])])
    return "\n".join(lines)


def replay(t):
    """Render only changed cells, sampled at 60 Hz. Never embed server text."""
    n = t["agents"]
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="100%" height="100%" viewBox="0 0 1600 900" font-family="Consolas, DejaVu Sans Mono, monospace">',
           '<rect width="1600" height="900" fill="#080e19"/>']

    def label(x, y, s, size=18, color=INK, bold=False):
        return f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" font-weight="{700 if bold else 400}">{html.escape(s)}</text>'

    def box(x, y, w, h, color, radius=3):
        return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{radius}" fill="{color}"/>'

    svg.append(label(36, 44, header(t), 24, PALETTE[4], True))
    svg.append(label(36, 82, "PYTHON TOOLKIT    /    STREAM  >  COMPILE  >  TEST", 18, PALETTE[0]))
    svg.append(label(1040, 82, "t = tokens    d = deltas    rates in tok/s", 18, PALETTE[0]))
    height = 632 // (n//4)
    points = []
    for i, name in enumerate(t["names"]):
        x = 36 + i%4 * 385
        y = 105 + i//4 * height
        svg.append(box(x, y, 373, height-8, "#121e30", 7))
        y += (height-79)//2
        points.append((x,y))
        svg.append(label(x+14,y+28,f"{i+1:02}",16,PALETTE[0]))
        svg.append(label(x+47,y+28,name,21,INK,True))
        svg.append(box(x+15,y+48,116,6,"#2c4059"))
    for j, title in enumerate(("OUTPUT tok/s","AVG tok/s","WALL SEC","COMPLETED","PASS","ERRORS")):
        svg.append(label(38+j*258, 791, title, 19, PALETTE[0]))
    svg.append(box(36, 752, 1528, 2, "#2c4059"))

    def cell(r, us):
        x, y = points[r["id"]]
        val, speed, frac = details(r, us, t["limit"])
        color = PALETTE[tint(r["state"])]
        return (label(x+244,y+27,r["state"],18,color,True)
                + box(x+15,y+48,round(frac*116),6,color)
                + label(x+151,y+57,val,18,color)
                + label(x+239,y+57,speed+" t/s",18,color))

    def footer(rs, us):
        m = metrics(rs,us)
        values = [fmt(m["rate"]), fmt(m["avg"]), f"{m['elapsed']:.2f}",
                  f"{m['completed']}/{n}", f"{m['passed']}/{n}", str(m["errors"])]
        colors = [PALETTE[4],INK,INK,INK,PALETTE[2],PALETTE[1 if m["errors"] else 2]]
        return "".join(label(36+j*258,849,v,42,colors[j],True) for j,v in enumerate(values))

    # Coalesce events within a display frame, keeping every arrival in JSON.
    frames = {}
    for e in t["events"]:
        frames.setdefault((e["us"]*60+999999)//1000000, []).append(e)
    rs = rows(t)
    tracks = [[(0,cell(r,0))] for r in rs] + [[(0,footer(rs,0))]]
    # Keep wall time moving during prompt processing and verification.
    for tick in range(0, (t["end_us"]*60)//1000000, 6):
        frames.setdefault(tick, [])
    for tick, events in sorted(frames.items()):
        us = min(t["end_us"], round(tick*1e6/60))
        for e in events:
            rs[e["id"]] = e
        changed = {e["id"] for e in events}
        if tick % 6 == 0:
            changed.update(r["id"] for r in rs if r["state"] == "STREAMING")
        for i in sorted(changed):
            tracks[i].append((tick,cell(rs[i],us)))
        if tick:
            tracks[-1].append((tick,footer(rs,us)))
    for track in tracks:
        for j, (tick, body) in enumerate(track):
            end = f' end="{track[j+1][0]/60:.6f}s"' if j+1 < len(track) else ""
            svg.append(f'<g visibility="hidden"><set attributeName="visibility" to="visible" begin="{tick/60:.6f}s"{end}/>{body}</g>')
    svg.append("</svg>")
    return "\n".join(svg)


def page(svg):
    return ('<!doctype html><meta charset="utf-8"><title>chonk.cpp | Swarm replay</title>'
            '<style>body{background:#080e19;margin:0;display:grid;place-items:center;height:100vh}'
            'svg{width:min(100vw,177.7778vh);height:auto}</style>' + svg +
            '<script>const s=document.querySelector("svg");s.setCurrentTime(0);'
            's.onclick=()=>s.setCurrentTime(0);onkeydown=e=>{if(e.key===" ")'
            's.animationsPaused()?s.unpauseAnimations():s.pauseAnimations()}</script>')


def prepare(args):
    out = args.out_dir.resolve()
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise ValueError("Choose an empty output directory")
    reserved = {out / (t.name+ext) for t in TASKS for ext in (".py",".candidate")}
    reserved.update((out / "__main__.py", out / "trace.json", out))
    for dest in (args.export_replay, args.export_svg):
        if dest:
            if dest.exists() or dest.resolve() in reserved:
                raise ValueError("Choose fresh export filenames")
            reserved.add(dest.resolve())
            dest.parent.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, add_help=False)
    p.add_argument("-h", "--help", action="help")
    p.add_argument("--url", default="http://127.0.0.1:8080")
    p.add_argument("--model", default="NemoChonk-95B")
    p.add_argument("--agents", choices=(8,16,32), type=int, default=32)
    p.add_argument("--max-tokens", type=int, default=160)
    p.add_argument("--timeout", type=int, default=90)
    p.add_argument("--out-dir", type=Path, default=Path("toolkit"))
    p.add_argument("--export-replay", type=Path)
    p.add_argument("--export-svg", type=Path)
    p.add_argument("--mock-server", action="store_true", help="Use only CPU loopback fixtures")
    p.add_argument("--showcase", action="store_true", help="Confirm local NemoChonk GGUF on one consumer GPU with no API fee")
    args = p.parse_args()
    if args.timeout < 1 or args.max_tokens < 1:
        p.error("Positive timeout and token limit required")
    if not args.mock_server:
        addr = urlsplit(args.url)
        if addr.scheme not in ("http","https") or not addr.hostname or addr.username:
            p.error("Use an HTTP server address without credentials")
    try:
        out = prepare(args)
    except (ValueError, OSError):
        print("Use an empty writable output folder and fresh export filenames.")
        return 2
    n = args.agents
    trace = new_trace(n, args.max_tokens, args.mock_server, args.showcase)
    size = shutil.get_terminal_size()
    live = sys.stdout.isatty() and size.columns >= 120 and size.lines >= 36
    if live and os.name == "nt":
        os.system("")  # Enable ANSI handling in the current console.

    def draw(t, us):
        print("\033[H" + terminal(t,us).replace("\n","\033[K\n") + "\033[J", end="", flush=True)

    if live:
        print("\033[2J\033[?25l", end="")
    else:
        print(header(trace), flush=True)
    try:
        with mock_server(n) if args.mock_server else contextlib.nullcontext(args.url) as url:
            build(args, url, trace, out, draw if live else None)
        if live:
            draw(trace, trace["end_us"])
    finally:
        if live:
            print("\033[?25h")
    rs = rows(trace)
    for e in trace["events"]:
        rs[e["id"]] = e
    m = trace["summary"] = metrics(rs, trace["end_us"])
    (out / "trace.json").write_text(json.dumps(trace, indent=2), encoding="utf8")
    (out / "__main__.py").write_text(CLI, encoding="utf8")
    if args.export_svg or args.export_replay:
        svg = replay(trace)
        if args.export_svg:
            args.export_svg.write_text(svg, encoding="utf8")
        if args.export_replay:
            args.export_replay.write_text(page(svg), encoding="utf8")
    tag = "MOCK " if args.mock_server else ""
    print(f"{tag}{m['generated']}/{n} generated, {m['passed']}/{n} syntax+tests passed, "
          f"{fmt(m['rate'])} aggregate output tok/s in {m['generation']:.3f}s")
    print(f"With tests {m['elapsed']:.3f}s | Errors: {m['errors']} | Peak client requests: {trace['peak_requests']}")
    for r in rs:
        if r["state"] in ERRORS:
            print(trace["names"][r["id"]], r["state"])
    return int(m["passed"] != n)


if __name__ == "__main__":
    raise SystemExit(main())
