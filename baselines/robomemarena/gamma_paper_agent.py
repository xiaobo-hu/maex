"""共享 SAM3 和 Qwen writer，按 GAMMA 回合隔离机械核验与事件记忆。"""

import argparse
import json
import os
import re
import traceback
from contextlib import suppress
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock
from time import monotonic

from PIL import Image


@dataclass
class Episode:
    """管理单回合的原生状态和逐次写入记录。"""

    identifier: str
    log_path: Path
    writer_limit: int
    state: dict = field(default_factory=dict)
    writer_calls: int = 0
    lock: Lock = field(default_factory=Lock)

    def record(self, entry):
        """流式保存 GAMMA 的事件、机械核验和模型响应。"""
        with self.log_path.open("a") as output:
            output.write(json.dumps({"at": monotonic(), **entry}, ensure_ascii=False) + "\n")
        if entry["kind"] == "writer_request":
            self.writer_calls += 1


def serve(port, workbench, experiment, observer_port):
    """在共享检测器上服务同一工作池的独立回合。"""
    os.environ["GAMMA_WRITER_URL"] = f"http://127.0.0.1:{observer_port}/v1"
    os.environ["GAMMA_WRITER_MODEL"] = experiment["observer"]["id"]
    # Writer 的输出是短事件，保留原生上限并遵守共享的更高上限。
    os.environ["GAMMA_WRITER_TOKENS"] = str(min(experiment["budgets"]["observer_tokens"], 200))
    os.environ["GAMMA_WRITER_TIMEOUT"] = str(experiment["budgets"]["observer_timeout_s"])
    os.environ["GAMMA_WRITER_RETRIES"] = "0"
    import rma_agent_server as gamma

    gamma.detect([Image.new("RGB", (256, 256))] * 3, [("cookie box", "cookies")])
    sessions = {}
    sessions_lock = Lock()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def respond(self, payload, code=200):
            data = json.dumps(payload).encode()
            self.send_response(code)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            self.respond({"model": experiment["observer"]["id"], "detector": "SAM3", "ok": True})

        def do_POST(self):
            req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            lane = int(req["lane"])
            identifier = req["id"]
            try:
                if self.path == "/reset":
                    directory = Path(req["run_dir"]).resolve()
                    if workbench not in directory.parents or len(directory.relative_to(workbench).parts) != 2:
                        raise ValueError("GAMMA episode directory is outside the run")
                    if not re.fullmatch("[0-9a-f]{32}", identifier):
                        raise ValueError("invalid episode identifier")
                    episode = Episode(identifier, directory / "gamma_ticks.jsonl",
                                      experiment["budgets"]["observer_calls"])
                    output = gamma.reset(req, episode.state, episode.record)
                    with sessions_lock:
                        sessions[lane] = episode
                else:
                    with sessions_lock:
                        episode = sessions[lane]
                    if episode.identifier != identifier:
                        raise ValueError("GAMMA request does not match the current episode")
                    with episode.lock:
                        if self.path == "/tick":
                            output = gamma.tick(req, episode.state, episode.record,
                                                write_events=episode.writer_calls < episode.writer_limit)
                        elif self.path == "/end":
                            episode.record({"kind": "end", "success": req["success"], "j": episode.state["j"],
                                            "bank": episode.state["bank"], "writer_calls": episode.writer_calls})
                            with sessions_lock:
                                if sessions.get(lane) is episode:
                                    del sessions[lane]
                            output = {"ok": True}
                        else:
                            raise ValueError("unknown GAMMA request")
                self.respond(output)
            except (BrokenPipeError, ConnectionResetError):
                pass
            except Exception as error:
                traceback.print_exc()
                with suppress(OSError):
                    self.respond({"error_type": type(error).__name__}, 500)

    ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--observer-port", type=int, required=True)
    args = parser.parse_args()
    config = json.loads((args.root / "provenance/experiment.json").read_text())
    serve(args.port, (args.root / "runs").resolve(), config, args.observer_port)
