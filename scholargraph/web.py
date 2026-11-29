"""Loopback-only HTTP application with bounded JSON requests and no client-side secrets."""
from __future__ import annotations

import json
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import unquote, urlsplit

from .common import config, load_env, read_json
from .generation import ModelError, ask
from .intent_understanding import bind_intent, understand


def allowed_origin(origin, host, port):
    valid_hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
    return host in valid_hosts and (not origin or origin in {"http://" + h for h in valid_hosts})


def make_handler(retriever, port):
    root = retriever.root
    lock = threading.Lock()
    assets = {"/": ("index.html", "text/html; charset=utf-8"), "/app.css": ("app.css", "text/css; charset=utf-8"), "/app.js": ("app.js", "text/javascript; charset=utf-8"), "/favicon.svg": ("favicon.svg", "image/svg+xml")}

    class Handler(BaseHTTPRequestHandler):
        server_version = "ScholarGraph/2.0"

        def send(self, body, content_type="application/json; charset=utf-8", status=200):
            if not isinstance(body, bytes):
                body = json.dumps(body, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Security-Policy", "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'")
            self.end_headers()
            self.wfile.write(body)

        def valid_host(self):
            return allowed_origin(self.headers.get("Origin"), self.headers.get("Host"), port)

        def do_GET(self):
            if not self.valid_host():
                return self.send({"error": "Untrusted request origin"}, status=403)
            path = urlsplit(self.path).path
            if path in assets:
                name, content_type = assets[path]
                return self.send((root / "web" / name).read_bytes(), content_type)
            if path == "/api/status":
                manifest = read_json(root / config(root)["corpus_dir"] / "corpus_manifest.json")
                load_env(root / ".env")
                return self.send({"stats": {k: manifest[k] for k in ("papers", "papers_with_abstract", "papers_with_fulltext", "chunks", "concepts", "alignment_edges")},
                                  "encoder": retriever.backend, "llm_configured": bool(os.getenv("LLM_API_KEY") or os.getenv("DEEPSEEK_API_KEY") or os.getenv("OPENAI_API_KEY")),
                                  "llm_model": os.getenv("LLM_MODEL", "deepseek-flash"), "candidate_budget": retriever.cfg["candidate_budget"],
                                  "default_search_method": "optimized" if retriever.backend == "sbert" and (root / "search_profile.json").exists() else "graph"})
            if path == "/api/experiments":
                summary = root / "results/research" / retriever.backend / "summary.json"
                result = read_json(summary) if summary.exists() else {"pending": True}
                external = root / "results/benchmarks/cisi/summary.json"
                if external.exists():
                    result["external_benchmark"] = read_json(external)
                result["optimization"] = {name: read_json(root / "results/optimization" / name / "summary.json")
                                          for name in ("dev", "regression", "confirmation", "cisi")
                                          if (root / "results/optimization" / name / "summary.json").exists()}
                return self.send(result)
            if path == "/api/examples":
                cases = read_json(root / "data/research/qa_queries.json")
                return self.send({"examples": [{"id": c["id"], "question": c["question"],
                     "available": (root / "results/research/sbert/qa" / (c["id"] + "_graph.json")).exists()} for c in cases]})
            if path.startswith("/api/paper/") and path.endswith("/pdf"):
                pid = path.split("/")[3]
                paper = retriever.paper_map.get(pid)
                if paper and paper.get("fulltext_file"):
                    return self.send((root / paper["fulltext_file"]).read_bytes(), "application/pdf")
                return self.send({"error": "No preserved full text for this paper"}, status=404)
            return self.send({"error": "Not found"}, status=404)

        def do_POST(self):
            if not self.valid_host():
                return self.send({"error": "Untrusted request origin"}, status=403)
            if self.headers.get("Content-Type", "").split(";")[0].strip() != "application/json":
                return self.send({"error": "Expected application/json"}, status=415)
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= 32768:
                    return self.send({"error": "Request body size must be 1..32768 bytes"}, status=413)
                body = json.loads(self.rfile.read(size))
                if not isinstance(body, dict) or not isinstance(body.get("query"), str) or not 1 <= len(body["query"].strip()) <= 1000:
                    raise ValueError("Enter a question of 1..1000 characters")
                path = urlsplit(self.path).path
                with lock:
                    intent_mode = body.get("intent_mode", "rules")
                    intent_llm_mode = body.get("intent_llm_mode", "auto")
                    if intent_mode not in ("rules", "llm") or intent_llm_mode not in ("auto", "live", "replay"):
                        raise ValueError("Invalid intent mode or intent LLM mode")
                    if path == "/api/search":
                        default = "optimized" if retriever.backend == "sbert" and (root / "search_profile.json").exists() else "graph"
                        active = bind_intent(retriever, body["query"], mode=intent_mode, llm_mode=intent_llm_mode)
                        result = active.search(body["query"], method=body.get("method", default), top_k=10)
                        result["evidence"] = retriever.evidence(result)
                        if body.get("compare"):
                            baseline = active.search(body["query"], method="hybrid", top_k=10)
                            result["comparison"] = {k: v for k, v in baseline.items() if k != "all_candidates"}
                        result.pop("all_candidates", None)
                    elif path == "/api/ask":
                        if body.get("saved"):
                            if intent_mode != "rules":
                                raise ValueError("保存的问答示例采用规则解析；请切回规则模式，或关闭保存模式后使用 LLM 意图识别。")
                            case = next((c for c in read_json(root / "data/research/qa_queries.json") if c["question"] == body["query"].strip()), None)
                            method = body.get("method", "graph")
                            if not case or method not in ("graph", "hybrid"):
                                raise ValueError("当前问题没有该方法的保存示例；请选择示例问题与图谱增强/混合检索，或关闭保存模式后生成。")
                            saved = root / "results/research/sbert/qa" / (case["id"] + "_" + method + ".json")
                            if not saved.exists():
                                raise ValueError("Saved example has not been generated")
                            result = read_json(saved)
                            if any(s["chunk_id"] not in retriever.chunk_map or s["text"] != retriever.chunk_map[s["chunk_id"]]["text"] for s in result["sources"]):
                                raise ValueError("Saved example evidence differs from the current corpus")
                            result["generation"]["replayed"] = True
                            result["generation"]["recorded_demo"] = True
                        else:
                            active = bind_intent(retriever, body["query"], mode=intent_mode, llm_mode=intent_llm_mode)
                            result = ask(active, body["query"], method=body.get("method", "graph"))
                    elif path == "/api/intent":
                        result = {"query": body["query"], "intent": understand(retriever, body["query"],
                                  mode=intent_mode, llm_mode=intent_llm_mode)}
                    else:
                        return self.send({"error": "Not found"}, status=404)
                return self.send(result)
            except (ValueError, ModelError) as exc:
                return self.send({"error": str(exc)}, status=400)
            except Exception:
                return self.send({"error": "Request failed; check the local server and data configuration"}, status=500)

        def log_message(self, format, *args):
            # Paths/status only. Never log prompts, evidence, credentials or request bodies.
            print("HTTP " + format % args, flush=True)

    return Handler


def serve(retriever, port=8765):
    if not 1024 <= port <= 65535:
        raise ValueError("Port must be 1024..65535")
    server = ThreadingHTTPServer(("127.0.0.1", port), make_handler(retriever, port))
    print(f"ScholarGraph running at http://127.0.0.1:{port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
