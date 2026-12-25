"""Serve the approved student-risk model using SageMaker's HTTP contract.

Adapted from the workshop's src/serve.py (rav94/sagemaker-ai-signal-to-action-workshop,
MIT licence; see THIRD_PARTY_NOTICES.md). Kept from the workshop: the plain HTTP server,
GET /ping, POST /invocations, body-size and timeout limits, JSON errors, and reading
model-version.txt at start-up. Changed: the prediction logic comes from inference.py
(student features in; risk, top factors and modelVersion out).

SageMaker starts the serving image as "serve.py serve" and expects port 8080.
Laptop:  python src/ml/serve.py serve --model-dir models --port 8080
"""
import argparse
import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import inference

MAX_REQUEST_BYTES = 131_072      # room for the 100-student maximum in inference.py


def startup_probe(meta):
    """One made-up student, so a broken model fails at start-up rather than on the first request."""
    record = {c: "probe" for c in meta["categorical"]}
    record.update({c: 0 for c in meta["numeric"]})
    return {"instances": [record]}


def predict(bundle, body):
    frame = inference.input_fn(body, "application/json")
    result, _ = inference.output_fn(inference.predict_fn(frame, bundle), "application/json")
    return json.loads(result)


class InferenceHandler(BaseHTTPRequestHandler):
    def respond(self, status, result):
        body = json.dumps(result).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/ping":
            self.respond(200, {"status": "ok"})
        else:
            self.respond(404, {"error": "unknown route"})

    def do_POST(self):
        if self.path != "/invocations":
            self.respond(404, {"error": "unknown route"})
            return
        if self.headers.get_content_type() != "application/json":
            self.respond(415, {"error": "Content-Type must be application/json"})
            return
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= MAX_REQUEST_BYTES:
                raise ValueError
        except ValueError:
            self.respond(400, {"error": "invalid JSON body length"})
            return

        self.connection.settimeout(5)
        try:
            body = self.rfile.read(size)
        except TimeoutError:
            self.respond(408, {"error": "request body timed out"})
            return
        try:
            result = predict(self.server.bundle, body)
        except (ValueError, RecursionError) as error:
            # Bad JSON and failed checks (missing field, score above 100, ...) are the caller's fault.
            self.respond(400, {"error": str(error)})
            return
        self.respond(200, result)

    def log_request(self, code="-", size="-"):
        # Status and method only: request bodies are never written to the logs.
        print(json.dumps({"status": code, "method": self.command, "path": self.path}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["serve"])
    parser.add_argument("--bind", default="0.0.0.0")
    parser.add_argument("--port", default=8080, type=int)
    parser.add_argument("--model-dir", type=Path,
                        default=Path(os.getenv("MODEL_DIR", "/opt/ml/model")))
    args = parser.parse_args()

    # SageMaker unpacks the approved, access-controlled model.tar.gz here before start-up.
    bundle = inference.model_fn(str(args.model_dir))
    version = (args.model_dir / "model-version.txt").read_text().strip()
    if not version:
        raise ValueError("model-version.txt must contain a release label")
    os.environ["MODEL_VERSION"] = version
    predict(bundle, json.dumps(startup_probe(bundle["meta"])))
    print(json.dumps({"status": "ready", "modelVersion": version}))

    with ThreadingHTTPServer((args.bind, args.port), InferenceHandler) as server:
        server.bundle = bundle
        server.serve_forever()


if __name__ == "__main__":
    main()
