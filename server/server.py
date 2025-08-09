import json
import os
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import urlparse
from ocr import OCRNeuralNetwork

PORT = 8000
os.makedirs("weights", exist_ok=True)

nn = OCRNeuralNetwork()
nn.load()

class Handler(BaseHTTPRequestHandler):
    def _send_file(self, filename):
        try:
            with open(filename, "rb") as f:
                self.send_response(200)
                if filename.endswith(".html"):
                    self.send_header("Content-Type", "text/html")
                elif filename.endswith(".js"):
                    self.send_header("Content-Type", "application/javascript")
                else:
                    self.send_header("Content-Type", "application/octet-stream")
                self.end_headers()
                self.wfile.write(f.read())
        except FileNotFoundError:
            self.send_error(404, f"File not found: {filename}")

    def log_message(self, format, *args):
        # friendlier logging
        print(f"[{self.address_string()}] {self.requestline}")

    def do_GET(self):
        path = urlparse(self.path).path
        if path in ("/", "/ocr.html"):
            self._send_file("ocr.html")
        elif path == "/ocr.js":
            self._send_file("ocr.js")
        else:
            self.send_error(404, "Not found")

    def do_POST(self):
        path = urlparse(self.path).path
        length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(length) if length else b"{}"
        data = json.loads(body or "{}")

        try:
            if path == "/train":
                arr = data.get("trainArray")
                if not arr:
                    self.send_error(400, "Missing trainArray")
                    return
                print(f"🟡 Training batch size: {len(arr)}")
                nn.train(arr)
                nn.save()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps({"ok": True, "type": "train"}).encode())
                return

            if path == "/test":
                img = data.get("image")
                if img is None:
                    self.send_error(400, "Missing image")
                    return
                result = int(nn.predict(img))
                print(f"🟢 Predicted: {result}")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps({"ok": True, "type": "test", "result": result}).encode())
                return

            self.send_error(404, "Not found")
        except Exception as e:
            self.send_response(500)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({"ok": False, "error": str(e)}).encode())
            print("❌ Error:", e)

if __name__ == "__main__":
    server = HTTPServer(("localhost", PORT), Handler)
    print(f"🧠 Server running at http://localhost:{PORT} ...")
    server.serve_forever()