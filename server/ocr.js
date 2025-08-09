const ocrDemo = {
  canvas: null,
  ctx: null,

  status(msg) {
    const el = document.getElementById("status");
    if (el) el.textContent = msg || "";
  },

  initCanvas() {
    this.canvas = document.getElementById("canvas");
    this.ctx = this.canvas.getContext("2d");

    // white background
    this.ctx.fillStyle = "white";
    this.ctx.fillRect(0, 0, this.canvas.width, this.canvas.height);

    let drawing = false;
    const start = () => { drawing = true; };
    const stop  = () => { drawing = false; };
    const draw  = (e) => {
      if (!drawing) return;
      const rect = this.canvas.getBoundingClientRect();
      const x = (e.clientX ?? e.touches?.[0]?.clientX) - rect.left;
      const y = (e.clientY ?? e.touches?.[0]?.clientY) - rect.top;
      this.ctx.fillStyle = "black";
      this.ctx.beginPath();
      this.ctx.arc(x, y, 6, 0, Math.PI*2);
      this.ctx.fill();
    };

    // mouse
    this.canvas.addEventListener("mousedown", start);
    this.canvas.addEventListener("mouseup", stop);
    this.canvas.addEventListener("mouseleave", stop);
    this.canvas.addEventListener("mousemove", draw);

    // touch
    this.canvas.addEventListener("touchstart", (e) => { e.preventDefault(); start(); });
    this.canvas.addEventListener("touchend",   (e) => { e.preventDefault(); stop();  });
    this.canvas.addEventListener("touchmove",  (e) => { e.preventDefault(); draw(e); });

    document.getElementById("btn-reset").addEventListener("click", () => this.reset());
    document.getElementById("btn-train").addEventListener("click", () => this.train());
    document.getElementById("btn-test").addEventListener("click", () => this.test());
  },

  reset() {
    this.ctx.fillStyle = "white";
    this.ctx.fillRect(0, 0, this.canvas.width, this.canvas.height);
    this.status("Canvas cleared.");
  },

  // IMPORTANT: convert Uint8ClampedArray -> real Array for JSON
  rgbaFlat() {
    const data = this.ctx.getImageData(0, 0, 200, 200).data; // Uint8ClampedArray
    return Array.from(data); // makes it a plain JS array
  },

  async train() {
    const digitStr = document.getElementById("digit").value.trim();
    const digit = parseInt(digitStr, 10);
    if (Number.isNaN(digit) || digit < 0 || digit > 9) {
      alert("Enter a digit 0–9 before training.");
      return;
    }
    this.status("Training…");
    try {
      const res = await fetch("/train", {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify({
          trainArray: [{ input: this.rgbaFlat(), output: [digit] }]
        })
      });
      const data = await res.json();
      if (data.ok) {
        this.status("Trained 1 sample. Keep adding more samples for better accuracy.");
      } else {
        const msg = "Training failed: " + (data.error || "unknown error");
        this.status(msg); alert(msg);
      }
    } catch (err) {
      const msg = "Training failed: " + err;
      this.status(msg); alert(msg);
    }
  },

  async test() {
    this.status("Testing…");
    try {
      const res = await fetch("/test", {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify({ image: this.rgbaFlat() })
      });
      const data = await res.json();
      if (data.ok) {
        const msg = "Prediction: " + data.result;
        this.status(msg); alert(msg);
      } else {
        const msg = "Test failed: " + (data.error || "unknown error");
        this.status(msg); alert(msg);
      }
    } catch (err) {
      const msg = "Test failed: " + err;
      this.status(msg); alert(msg);
    }
  }
};

window.addEventListener("DOMContentLoaded", () => ocrDemo.initCanvas());