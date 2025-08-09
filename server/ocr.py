import json
import numpy as np
import os
try:
    from PIL import Image
    PIL_OK = True
except Exception:
    PIL_OK = False

class OCRNeuralNetwork:
    def __init__(self, hidden_nodes=15, input_size=400, output_size=10, learning_rate=0.1):
        self.input_size = input_size
        self.hidden_nodes = hidden_nodes
        self.output_size = output_size
        self.learning_rate = learning_rate
        self._rand_initialize_weights()

    def _rand_initialize_weights(self):
        self.theta1 = np.random.rand(self.hidden_nodes, self.input_size) * 0.12 - 0.06
        self.theta2 = np.random.rand(self.output_size, self.hidden_nodes) * 0.12 - 0.06
        self.b1 = np.random.rand(self.hidden_nodes, 1) * 0.12 - 0.06
        self.b2 = np.random.rand(self.output_size, 1) * 0.12 - 0.06

    def sigmoid(self, z): return 1 / (1 + np.exp(-z))
    def sigmoid_prime(self, z): return z * (1 - z)

    def _preprocess(self, data_flat):
        """Accept either:
           - RGBA array from canvas (len 160000 = 200*200*4), or
           - Already downsampled grayscale array of length 400.
        Returns column vector shape (400, 1) with values in [0,1]."""
        arr = np.asarray(data_flat)

        # Case 1: already 20x20 grayscale (length 400)
        if arr.size == 400:
            x = arr.astype(np.float32)
            # assume already [0..1]. If it looks like [0..255], normalize:
            if x.max() > 1.5:
                x = x / 255.0
            return x.reshape(-1, 1)

        # Case 2: RGBA 200x200*4
        if arr.size == 200 * 200 * 4:
            # use red channel as grayscale
            gray = arr[0::4].astype(np.float32)       # 200*200 = 40000
            # white->0, black->1
            gray = 1.0 - (gray / 255.0)
            if not PIL_OK:
                raise RuntimeError("Pillow not installed. Run: pip3 install pillow")
            img = Image.fromarray(gray.reshape((200, 200)))
            img = img.resize((20, 20), Image.BILINEAR)
            small = np.array(img, dtype=np.float32).flatten()  # 400
            return small.reshape(-1, 1)

        raise ValueError(f"Unexpected input size {arr.size}; expected 400 or 160000")

    def train(self, train_data):
        for sample in train_data:
            # Support both payload styles:
            #   {input: [...], output: [digit]}  (new)
            #   {y0: [...], label: digit}       (old)
            if "input" in sample:
                x = self._preprocess(sample["input"])
                label = int(sample["output"][0])
            else:
                x = self._preprocess(sample["y0"])
                label = int(sample["label"])

            y = np.zeros((self.output_size, 1), dtype=np.float32)
            y[label, 0] = 1.0

            z2 = self.theta1 @ x + self.b1
            a2 = self.sigmoid(z2)
            z3 = self.theta2 @ a2 + self.b2
            a3 = self.sigmoid(z3)

            error3 = y - a3
            delta3 = error3 * self.sigmoid_prime(a3)
            error2 = self.theta2.T @ delta3
            delta2 = error2 * self.sigmoid_prime(a2)

            lr = self.learning_rate
            self.theta2 += lr * (delta3 @ a2.T)
            self.b2 += lr * delta3
            self.theta1 += lr * (delta2 @ x.T)
            self.b1 += lr * delta2

    def predict(self, image):
        x = self._preprocess(image)
        a2 = self.sigmoid(self.theta1 @ x + self.b1)
        a3 = self.sigmoid(self.theta2 @ a2 + self.b2)
        return int(np.argmax(a3))

    def save(self):
        os.makedirs("weights", exist_ok=True)
        with open("weights/weights.json", "w") as f:
            json.dump({
                "theta1": self.theta1.tolist(),
                "theta2": self.theta2.tolist(),
                "b1": self.b1.tolist(),
                "b2": self.b2.tolist()
            }, f)
        print("✅ Weights saved → weights/weights.json")

    def load(self):
        try:
            with open("weights/weights.json") as f:
                d = json.load(f)
            self.theta1 = np.array(d["theta1"])
            self.theta2 = np.array(d["theta2"])
            self.b1 = np.array(d["b1"])
            self.b2 = np.array(d["b2"])
            print("✅ Weights loaded ← weights/weights.json")
        except FileNotFoundError:
            print("⚠️ No weights found — starting with random weights")