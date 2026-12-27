const canvas = document.getElementById("draw-canvas");
const ctx = canvas.getContext("2d", { willReadFrequently: true });
const previewCanvas = document.getElementById("preview-canvas");
const previewCtx = previewCanvas.getContext("2d");
const resultBox = document.getElementById("result");
const errorBox = document.getElementById("error");
const brushSlider = document.getElementById("brush-size");
const brushDisplay = document.getElementById("brush-display");

let drawing = false;
let lastPos = null;

brushSlider.addEventListener("input", () => {
  brushDisplay.textContent = brushSlider.value;
});

function clearCanvas() {
  ctx.fillStyle = "#ffffff";
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  resultBox.classList.add("hidden");
  errorBox.classList.add("hidden");
}

function getPos(e) {
  const rect = canvas.getBoundingClientRect();
  return {
    x: (e.clientX - rect.left) * (canvas.width / rect.width),
    y: (e.clientY - rect.top) * (canvas.height / rect.height),
  };
}

function strokeTo(pos) {
  ctx.strokeStyle = "#000000";
  ctx.lineWidth = parseInt(brushSlider.value, 10);
  ctx.lineCap = "round";
  ctx.lineJoin = "round";
  ctx.beginPath();
  ctx.moveTo(lastPos ? lastPos.x : pos.x, lastPos ? lastPos.y : pos.y);
  ctx.lineTo(pos.x, pos.y);
  ctx.stroke();
  lastPos = pos;
}

canvas.addEventListener("pointerdown", (e) => {
  e.preventDefault();
  canvas.setPointerCapture(e.pointerId);
  drawing = true;
  lastPos = null;
  strokeTo(getPos(e));
});

canvas.addEventListener("pointermove", (e) => {
  if (!drawing) return;
  e.preventDefault();
  strokeTo(getPos(e));
});

function stopDrawing(e) {
  if (!drawing) return;
  drawing = false;
  lastPos = null;
  try {
    canvas.releasePointerCapture(e.pointerId);
  } catch (_) {}
}

canvas.addEventListener("pointerup", stopDrawing);
canvas.addEventListener("pointercancel", stopDrawing);

// Standard MNIST preprocessing:
// 1. Crop to tight bounding box of ink
// 2. Scale keeping aspect ratio to fit inside 20x20
// 3. Place inside 28x28 black background centered by center of mass
// 4. Return 784 floats normalized to [0.0, 1.0] (white ink on black bg)
function canvasToMnist28x28() {
  const w = canvas.width;
  const h = canvas.height;
  const img = ctx.getImageData(0, 0, w, h).data;

  let minX = w, minY = h, maxX = -1, maxY = -1;
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const idx = (y * w + x) * 4;
      const gray = 0.299 * img[idx] + 0.587 * img[idx + 1] + 0.114 * img[idx + 2];
      if (gray < 230) {
        if (x < minX) minX = x;
        if (y < minY) minY = y;
        if (x > maxX) maxX = x;
        if (y > maxY) maxY = y;
      }
    }
  }

  if (maxX < minX || maxY < minY) return null;

  const cropW = maxX - minX + 1;
  const cropH = maxY - minY + 1;
  const scale = 20 / Math.max(cropW, cropH);
  const drawW = Math.max(1, Math.round(cropW * scale));
  const drawH = Math.max(1, Math.round(cropH * scale));

  const box = document.createElement("canvas");
  box.width = 28;
  box.height = 28;
  const bCtx = box.getContext("2d", { willReadFrequently: true });
  bCtx.fillStyle = "#ffffff";
  bCtx.fillRect(0, 0, 28, 28);

  const initX = Math.floor((28 - drawW) / 2);
  const initY = Math.floor((28 - drawH) / 2);
  bCtx.drawImage(canvas, minX, minY, cropW, cropH, initX, initY, drawW, drawH);

  // Extract grayscale inverted intensity [0..1]
  const bData = bCtx.getImageData(0, 0, 28, 28).data;
  const raw = new Float32Array(784);
  let sum = 0, sumX = 0, sumY = 0;
  for (let y = 0; y < 28; y++) {
    for (let x = 0; x < 28; x++) {
      const idx = (y * 28 + x) * 4;
      const gray = 0.299 * bData[idx] + 0.587 * bData[idx + 1] + 0.114 * bData[idx + 2];
      const ink = Math.max(0, Math.min(1, (255 - gray) / 255));
      raw[y * 28 + x] = ink;
      sum += ink;
      sumX += x * ink;
      sumY += y * ink;
    }
  }

  // Shift so center of mass sits at (13.5, 13.5) like MNIST
  const comX = sum > 0 ? sumX / sum : 13.5;
  const comY = sum > 0 ? sumY / sum : 13.5;
  const shiftX = Math.round(13.5 - comX);
  const shiftY = Math.round(13.5 - comY);

  const centered = new Array(784).fill(0);
  for (let y = 0; y < 28; y++) {
    for (let x = 0; x < 28; x++) {
      const sx = x - shiftX;
      const sy = y - shiftY;
      if (sx >= 0 && sx < 28 && sy >= 0 && sy < 28) {
        centered[y * 28 + x] = raw[sy * 28 + sx];
      }
    }
  }
  return centered;
}

function renderPreview(pixels) {
  const cell = previewCanvas.width / 28; // 4px per MNIST pixel
  for (let y = 0; y < 28; y++) {
    for (let x = 0; x < 28; x++) {
      const v = Math.round(pixels[y * 28 + x] * 255);
      previewCtx.fillStyle = `rgb(${v}, ${v}, ${v})`;
      previewCtx.fillRect(x * cell, y * cell, cell, cell);
    }
  }
}

document.getElementById("clear-btn").addEventListener("click", clearCanvas);

document.getElementById("predict-btn").addEventListener("click", async () => {
  errorBox.classList.add("hidden");
  resultBox.classList.add("hidden");

  const pixels = canvasToMnist28x28();
  if (!pixels) {
    errorBox.textContent = "Please draw a digit on the canvas first.";
    errorBox.classList.remove("hidden");
    return;
  }

  renderPreview(pixels);

  try {
    const res = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ pixels }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || `Request failed (${res.status})`);
    document.getElementById("pred-value").textContent = data.prediction;
    document.getElementById("pred-conf").textContent =
      data.confidence !== null ? `Confidence: ${(data.confidence * 100).toFixed(1)}%` : "";
    resultBox.classList.remove("hidden");
  } catch (err) {
    errorBox.textContent = err.message;
    errorBox.classList.remove("hidden");
  }
});

clearCanvas();
