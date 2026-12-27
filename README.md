# MNIST Digit Recognizer

Web app built with FastAPI and plain HTML, CSS, and JavaScript featuring a freehand **280×280 drawing canvas** (mouse & touch), brush size slider, and **28×28 MNIST input preview**. Drawings are cropped, scaled to `20×20`, centered by center of mass inside `28×28`, and normalized to `0–1`.

- **Model:** `mnist_model.joblib` (`MLPClassifier`, 784 pixels)
- **Python:** `3.13`

## How to Run
```bash
pip install -r requirements.txt
uvicorn main:app --host 127.0.0.1 --port 8004
```
Open `http://127.0.0.1:8004` in your browser.
