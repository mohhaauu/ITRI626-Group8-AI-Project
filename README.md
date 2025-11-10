# ITRI626-Group8-AI-Project

# MIAS Mammogram Classifier Web App

This is a simple Flask-based web app to run inference with your Keras model (`best_model_binary.keras`) on mammogram images and visualize Grad-CAM overlays.

- Upload an image
- Predict: Normal vs Abnormal
- Display prediction confidence
- Show Grad-CAM heatmap overlay highlighting lesion areas

## Quick start (Windows PowerShell)

1. Ensure you have Python 3.9–3.11 installed.
2. Create and activate a virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

3. Install dependencies:

```powershell
pip install -r requirements.txt
```

4. Place your model file at the project root named `best_model_binary.keras` (already present).

5. Run the app:

```powershell
python app.py
```

6. Open your browser at http://localhost:5000

## Notes

- The app infers your model's input shape dynamically and handles grayscale images.
- For binary outputs:
  - If the model has a single sigmoid output neuron, its value is treated as the probability of "Abnormal".
  - If the model has a 2-class softmax output, index 1 is assumed to be "Abnormal". If your model uses the reverse mapping, swap indices in `mias_infer.py` inside `_postprocess_probs`.
- Grad-CAM uses the last convolutional layer automatically if you don't specify one; you can hardcode a layer name by setting `self._last_conv_name` in `ModelService`.

## Troubleshooting

- TensorFlow install issues on Windows: ensure you meet TF version requirements for your Python and hardware. CPU-only TF is fine; GPU is optional.
- If you see an error about missing last conv layer, try setting a specific conv layer name manually in `mias_infer.py` (`_choose_last_conv`).
- Upload limits default to 20MB; adjust `MAX_CONTENT_LENGTH` in `app.py` if needed.

## Production

For production, run via a WSGI server (e.g., `gunicorn`/`waitress`) and behind a reverse proxy. This repo now includes Docker and cloud configs for easy deploy.

### Option A: Render (NO Docker)

If you do not want Docker, delete (or do not commit) `render.yaml` and optionally the `Dockerfile`. Render will then use its Python buildpack.

1. Push repo to GitHub.
2. In Render, create a Web Service → pick the repo.
3. Set Environment: Python
4. Build command (optional; usually just install): `pip install -r requirements.txt`
5. Start command: `gunicorn -w 2 -b 0.0.0.0:$PORT app:app`
6. Add env var `ABNORMAL_CLASS_INDEX` if needed.
7. After deploy, visit `/health` to verify model load.

Health check: configure to `/health` in the service settings.

### Option B: Railway (Buildpack / NO Docker)

Keep `Procfile` (already present). Railway auto-detects Python with `requirements.txt`.

1. Create new project → Connect repository.
2. Railway will install dependencies automatically.
3. Ensure `Procfile` contains:
  ```
  web: gunicorn -w 2 -b 0.0.0.0:$PORT app:app
  ```
4. Add env vars under Settings → Variables (e.g., `ABNORMAL_CLASS_INDEX=0`).
5. Deploy; open the generated domain + `/health`.

### Optional (Docker) — ignore if you don't want it

Docker assets are included purely for portability. You can leave them unused; buildpack-based deploys will ignore the `Dockerfile` as long as you remove `render.yaml` (Render prioritizes render.yaml for Docker).

### Bare VM (Gunicorn)

```bash
pip install -r requirements.txt gunicorn
gunicorn -w 2 -b 0.0.0.0:8000 app:app
```

Then front with Nginx if exposed publicly.

### Post-deploy Validation

1. GET `/health` — expect `{ "model_loaded": true, ... }`
2. Upload a known Normal image; confirm prediction label and probabilities.
3. Upload a known Abnormal image; verify label; if inverted set `ABNORMAL_CLASS_INDEX=1` and restart service.
4. Confirm heatmap shows and opacity slider works.

### Environment Variables

| Name | Purpose | Default |
|------|---------|---------|
| `ABNORMAL_CLASS_INDEX` | Choose which softmax index (0 or 1) represents Abnormal when model has 2 outputs | `0` |

### Recommended Gunicorn Tuning (later)
- Increase workers if concurrent traffic grows: `gunicorn -w 4` for modest scaling.
- Add `--timeout 120` if very large images or slow cold model load.
- Consider `--threads 2` if mostly I/O bound.

