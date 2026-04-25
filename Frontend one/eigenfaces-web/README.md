# Eigenfaces Web App

A full-stack web interface for the Face Recognition using PCA (Eigenfaces) project.

## Project Structure

```
eigenfaces-web/
├── app.py              ← Flask backend (API server)
├── requirements.txt    ← Python dependencies
├── templates/
│   └── index.html      ← Main page (served by Flask)
├── static/
│   ├── css/style.css   ← All styles
│   └── js/main.js      ← Frontend logic + Chart.js
├── uploads/            ← Temp storage for uploaded zip/images
└── outputs/            ← (reserved for future use)
```

## Setup & Run

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Start the server
```bash
python app.py
```

### 3. Open in browser
```
http://localhost:5000
```

## How to Use

1. **Upload dataset** — Drop `orl_faces.zip` into the upload zone.
   The backend extracts it, trains the PCA model, and returns:
   - Mean face image
   - Top 16 eigenfaces
   - Scree plot data (variance explained vs k)
   - Accuracy vs k data
   - Sample grid (one image per subject)

2. **Explore visualisations** — Scroll through:
   - Sample grid + mean face
   - Eigenface gallery
   - Scree plot + accuracy chart
   - Reconstruction progression (click "Next face" to cycle)

3. **Live recognition** — Upload any face image (JPG/PNG/PGM).
   The server projects it into eigenspace and returns the nearest subject,
   match image, and a distance bar chart across all 40 subjects.

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET  | `/api/status` | Check if model is loaded |
| POST | `/api/upload-dataset` | Upload `orl_faces.zip` → train model |
| POST | `/api/reconstruct` | Reconstruct a test face at k=1,5,10,25,50,100 |
| POST | `/api/recognize` | Recognize an uploaded face image |
| GET  | `/api/scatter` | Get 2D eigenspace scatter data (JSON) |

## Dataset

ORL / AT&T Face Database — 40 subjects × 10 images = 400 images.  
Download: https://cam-orl.co.uk/facedatabase.html  
Also on Kaggle: search "ORL Face Dataset"

Place the downloaded `orl_faces/` folder in a zip named `orl_faces.zip`.
