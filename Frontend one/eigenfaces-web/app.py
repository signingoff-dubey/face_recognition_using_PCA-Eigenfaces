"""
Eigenfaces Face Recognition — Flask Backend
Wraps the Jupyter notebook PCA logic into a REST API.
"""

from flask import Flask, request, jsonify, render_template, send_from_directory
from flask_cors import CORS
import numpy as np
from PIL import Image
import os, io, base64, zipfile, time

app = Flask(__name__)
CORS(app)

UPLOAD_FOLDER = "uploads"
OUTPUT_FOLDER = "outputs"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

IMG_HEIGHT = 112
IMG_WIDTH  = 92
D = IMG_HEIGHT * IMG_WIDTH   # 10304
N_SUBJECTS = 40
N_IMAGES_PER_SUBJECT = 10
K_DEFAULT  = 100

# --- Global State (loaded once) ---
model = {}

# ──────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────

def find_dataset(base_path):
    for cand in [base_path, os.path.join(base_path, 'orl_faces'),
                 os.path.join(base_path, 'att_faces')]:
        if os.path.isdir(cand) and any(
            d.startswith('s') and os.path.isdir(os.path.join(cand, d))
            for d in os.listdir(cand)
        ):
            return cand
    return None


def load_orl_dataset(data_path):
    X_list, labels_list = [], []
    subject_dirs = sorted(
        d for d in os.listdir(data_path)
        if d.startswith('s') and os.path.isdir(os.path.join(data_path, d))
    )
    for label_idx, sname in enumerate(subject_dirs):
        sdir = os.path.join(data_path, sname)
        for img_name in sorted(os.listdir(sdir)):
            if img_name.endswith('.pgm'):
                arr = np.array(Image.open(os.path.join(sdir, img_name)).convert('L'),
                               dtype=np.float64)
                X_list.append(arr.flatten())
                labels_list.append(label_idx)
    return np.array(X_list), np.array(labels_list)


def compute_eigenfaces(A, k):
    N_local = A.shape[0]
    M = (1.0 / N_local) * (A @ A.T)
    eigenvalues, V = np.linalg.eigh(M)
    idx = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[idx];  V = V[:, idx]
    U = (A.T @ V).T
    norms = np.linalg.norm(U, axis=1, keepdims=True)
    norms = np.where(norms < 1e-10, 1.0, norms)
    U = U / norms
    return U[:k], eigenvalues


def recognize(test_proj, train_proj, train_labels):
    dists = np.linalg.norm(train_proj - test_proj, axis=1)
    return int(train_labels[np.argmin(dists)]), dists


def arr_to_b64(arr_2d, cmap_gray=True):
    """Convert a 2D numpy array to base64 PNG."""
    arr_norm = ((arr_2d - arr_2d.min()) /
                (arr_2d.max() - arr_2d.min() + 1e-9) * 255).astype(np.uint8)
    img = Image.fromarray(arr_norm, mode='L')
    buf = io.BytesIO()
    img.save(buf, format='PNG')
    return base64.b64encode(buf.getvalue()).decode()


def preprocess_upload(file_bytes, target_h=IMG_HEIGHT, target_w=IMG_WIDTH):
    """Accept any image format, resize to ORL dims, return flat float64 vector."""
    img = Image.open(io.BytesIO(file_bytes)).convert('L')
    img = img.resize((target_w, target_h), Image.LANCZOS)
    return np.array(img, dtype=np.float64).flatten()


# ──────────────────────────────────────────────
# Routes
# ──────────────────────────────────────────────

@app.route('/')
def index():
    return render_template('index.html')


@app.route('/api/status')
def status():
    loaded = 'mu' in model
    return jsonify({
        'loaded': loaded,
        'n_train': int(model['y_train'].shape[0]) if loaded else 0,
        'n_subjects': int(np.unique(model['y_train']).shape[0]) if loaded else 0,
        'k': K_DEFAULT,
    })


@app.route('/api/upload-dataset', methods=['POST'])
def upload_dataset():
    """Accept orl_faces.zip, extract, train model, return stats + visuals."""
    if 'file' not in request.files:
        return jsonify({'error': 'No file provided'}), 400

    f = request.files['file']
    zip_path = os.path.join(UPLOAD_FOLDER, 'orl_faces.zip')
    f.save(zip_path)

    extract_dir = os.path.join(UPLOAD_FOLDER, 'dataset')
    os.makedirs(extract_dir, exist_ok=True)
    with zipfile.ZipFile(zip_path, 'r') as zf:
        zf.extractall(extract_dir)

    dataset_path = find_dataset(extract_dir)
    if dataset_path is None:
        return jsonify({'error': 'Could not find orl_faces folder inside zip.'}), 400

    t0 = time.time()
    X, labels = load_orl_dataset(dataset_path)

    # Stratified split (8 train + 2 test per subject)
    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(
        X, labels, test_size=0.2, stratify=labels, random_state=42
    )

    mu  = X_train.mean(axis=0)
    A   = X_train - mu
    U_k, eigenvalues = compute_eigenfaces(A, K_DEFAULT)

    train_w = (U_k @ (X_train - mu).T).T
    test_w  = (U_k @ (X_test  - mu).T).T

    # Accuracy
    from sklearn.metrics import accuracy_score
    preds = np.array([recognize(test_w[i], train_w, y_train)[0]
                      for i in range(len(y_test))])
    acc   = float(accuracy_score(y_test, preds))

    # Cumulative variance
    total_var = eigenvalues.sum()
    cumvar    = np.cumsum(eigenvalues) / total_var * 100.0

    # Store model globally
    model.update({
        'X_train': X_train, 'X_test': X_test,
        'y_train': y_train, 'y_test': y_test,
        'mu': mu, 'A': A, 'U_k': U_k,
        'eigenvalues': eigenvalues, 'cumvar': cumvar,
        'train_w': train_w, 'test_w': test_w,
    })

    # ── Visuals ──────────────────────────────
    # 1. Mean face
    mean_face_b64 = arr_to_b64(mu.reshape(IMG_HEIGHT, IMG_WIDTH))

    # 2. Top-16 eigenfaces
    eigenfaces_b64 = [
        arr_to_b64(U_k[i].reshape(IMG_HEIGHT, IMG_WIDTH)) for i in range(16)
    ]

    # 3. Sample grid (first image of each subject) — up to 40
    n_subj = int(np.unique(labels).shape[0])
    sample_b64 = []
    for s in range(min(n_subj, 40)):
        idx = np.where(labels == s)[0][0]
        sample_b64.append(arr_to_b64(X[idx].reshape(IMG_HEIGHT, IMG_WIDTH)))

    # 4. Scree data (as JSON arrays for Chart.js)
    scree_x = list(range(1, min(201, len(cumvar) + 1)))
    scree_y = [round(float(v), 3) for v in cumvar[:200]]

    # 5. Accuracy vs k
    k_vals = [1, 2, 3, 5, 8, 10, 15, 20, 30, 50, 75, 100]
    accs_k = []
    for k_val in k_vals:
        tw  = (U_k[:k_val] @ (X_train - mu).T).T
        tew = (U_k[:k_val] @ (X_test  - mu).T).T
        ps  = np.array([recognize(tew[i], tw, y_train)[0] for i in range(len(y_test))])
        accs_k.append(round(float(accuracy_score(y_test, ps)) * 100, 1))

    elapsed = round(time.time() - t0, 2)

    return jsonify({
        'success': True,
        'stats': {
            'n_images': int(X.shape[0]),
            'n_subjects': n_subj,
            'n_train': int(X_train.shape[0]),
            'n_test': int(X_test.shape[0]),
            'accuracy': round(acc * 100, 1),
            'k': K_DEFAULT,
            'elapsed': elapsed,
        },
        'mean_face': mean_face_b64,
        'eigenfaces': eigenfaces_b64,
        'samples': sample_b64,
        'scree': {'x': scree_x, 'y': scree_y},
        'acc_vs_k': {'k': k_vals, 'acc': accs_k},
    })


@app.route('/api/reconstruct', methods=['POST'])
def reconstruct():
    """Return reconstruction of a test face at varying k values."""
    if 'mu' not in model:
        return jsonify({'error': 'Dataset not loaded yet.'}), 400

    data = request.get_json()
    face_idx = int(data.get('face_idx', 0))
    mu    = model['mu']
    U_k   = model['U_k']
    X_test= model['X_test']

    face = X_test[face_idx % len(X_test)]
    k_values = [1, 5, 10, 25, 50, 100]
    results  = []
    original_b64 = arr_to_b64(face.reshape(IMG_HEIGHT, IMG_WIDTH))

    for kv in k_values:
        Uk = U_k[:kv]
        w  = Uk @ (face - mu)
        xh = Uk.T @ w + mu
        rmse = float(np.sqrt(np.mean((face - xh) ** 2)))
        results.append({'k': kv, 'rmse': round(rmse, 2),
                        'img': arr_to_b64(xh.reshape(IMG_HEIGHT, IMG_WIDTH))})

    return jsonify({'original': original_b64, 'reconstructions': results})


@app.route('/api/recognize', methods=['POST'])
def recognize_face():
    """Accept an uploaded image, run eigenfaces recognition, return result."""
    if 'mu' not in model:
        return jsonify({'error': 'Dataset not loaded yet.'}), 400

    if 'file' not in request.files:
        return jsonify({'error': 'No image provided.'}), 400

    file_bytes = request.files['file'].read()
    face_vec   = preprocess_upload(file_bytes)

    mu      = model['mu']
    U_k     = model['U_k']
    train_w = model['train_w']
    y_train = model['y_train']
    X_train = model['X_train']

    proj        = U_k @ (face_vec - mu)
    pred_label, dists = recognize(proj, train_w, y_train)

    # Closest training image for this subject
    same_subj = np.where(y_train == pred_label)[0]
    closest_idx = same_subj[np.argmin(np.linalg.norm(
        train_w[same_subj] - proj, axis=1))]

    upload_b64  = arr_to_b64(face_vec.reshape(IMG_HEIGHT, IMG_WIDTH))
    match_b64   = arr_to_b64(X_train[closest_idx].reshape(IMG_HEIGHT, IMG_WIDTH))

    # Distance bar data (centroid per subject)
    N_SUBJ = int(np.unique(y_train).shape[0])
    centroids = np.zeros((N_SUBJ, K_DEFAULT))
    for s in range(N_SUBJ):
        mask = y_train == s
        if mask.sum():
            centroids[s] = train_w[mask].mean(axis=0)
    cent_dists = np.linalg.norm(centroids - proj, axis=1)

    return jsonify({
        'predicted_subject': int(pred_label) + 1,
        'min_distance': round(float(cent_dists[pred_label]), 2),
        'uploaded_img': upload_b64,
        'match_img': match_b64,
        'distances': {
            'subjects': [f's{i+1}' for i in range(N_SUBJ)],
            'values': [round(float(v), 2) for v in cent_dists],
            'predicted': int(pred_label),
        }
    })


@app.route('/api/scatter')
def scatter():
    """Return 2D eigenspace scatter data."""
    if 'mu' not in model:
        return jsonify({'error': 'Dataset not loaded yet.'}), 400

    proj2d = model['train_w'][:, :2]
    labels = model['y_train']
    points = [{'x': float(proj2d[i, 0]), 'y': float(proj2d[i, 1]),
               'label': int(labels[i])}
              for i in range(len(labels))]
    return jsonify({'points': points})


if __name__ == '__main__':
    app.run(debug=True, port=5000)
