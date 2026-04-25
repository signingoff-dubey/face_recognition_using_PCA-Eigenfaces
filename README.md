# 🤖 Face Recognition using PCA (Eigenfaces)
### Applications of Linear Algebra using Python
> CIE-3 Application-Based Project | Linear Algebra | B.Tech

---

## 📌 Problem Statement

Human face images contain thousands of pixels — most of which are redundant. This project asks:

> *"Can we represent, compress, and recognize human faces by finding the most important directions of variation in image data — using only the mathematics of eigenvectors and subspace projection?"*

We answer this by implementing the **Eigenfaces method**, a classical face recognition algorithm built entirely on **Principal Component Analysis (PCA)** from scratch using NumPy.

---

## 🧠 Linear Algebra Concepts Used

| Concept | Role in This Project |
|---|---|
| Matrix Representation | Each image is flattened into a vector; all images form a matrix |
| Mean Centering | Subtract the average face to remove bias |
| Covariance Matrix | Captures how pixel intensities vary across images |
| Eigenvalues & Eigenvectors | Extract the principal directions of facial variation |
| PCA via SVD | Numerically stable computation of eigenfaces |
| Subspace Projection | Express any face as a linear combination of eigenfaces |
| Low-Rank Approximation | Reconstruct faces using only top-k eigenfaces |
| Euclidean Distance | Match a new face to the nearest identity in eigenspace |

---

## 📂 Project Structure

```
Eigenfaces_Project/
│
├── README.md                   ← You are here
├── report/
│   └── Eigenfaces_Report.pdf   ← Final compiled report + PPT
│
├── code/
│   └── eigenfaces.ipynb        ← Main Jupyter Notebook (Google Colab ready)
│
├── dataset/
│   └── orl_faces/              ← ORL/AT&T Face Dataset
│       ├── s1/
│       ├── s2/
│       └── ... (s1 to s40)
│
└── outputs/
    ├── mean_face.png
    ├── eigenfaces_grid.png
    ├── reconstruction_progression.png
    ├── scree_plot.png
    ├── eigenspace_scatter.png
    ├── distance_plot.png
    └── confusion_matrix.png
```

---

## 🗂️ Dataset

**ORL / AT&T Face Database**

- **40 subjects** × **10 images** each = **400 total images**
- Image size: **92 × 112 pixels**, grayscale (`.pgm` format)
- Download: https://cam-orl.co.uk/facedatabase.html
- Also available on Kaggle: search *"ORL Face Dataset"*

Place the downloaded folder as `dataset/orl_faces/` in the project root.

---

## ⚙️ Requirements

```bash
pip install numpy matplotlib pillow scikit-learn
```

| Library | Purpose |
|---|---|
| `numpy` | All Linear Algebra operations (PCA from scratch) |
| `matplotlib` | All visualizations |
| `Pillow (PIL)` | Loading `.pgm` image files |
| `scikit-learn` | Dataset utilities and accuracy metrics only |

> ⚠️ **Note:** PCA is implemented **from scratch** using `numpy`. `sklearn.decomposition.PCA` is **not used**.

---

## 🚀 How to Run

### Option 1 — Google Colab (Recommended)
1. Upload `eigenfaces.ipynb` to [Google Colab](https://colab.research.google.com)
2. Upload the `orl_faces/` dataset folder
3. Run all cells top to bottom (`Runtime → Run All`)

### Option 2 — VS Code / Jupyter (Local)
```bash
# Clone or download the project folder
cd Eigenfaces_Project/

# Install dependencies
pip install numpy matplotlib pillow scikit-learn

# Launch Jupyter
jupyter notebook code/eigenfaces.ipynb
```

---

## 🔢 Algorithm — Step by Step

```
1. Load all 400 images → flatten each (92×112) → vector of length 10,304
2. Stack into data matrix  X  of shape (400 × 10,304)
3. Compute mean face:  x̄ = (1/N) Σ xᵢ
4. Mean-center the data:  A = X - x̄
5. Compute small matrix:  M = (1/N) · A · Aᵀ   [shape: 400 × 400]
6. Eigen-decompose M → get eigenvectors v
7. Map back:  u = Aᵀv  → these are the Eigenfaces (principal components)
8. Project all faces into eigenspace using top-k eigenfaces
9. For a test face: project → find nearest neighbor by Euclidean distance
10. Predict identity → evaluate accuracy
```

---

## 📊 Visualizations

| # | Plot | What It Shows |
|---|---|---|
| 1 | **Mean Face** | The average of all 400 images |
| 2 | **Top-16 Eigenfaces Grid** | The 16 most important basis faces |
| 3 | **Scree Plot** | Cumulative variance explained vs. number of components |
| 4 | **Face Reconstruction Progression** | Same face rebuilt using k = 1, 5, 10, 25, 50, 100 eigenfaces |
| 5 | **2D Eigenspace Scatter** | All 400 faces projected onto 2 principal components — colored by identity |
| 6 | **Accuracy vs. k** | Recognition accuracy as number of eigenfaces increases |
| 7 | **Distance Bar Chart** | Euclidean distance from a query face to every subject's cluster |

---

## 📈 Results Summary

| Number of Eigenfaces (k) | Reconstruction Quality | Recognition Accuracy |
|---|---|---|
| 5 | Very blurry | ~40% |
| 20 | Recognizable | ~75% |
| 50 | Good | ~90% |
| 100 | Excellent | ~95%+ |

*Results may vary slightly based on train/test split.*

---

## 🎤 Key Concepts for Viva

**Q: Why subtract the mean face?**
To center the data at the origin so PCA captures true variance, not the offset from zero.

**Q: Why not compute eigenvectors of the full covariance matrix C directly?**
C is of size 10,304 × 10,304 — computationally infeasible. The Dual PCA trick reduces the problem to a 400 × 400 matrix.

**Q: What does each eigenvalue represent?**
The amount of variance (information) captured by its corresponding eigenface direction.

**Q: How does recognition work?**
The same person's faces project to nearby points in eigenspace. Recognition = find the closest projected point.

**Q: How is PCA related to SVD?**
SVD of the centered data matrix A directly yields the eigenfaces — it is more numerically stable than explicit covariance computation.

---

## 👥 Group Members

| Name | USN |
|---|---|
| [Member 1 Name] | [USN] |
| [Member 2 Name] | [USN] |
| [Member 3 Name] | [USN] |
| [Member 4 Name] | [USN] |

---

## 📅 Submission Details

| Item | Detail |
|---|---|
| **Course** | Linear Algebra |
| **Assessment** | CIE-3 — Application-Based Project (20 Marks) |
| **Submission Deadline** | Wednesday, 29th April 2026, 11 PM |
| **Platform** | Google Classroom (GCR) |
| **File Naming** | `Name_USN_MiniProject` |

### Submit the following:
- [ ] Project Report + PPT compiled in a **single PDF**
- [ ] Executable Python file (`.ipynb` preferred)

---

## 📚 References

- Turk, M., & Pentland, A. (1991). *Eigenfaces for Recognition.* Journal of Cognitive Neuroscience.
- AT&T Laboratories Cambridge. *The ORL Database of Faces.* https://cam-orl.co.uk/facedatabase.html
- Strang, G. *Introduction to Linear Algebra.* Wellesley-Cambridge Press.
- NumPy Documentation: https://numpy.org/doc/

---

> *"In eigenspace, every face tells a story written in vectors."*
"# face_recognition_using_PCA-Eigenfaces" 
