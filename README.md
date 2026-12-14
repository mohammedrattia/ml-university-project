# Machine Learning University Project

## Team Members

- Abdallah Ramadan Abdallah Ali
- Ahmed Abdelhady Ahmed Reda Gad
- Ahmed Mohammed Mohammed Abdo Elsharkawy
- Eyad Alaa-Eldin Abdelfatah Ahmed
- Malek Ahmed Mohammed Mostafa Abido
- Mohammed Ragab Saad Attia

---

## Repository Structure Overview

```
ml-university-project/
├── datasets/
│   ├── flowers/                      # Flower images organized by class (daisy, dandelion, rose, sunflower, tulip)
│   ├── IMDB Dataset.csv              # IMDB 50K movie reviews dataset
│   └── StudentPerformanceFactors.csv # Student performance numerical/categorical dataset
├── models/
│   ├── part_a_model.pkl              # Trained Part A regression model
│   ├── part_a_prep_pipe.pkl          # Fitted Part A preprocessing pipeline
│   ├── part_b_model.pkl              # Trained Part B flower classifier
│   ├── part_b_prep_pipe.pkl          # Fitted Part B image preprocessing & feature pipeline
│   ├── part_c_model.pkl              # Trained Part C sentiment classifier
│   └── part_c_prep_pipe.pkl          # Fitted Part C text preprocessing & vectorization pipeline
├── notebooks/
│   ├── part_a_numerical.ipynb        # Numerical Data Regression
│   ├── part_b_images.ipynb           # Image Classification & Clustering
│   └── part_c_text.ipynb             # Text Classification
├── app.py                            # Streamlit GUI application
├── requirements.txt                  # Python dependencies
├── .gitignore
└── README.md
```

---

## Dataset Sources & Download Links

### Part A — Numerical Data Regression
- **Dataset:** Student Performance Factors (`StudentPerformanceFactors.csv` — 20 features covering study hours, attendance, socioeconomic factors, and exam scores)
- **Source:** https://www.kaggle.com/datasets/lainguyn123/student-performance-factors
- **Download:** https://www.kaggle.com/api/v1/datasets/download/lainguyn123/student-performance-factors
- **Format:** CSV
- **Rows:** 6,607 rows with continuous numerical target variable (`Exam_Score`)

### Part B — Image Classification & Clustering
- **Dataset:** Flowers Recognition (4,317 flower photographs across 5 species)
- **Source:** https://www.kaggle.com/datasets/alxmamaev/flowers-recognition
- **Download:** https://www.kaggle.com/api/v1/datasets/download/alxmamaev/flowers-recognition
- **Classes:** 5 classes (`daisy`, `dandelion`, `rose`, `sunflower`, `tulip`), ~734–1,052 images per class
- **Format:** Images (JPEG / `.jpg`) organized in class subdirectories

### Part C — Text Classification
- **Dataset:** IMDB Dataset of 50K Movie Reviews (`IMDB Dataset.csv` — raw movie reviews with binary sentiment labels and uncleaned HTML markup)
- **Source:** https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews
- **Download:** https://www.kaggle.com/api/v1/datasets/download/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews
- **Format:** CSV
- **Rows:** 50,000 labeled text samples (25,000 `positive`, 25,000 `negative`; a stratified subset may also be used)

---

## Environment Setup & Installation

1. **Create a virtual environment:**
   ```bash
   python -m venv .venv
   source .venv/bin/activate        # Linux / macOS
   # .venv\Scripts\activate         # Windows
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

---

## How to Run Each Notebook

### Part A — Numerical Data Regression
```bash
cd notebooks
jupyter notebook part_a_numerical.ipynb
```
Run all cells sequentially. Reads `../datasets/StudentPerformanceFactors.csv`, trains Linear Regression, KNN Regressor, Ensemble Voting Regressor, and a NumPy Normal Equation implementation from scratch, and exports `part_a_prep_pipe.pkl` and `part_a_model.pkl` to `../models/`.

### Part B — Image Classification & Clustering
```bash
cd notebooks
jupyter notebook part_b_images.ipynb
```
Run all cells sequentially. Reads `../datasets/flowers`, extracts 3D HSV histogram, HOG, and LBP features, trains Logistic Regression, KNN, K-Means clustering, and an Ensemble Voting Classifier, and exports `part_b_prep_pipe.pkl` and `part_b_model.pkl` to `../models/`.

### Part C — Text Classification
```bash
cd notebooks
jupyter notebook part_c_text.ipynb
```
Run all cells sequentially. Reads `../datasets/IMDB Dataset.csv`, performs text cleaning and BoW / TF-IDF vectorization, trains Logistic Regression and Linear SVM, and exports `part_c_prep_pipe.pkl` and `part_c_model.pkl` to `../models/`.

---

## How to Launch the GUI

With the trained artifacts saved in `models/`, launch the Streamlit app from the repository root:

```bash
streamlit run app.py
```

The app provides three tabs:
- **Part A: Student Performance** — Enter 19 student and background attributes to predict the exam score.
- **Part B: Flower Classification** — Upload a flower image (`.jpg`, `.jpeg`, or `.png`) to classify its species.
- **Part C: IMDB Sentiment** — Enter or paste a movie review to classify its sentiment as positive or negative.
