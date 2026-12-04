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
├── notebooks/
│   ├── part_a_numerical.ipynb    # Numerical Data Regression
│   ├── part_b_images.ipynb       # Image Classification & Clustering
│   └── part_c_text.ipynb         # Text Classification
├── gui/
│   └── app.py                    # GUI Application (placeholder)
├── models/
│   └── .gitkeep                  # Trained models saved here
├── requirements.txt              # Python dependencies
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
Run all cells sequentially. The final cell exports the fitted preprocessing pipeline and best model to `../models/`.

### Part B — Image Classification & Clustering
```bash
cd notebooks
jupyter notebook part_b_images.ipynb
```
Run all cells sequentially. The final cell exports the image preprocessing config, feature extractor, and best classifier to `../models/`.

### Part C — Text Classification
```bash
cd notebooks
jupyter notebook part_c_text.ipynb
```
Run all cells sequentially. The final cell exports the fitted vectorizer and best classifier to `../models/`.

---

## How to Launch the GUI

After completing all three notebooks and saving model artifacts to `models/`, launch the GUI (Streamlit):

```bash
python gui/app.py
```
