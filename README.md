# Food Recognition and Calorie Estimation 🍽️

This project implements a deep learning model that recognizes food items from images and estimates their calorie content.  
It uses **Transfer Learning (MobileNetV2)** trained on the **Food-101 dataset**.

---

## 🚀 Features
- Food image classification (101 classes)
- Calorie estimation using lookup table
- Transfer learning with MobileNetV2
- TensorFlow Datasets integration
- Avoids retraining by loading saved model

---

## 🧠 Tech Stack
- Python 3.11
- TensorFlow / Keras
- TensorFlow Datasets
- NumPy, Pandas

---

## 📂 Project Structure
PRODIGY_ML_Task-05/
│
├── prodigy5.py
├── food_calories.csv
├── README.md
└── .gitignore


---

## ▶️ How to Run

1. Install dependencies:
```bash
pip install tensorflow tensorflow-datasets numpy pandas
Run the project:

py -3.11 prodigy5.py
To test prediction:

Place a food image in the project folder

Rename it to test_food.jpg

Run the script again

📊 Output Example
Food: pizza
Calories: 285
📌 Dataset
Food-101 dataset loaded using TensorFlow Datasets.

📜 Note
The trained model is excluded from the repository to keep it lightweight.
Model is automatically loaded if present, otherwise trained once and saved locally.

👤 Author
Om Khatavkar


Save it.

---

## STEP 4: Initialize Git (first time only)

Open **Git Bash** in `PRODIGY_ML_Task-05` and run:

```bash
git init