# 🌱 Plant Disease Detection using AI/ML

This project uses **Convolutional Neural Networks (CNNs)** to detect plant diseases (Healthy, Rust, Deficiency) from leaf images.  
Built with **TensorFlow/Keras**, the system classifies uploaded leaf images and provides a confidence score.

---

## 🚀 Features
- Detects plant leaf health condition (Healthy / Unhealthy).
- Uses **CNN architecture** for classification.
- Trained on custom dataset + augmentation.
- Achieves ~90% accuracy.
- Includes prediction function for new images.

---

## 🛠️ Technologies Used
- Python
- TensorFlow / Keras
- OpenCV
- NumPy
- Scikit-learn
- Matplotlib

---

## 📂 Project Structure
```
Plant-Disease-Detection/
│── README.md
│── requirements.txt
│── dataset/
│── src/
│── report/
```

---

## ⚡ How to Run

### 1️⃣ Install dependencies
```bash
pip install -r requirements.txt
```

### 2️⃣ Train Model
```bash
python src/train.py
```

### 3️⃣ Test Prediction
```bash
python src/predict.py --image dataset/healthy/hehe1.jpg
```

---

## 📊 Results
- Test accuracy: **90%**
- Example prediction:
  ```
  Status: Unhealthy
  Confidence: 0.97
  ```

---

## 📌 Future Scope
- Multi-class disease classification
- Mobile app deployment
- IoT & Drone integration
