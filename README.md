🩺 Skin Cancer Detection Using MobileNetV2 (HAM10000 – 3 Classes)

This project is an end-to-end **Skin Cancer Classification System** built using deep learning.
It classifies dermoscopic skin lesion images into **three** categories derived from the **HAM10000** dataset:

* **Benign (BEN)**
* **Basal Cell Carcinoma (BCC)**
* **Melanoma (MEL)**

The model is trained using **MobileNetV2 transfer learning**, and deployed using a **Gradio Web Interface** for easy image-based prediction.

---

## 📁 Project Structure

```
Skin-Cancer-Detection-Project/
│
├── dataset/
│   ├── sorted_Images/          # Original dataset (3 folders: BEN, BCC, MEL)
│   ├── Train/                  # Auto-generated train split (80%)
│   └── Validation/             # Auto-generated validation split (20%)
│
├── src/
│   ├── preprocess.py           # Cleans & splits dataset
│   ├── train.py                # Trains MobileNetV2 model
│   └── app.py                  # Gradio-based prediction app
│
├── model/
│   └── model_best.keras        # Saved best model after training
│
└── README.md
└── requirements.txt
```

---

## 🚀 Features

### ✔ 1. Dataset Preprocessing

* Removes unwanted images
* Splits dataset into **Train (80%)** and **Validation (20%)**
* Automatically creates folder structure

### ✔ 2. Deep Learning Model (MobileNetV2)

* Pretrained on ImageNet
* Feature extractor frozen
* Custom classification head added
* Supports **3 cancer categories**

### ✔ 3. Training Enhancements

* Data augmentation
* Class weight balancing
* Callbacks:

  * EarlyStopping
  * ReduceLROnPlateau
  * ModelCheckpoint (best model saved)

### ✔ 4. Interactive Frontend (Gradio)

* Upload image
* See predicted class
* Confidence probability for each category


### 2️⃣ Create a virtual environment (Windows PowerShell)

```
python -m venv env
.\env\Scripts\Activate.ps1
```

### 3️⃣ Install dependencies

```
pip install -r requirements.txt
```

---

## 📦 Dataset Setup

Place your sorted dataset here:

```
dataset/sorted_Images/
│── BEN/
│── BCC/
└── MEL/
```

Each folder must contain the corresponding skin lesion images.

---

## 🔄 Running Preprocessing

This will clean + split the dataset into train/validation folders:

```
python src/preprocess.py
```

---

## 🎯 Training the Model

Runs MobileNetV2 training & saves the best model:

```
python src/train.py
```

The trained model will be saved at:

```
model/model_best.keras
```

---

## 🌐 Running the Gradio App (Frontend)

Launch the interactive UI:

```
python src/app.py
```

A local URL will appear:

```
http://127.0.0.1:7860/
```

Upload an image → get prediction instantly.

---

## 📊 Model Architecture

* **Base Model:** MobileNetV2 (pretrained on ImageNet, frozen)
* **Added Layers:**

  * GlobalAveragePooling2D
  * Dense (256) + ReLU
  * BatchNormalization
  * Dropout (0.3)
  * Dense(3) Softmax output

---

## 🧠 Classes in This Project

| Class   | Meaning              |
| ------- | -------------------- |
| **BEN** | Benign skin lesion   |
| **BCC** | Basal Cell Carcinoma |
| **MEL** | Melanoma (dangerous) |

---

## 🧪 Technologies Used

* Python
* TensorFlow / Keras
* NumPy
* Scikit-learn
* Pillow
* Gradio
* Matplotlib

---

## 🏁 Final Notes

This project demonstrates:

* End-to-end ML pipeline
* Transfer learning
* Handling imbalanced datasets
* Real-world deployment using Gradio

It is suitable for academic submission, portfolio use, or as a base for future medical imaging projects.

Just tell me — I will prepare it.
