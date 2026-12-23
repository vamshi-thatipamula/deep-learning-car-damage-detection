<h1 align="center">Deep Learning Project: Car Damage Detection</h1>

<p align="center">
A Proof of Concept (POC) that classifies the condition of a car's front and rear into 6 categories (breakage, crushed or normal) from a single photo. Built with a fine-tuned ResNet-50 (transfer learning), delivered as a drag-and-drop Streamlit app, with a FastAPI server and Docker setup.
</p>

<p align="center">
<a href="https://deep-learning-car-damage-detection-app.streamlit.app"><b>👉 Try the live app</b></a>
</p>

<p align="center">
<img src="https://img.shields.io/badge/Python-3.14-blue" alt="Python">
<img src="https://img.shields.io/badge/PyTorch-2.15-orange" alt="PyTorch">
<img src="https://img.shields.io/badge/Torchvision-0.29-orange" alt="Torchvision">
<img src="https://img.shields.io/badge/scikit--learn-Evaluation-yellow" alt="scikit-learn">
<img src="https://img.shields.io/badge/Optuna-Tuning-purple" alt="Optuna">
<img src="https://img.shields.io/badge/Streamlit-App-red" alt="Streamlit">
<img src="https://img.shields.io/badge/FastAPI-API-teal" alt="FastAPI">
<img src="https://img.shields.io/badge/Docker-Container-blue" alt="Docker">
</p>

---

## 1. Project Overview

A services company was asked by an automotive client to develop a **Proof of Concept (POC)** for automated car damage detection. The goal is to classify the condition of a car's front and rear into **6 categories** from a single photo:

| View | Categories |
|---|---|
| **Front** | Front Normal · Front Crushed · Front Breakage |
| **Rear** | Rear Normal · Rear Crushed · Rear Breakage |

The solution is delivered as a trained deep learning model integrated into a **Streamlit app**, where users can drag and drop an image and see the predicted category. This POC serves as a foundation for evaluating whether an automated damage detection system is viable for the client.

---

## 2. Business Problem

Checking cars for damage is a routine but manual task in the automotive industry, for example during car rental returns, insurance claims and used-car inspections. Manual inspection is **slow**, **depends on the inspector** and is **hard to scale**.

The client wants to know whether a deep learning model can **automatically classify car damage from photos**, reducing manual effort while flagging uncertain cases for a human check. A key challenge is the **small dataset** (2,300 images), since deep learning usually needs large amounts of data.

---

## 3. Project Objectives

| # | Deliverable | Status |
|---|---|---|
| 1 | Trained deep learning model for car damage detection | ✅ Fine-tuned ResNet-50 |
| 2 | Accuracy above **75%** | ✅ **81.45%** on unseen test data |
| 3 | Streamlit app with drag-and-drop image upload that displays the predicted class | ✅ Live on Streamlit Community Cloud |

**Additional work beyond the scope:** a FastAPI server for integration with other applications, a Docker setup, a confidence-based human-check warning, and hyperparameter tuning with Optuna.

---

## 4. Dataset Information & Credit

The dataset consists of **2,300 car images** showing the front or rear of a car, divided into **6 classes**:

| Class | Images | | Class | Images |
|---|---|---|---|---|
| Front Breakage | 500 | | Rear Breakage | 300 |
| Front Crushed | 400 | | Rear Crushed | 300 |
| Front Normal | 500 | | Rear Normal | 300 |
| **Front total** | **1,400** | | **Rear total** | **900** |

For training and evaluation, the images were split into **70% training (1,610)**, **15% validation (345)** and **15% test (345)**, keeping the same class mix in each set.

The dataset used in this project was provided as part of the course **Deep Learning**, conducted by **Codebasics**.

Full credit goes to the **Mr. Dhaval Patel** and the Codebasics team for providing the dataset and learning resources.

> **Note:** The dataset is not publicly available and is therefore not included in this GitHub repository due to sharing restrictions. A few sample images appear in the app screenshots for illustration only.

This project is created strictly for educational and portfolio demonstration purposes.

---

## 5. Project Architecture

![Car Damage Detection Architecture](architecture/car_damage_detection_architecture.png)

The project has three parts:

- **Training Pipeline:** the notebook prepares the data, trains and compares five models, evaluates the best one (ResNet-50) and saves it as a `.pth` file.
- **Local Deployment with Docker:** one container runs both the **Streamlit app** (for users) and the **FastAPI server** (for other applications). Streamlit sends each photo to FastAPI, which uses `model_helper.py` to load the model and make the prediction. Other apps, such as a car rental app, can call the FastAPI `/predict` endpoint directly.
- **Live Deployment:** the Streamlit app runs on **Streamlit Community Cloud**, deployed from this GitHub repository. Here, Streamlit calls `model_helper.py` directly, without FastAPI.

---

## 6. Project Workflow

1. **Data loading:** loaded 2,300 images from 6 class folders; folder names were used as labels.
2. **Data preparation:** resized all images to 224×224, normalised them with ImageNet values, and applied data augmentation (flips, small rotations, brightness/contrast changes) to training images only.
3. **Data split:** split the images into 70% training, 15% validation and 15% test, keeping the same class mix in each set.
4. **Baseline model:** trained a CNN from scratch as a starting point.
5. **Regularisation:** added Batch Normalisation, Dropout and weight decay to reduce overfitting.
6. **Transfer learning:** used EfficientNet-B0 pre-trained on ImageNet, with all layers frozen and only a new classifier trained.
7. **Fine-tuning:** used ResNet-50 pre-trained on ImageNet and also trained its last block, so it could adapt to car damage.
8. **Hyperparameter tuning:** searched dropout and learning rate for ResNet-50 with Optuna (15 trials).
9. **Model selection:** compared all models on the validation set and selected the fine-tuned ResNet-50.
10. **Final evaluation:** tested the selected model once on the unseen test set (81.45% accuracy).
11. **Saving the model:** saved the trained model as a `.pth` file.
12. **Deployment:** built a Streamlit app and a FastAPI server, packaged both with Docker, and deployed the Streamlit app on Streamlit Community Cloud.

---

## 7. Data Quality & Key Decisions

| Observation / Challenge | Decision | Reason |
|---|---|---|
| **Small dataset** (2,300 images) | Used **transfer learning** with models pre-trained on ImageNet | Pre-trained models already recognise shapes, textures and car parts, so they need far less data |
| **Class imbalance:** 1,400 front vs 900 rear images | **Stratified split** and **per-class evaluation** | Keeps the same class mix in every set, and makes sure weaker rear classes are not hidden by the overall accuracy |
| **Images of different sizes** | Resized all images to **224×224** | The model needs a fixed input size, and 224×224 matches what ResNet-50 was trained on |
| **Limited variety of photos** | **Data augmentation** (flips, small rotations, brightness/contrast) on **training images only** | Teaches the model to handle different angles and lighting, while keeping validation and test images unchanged for a fair evaluation |
| **Pre-trained models expect a specific input scale** | **ImageNet normalisation** of pixel values | Matches the input the pre-trained model learned from |
| **Fair final evaluation** | Added a separate **test set** (70 / 15 / 15 split) | The validation set was used to choose the model, so an untouched test set gives an honest final score |
| **Overfitting** in models trained from scratch | Regularisation, then **fine-tuning only the last block** of ResNet-50 | Keeps the general features from ImageNet and adapts only the most specialised layers |
| **Two similar ResNet-50 versions** (default vs Optuna-tuned) | Selected the **default settings** (Model 4a) | Higher and more stable accuracy at the end of training; the tuned version peaked slightly higher but was less stable |
| **Risk of missed damage** | **70% confidence threshold** with a human-check warning | Uncertain predictions are flagged for a person instead of being trusted blindly |
| **Reproducibility** | **Fixed random seeds** | The same split and training results can be reproduced exactly |

---

## 8. Results

### Model Comparison (Validation Set)

| Model | Approach | Trainable Parameters | Best Val Accuracy |
|---|---|---|---|
| Model 1 | CNN from scratch | 25.7 M | 57.97% |
| Model 2 | CNN from scratch + regularisation | 25.7 M | 55.94% |
| Model 3 | EfficientNet-B0 (frozen, transfer learning) | 7,686 | 66.09% |
| **Model 4a** | **ResNet-50 (fine-tuned), default settings** | **15.0 M** | **83.19%** |
| Model 4b | ResNet-50 (fine-tuned), Optuna settings | 15.0 M | 83.77% |

*Default settings: Dropout 0.5, learning rate 0.001. Optuna settings: Dropout 0.21, learning rate 0.0009.*

**Selected model:** Model 4a (fine-tuned ResNet-50). Although Model 4b reached a slightly higher peak (83.77%), Model 4a was more stable and ended training with higher accuracy (83.19% vs 81.45% at the last epoch). The difference in peak accuracy (0.6%) is within normal training variation.

### Final Performance (Test Set)

**Test accuracy: 81.45%** on 345 unseen images, above the 75% target.

| Class | Precision | Recall | F1-score |
|---|---|---|---|
| Front Breakage | 0.93 | 0.83 | 0.87 |
| Front Crushed | 0.84 | 0.72 | 0.77 |
| Front Normal | 0.78 | 0.95 | 0.86 |
| Rear Breakage | 0.74 | 0.93 | 0.82 |
| Rear Crushed | 0.82 | 0.51 | 0.63 |
| Rear Normal | 0.78 | 0.89 | 0.83 |
| **Macro average** | **0.82** | **0.80** | **0.80** |

![Test confusion matrix](images/model4a_test_confusion_matrix.png)

### Key Findings

- **Transfer learning made the biggest difference:** accuracy rose from about 58% (CNN from scratch) to 83% (fine-tuned ResNet-50).
- **Front and rear are almost never confused** (1 of 345 test images).
- **Breakage is detected well**, since cracks and broken parts are clearly visible.
- **Crushed damage is the hardest to detect:** 23 crushed cars were classified as *normal*, compared with only 8 broken ones. Rear Crushed has the lowest recall (0.51).
- **14% of damaged test cars (31 of 225) were classified as normal**, the most serious type of mistake in real use. Ways to reduce this are covered in [Recommendations](#11-recommendations) and [Future Improvements](#16-future-improvements).

---

## 9. Validation

All results in this section are for the selected model (Model 4a, fine-tuned ResNet-50).

To make sure the results can be trusted, the model was checked in several ways:

| Check | What was done | Result |
|---|---|---|
| **Held-out test set** | The model was chosen using the validation set, then evaluated **once** on a separate test set it had never seen | Test accuracy **81.45%** |
| **Validation vs test** | Compared the selected model's accuracy on both sets | 83.19% (validation) vs 81.45% (test): a small gap, so the model **generalises well** to new images |
| **Per-class metrics** | Precision, recall and F1-score for each of the 6 classes, plus a confusion matrix | Weak spots (crushed damage, especially at the rear) identified instead of hidden by the overall accuracy |
| **Consistent weak spots** | Compared the mistakes on the validation and test sets | Rear Crushed had the lowest recall on **both** sets (0.47 and 0.51), so it is a real pattern, not chance |
| **Reproducibility** | Fixed random seeds for the data split and training | Re-running the notebook gives the same results |
| **App check** | Tested the Streamlit app and FastAPI server with unseen test images | Same predictions in the notebook, the local apps, Docker and the live app |

**Recall per class: validation vs test**

| Class | Validation | Test |
|---|---|---|
| Front Breakage | 0.84 | 0.83 |
| Front Crushed | 0.87 | 0.72 |
| Front Normal | 0.95 | 0.95 |
| Rear Breakage | 0.82 | 0.93 |
| **Rear Crushed** | **0.47** | **0.51** |
| Rear Normal | 0.96 | 0.89 |

**Confusion matrices: validation vs test**

| Validation set | Test set |
|---|---|
| ![Validation confusion matrix](images/model4a_confusion_matrix.png) | ![Test confusion matrix](images/model4a_test_confusion_matrix.png) |

> **Note:** Both confusion matrices are for the same model, Model 4a (ResNet-50 with default settings). The left one shows the validation set and the right one shows the test set.

---

## 10. Application Demo

### Streamlit App (for users)

Users drag and drop a photo of a car's front or rear, and the app shows the predicted category and the model's confidence. If the confidence is below **70%**, the app asks for a human check.

👉 **Live app:** [deep-learning-car-damage-detection-app.streamlit.app](https://deep-learning-car-damage-detection-app.streamlit.app)

![Live Streamlit app](images/streamlit_live_app.png)

| Confident, correct prediction | Low confidence → human check |
|---|---|
| ![Correct prediction](images/streamlit_correct_prediction.png) | ![Low confidence warning](images/streamlit_low_confidence_warning.png) |

*Sample images are from the course dataset. See [Dataset Information & Credit](#4-dataset-information--credit).*

### FastAPI Server (for other applications)

Other applications, such as a car rental app, can send a photo to the `/predict` endpoint and receive the prediction as JSON:

```json
{
  "prediction": "Rear Normal",
  "confidence": 67.0,
  "needs_human_review": true
}
```

| Request | Response |
|---|---|
| ![FastAPI request](images/fastapi_request.png) | ![FastAPI response](images/fastapi_response.png) |

### Docker

The Streamlit app and the FastAPI server run together in one Docker container.

| Docker image | Running container |
|---|---|
| ![Docker image](images/docker_images.png) | ![Docker container](images/docker_container.png) |

---

## 11. Recommendations

Based on the results, these are the recommendations for the client before moving beyond the POC:

1. **Use the model as decision support, not full automation.** Accept confident predictions automatically and send uncertain ones (below 70% confidence) to a human inspector.
2. **Be extra careful with "Normal" predictions.** Missing damage is the most serious mistake, so consider a stricter rule for "Normal", for example requiring a higher confidence before a car is classified as normal.
3. **Set photo guidelines for staff.** Clear, well-lit photos of the full front or rear, taken from a similar distance, match the training data and give more reliable results.
4. **Collect more data, especially rear and crushed damage.** These are the weakest classes; more examples would directly improve them.
5. **Turn human corrections into training data.** Every case an inspector reviews and corrects can be added to the dataset, so the model keeps improving over time.
6. **Run a pilot with real photos before rollout.** Test the model on photos from the client's actual process and monitor its accuracy before relying on it.
7. **Protect the API before connecting it to the client's systems.** Add access control (for example API keys), so only the client's approved applications can send photos to the model.

---

## 12. Assumptions & Limitations

### Assumptions

- Each photo shows **one car**, from the **front or rear**, with the damaged area visible.
- Each photo belongs to **one category only** (one type of damage per photo).
- The labels in the dataset are **correct**.
- Real-world photos will be **similar** to the training photos (angle, distance, lighting).

### Limitations

- **Only front and rear views:** side views, interiors or non-car images will still be assigned one of the six categories, because the model has no "other" option.
- **Subtle crushed damage is often missed:** small dents can look like undamaged cars (Rear Crushed recall: 0.51).
- **Small dataset:** 2,300 images is small for deep learning, so performance may drop on very different photos (night, rain, unusual car models).
- **Class imbalance:** fewer rear images (900) than front images (1,400), which likely contributes to weaker rear results.
- **No damage location or severity:** the model says *what type* of damage it is, but not *where* it is on the car or *how serious* it is.
- **Confidence is a guide, not a guarantee:** the model can sometimes be confidently wrong, so the 70% threshold reduces but does not remove the risk of mistakes.
- **Free hosting limits:** the live app runs on Streamlit Community Cloud's free plan, which can be slow at times and goes to sleep when unused.

---

## 13. Tech Stack & Skills

### Tech Stack

| Area | Tools |
|---|---|
| **Programming** | Python 3.14, Jupyter Notebook |
| **Deep learning** | PyTorch, Torchvision (ResNet-50, EfficientNet-B0) |
| **Data & evaluation** | scikit-learn, Pandas, NumPy, Matplotlib |
| **Hyperparameter tuning** | Optuna |
| **App & API** | Streamlit, FastAPI, Uvicorn |
| **Deployment** | Docker, Streamlit Community Cloud |
| **Version control** | Git, GitHub |
| **Diagrams** | draw.io |

### Skills Demonstrated

- **Computer vision:** image classification into 6 categories
- **Deep learning:** building CNNs from scratch, with regularisation (BatchNorm, Dropout, weight decay)
- **Transfer learning & fine-tuning:** frozen EfficientNet-B0 and fine-tuned ResNet-50
- **Data preparation:** resizing, normalisation, data augmentation, stratified train/validation/test split
- **Hyperparameter tuning:** systematic search with Optuna
- **Model evaluation:** accuracy, precision, recall, F1-score, confusion matrices, overfitting analysis
- **Reproducibility:** fixed random seeds and pinned library versions
- **API development:** a FastAPI prediction service with input validation
- **Containerisation:** Docker image running Streamlit and FastAPI together
- **Deployment:** live Streamlit app on Streamlit Community Cloud
- **Business thinking:** translating model results into business risks, such as damaged cars being classified as normal, and recommending a human review step for uncertain cases

---

## 14. Project Structure

```
deep-learning-car-damage-detection/
├── car_damage_detection.ipynb    # Data preparation, model training, evaluation
├── model_helper.py               # Loads the saved model and makes predictions
├── app.py                        # Streamlit app (for users)
├── server.py                     # FastAPI server (for other applications)
├── saved_models/
│   └── car_damage_resnet50.pth   # Trained model (ResNet-50, Model 4a)
├── architecture/
│   ├── car_damage_detection_architecture.png     # Architecture diagram
│   └── car_damage_detection_architecture.drawio  # Editable diagram (draw.io)
├── images/                       # Training charts, confusion matrices, app screenshots
├── Dockerfile                    # Recipe for building the Docker image
├── start.sh                      # Starts FastAPI and Streamlit inside the container
├── requirements.txt              # Python libraries and versions
├── .dockerignore                 # Files excluded from the Docker image
├── .gitignore                    # Files excluded from GitHub
└── README.md                     # Project documentation
```
---

## 15. How to Run

### Option 1: Live app (no installation)

👉 [deep-learning-car-damage-detection-app.streamlit.app](https://deep-learning-car-damage-detection-app.streamlit.app)

> The app may take a moment to wake up if it hasn't been used recently.

### Option 2: Docker (Streamlit + FastAPI together)

Requires [Docker](https://www.docker.com/) to be installed and running.

```bash
git clone https://github.com/vamshi-thatipamula/deep-learning-car-damage-detection.git
cd deep-learning-car-damage-detection

docker build -t car-damage-detection .
docker run --rm -p 8000:8000 -p 8501:8501 car-damage-detection
```

Then open:
- **Streamlit app:** http://localhost:8501
- **FastAPI docs:** http://localhost:8000/docs

### Option 3: Local Python (Python 3.14)

```bash
git clone https://github.com/vamshi-thatipamula/deep-learning-car-damage-detection.git
cd deep-learning-car-damage-detection

pip install -r requirements.txt
streamlit run app.py
```

Then open http://localhost:8501.

> To run the Streamlit app together with the FastAPI server, use Option 2 (Docker).

### Re-training the model

The notebook `car_damage_detection.ipynb` shows the full training process. Re-running it requires the dataset, which is not included in this repository (see [Dataset Information & Credit](#4-dataset-information--credit)).

---

## 16. Future Improvements

**Model**
- **Penalise missed damage more:** use class weights during training, so damaged cars are less often classified as normal.
- **Save the best epoch:** use early stopping and keep the model from its best epoch instead of the last one.
- **Fine-tune more layers:** unfreeze more of ResNet-50 with a smaller learning rate, or try newer architectures.
- **Better confidence scores:** calibrate the model's confidence (e.g. temperature scaling), so the 70% threshold is more reliable.

**Data**
- **More images**, especially rear and crushed damage, and photos in different lighting and weather.
- **An "Other" category** (side views, interiors, non-car images), or a check that the photo shows a car's front or rear before classifying it.

**Features**
- **Damage location:** show *where* the damage is on the car, for example with heatmaps (Grad-CAM) or object detection.
- **Damage severity:** estimate how serious the damage is (minor, moderate, severe).

**Deployment**
- **Deploy the FastAPI server online** as a separate service, with API key authentication.

---

## 17. Conclusion

This Proof of Concept shows that automated car damage detection from photos is **viable**, even with a small dataset of 2,300 images.

- **All deliverables were met:** a trained deep learning model, **81.45% accuracy on unseen test data** (above the 75% target), and a drag-and-drop Streamlit app.
- **Transfer learning was the key:** fine-tuning a pre-trained ResNet-50 raised accuracy from about 58% (CNN from scratch) to 83% on the validation set.
- **The model is reliable for front vs rear and for visible breakage**, but **subtle crushed damage** is still often classified as normal.
- **Beyond the scope**, the project added a FastAPI server for integration with other applications, a Docker setup, a live deployment, and a confidence-based human check.

**Recommendation:** the model is ready to be tested as a **decision-support tool**, handling clear cases automatically while uncertain cases are reviewed by a person. With more data, especially rear and crushed damage, it can be developed further towards a production system.



