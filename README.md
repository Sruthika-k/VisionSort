<div align="center">
  <h1>🌍 VisionSort: AI-Based Multi-Category Waste Classification System</h1>
  <p><i>An intelligent computer vision solution for automated waste sorting and recycling.</i></p>
</div>

## 📖 Project Overview
**VisionSort** is an AI-driven waste classification application that leverages Deep Learning to automatically categorize different types of solid waste. By classifying waste into multiple distinct categories, the project aims to streamline the recycling process, minimize human error, and contribute to a more sustainable and eco-friendly environment. 

## ❓ Problem Statement
With the rapid increase in urbanization and population, solid waste management has become a critical global challenge. Improper waste sorting at the source leads to contamination of recyclable materials, filling up landfills at an alarming rate, and causing severe environmental degradation. Manual sorting is labor-intensive, inefficient, and hazardous to health. There is an urgent need for an automated, scalable, and accurate system to sort waste at collection and processing centers.

## 🎯 Objectives
* To develop a robust Deep Learning model capable of classifying waste images into 6 standard categories.
* To apply transfer learning techniques (EfficientNetV2) to achieve high accuracy with limited computational resources.
* To design an intuitive, responsive, and modern Web Application that allows users to upload images and receive real-time classification results.
* To structure the project in a modular, professional manner suitable for deployment and future scaling.

## ✨ Features
* **Multi-Class Categorization**: Accurately classifies waste into Cardboard, Glass, Metal, Paper, Plastic, and Trash.
* **High Accuracy Model**: Utilizes state-of-the-art EfficientNetV2B2 architecture with custom classification heads and data augmentation.
* **Modern Web Interface**: Built with Gradio featuring a sleek, dark-themed responsive UI.
* **Real-time Predictions**: Instantly provides the top 3 predicted categories with confidence percentages.
* **End-to-End Pipeline**: A fully functional pipeline from data ingestion (Kaggle API) to training, evaluation, and inference.

## 📊 Dataset
The model is trained on the **TrashType Image Dataset**, dynamically fetched via `kagglehub`.
* **Total Images**: 2,527 high-quality images.
* **Classes**: `Cardboard`, `Glass`, `Metal`, `Paper`, `Plastic`, `Trash`.
* **Split**: Configured for 80% Training, 10% Validation, and 10% Test.

## 🧠 Model Architecture
* **Base Model**: Pre-trained **EfficientNetV2B2** (initialized with ImageNet weights).
* **Fine-Tuning**: The first 100 layers are frozen to retain extracted low-level features.
* **Custom Classification Head**: 
  * `GlobalAveragePooling2D`
  * `Dropout(0.3)` to prevent overfitting.
  * `Dense(6, activation='softmax')` for multi-class probability output.
* **Optimizer**: Adam (learning rate = 1e-4) with Sparse Categorical Crossentropy loss.
* **Callbacks**: EarlyStopping implemented to restore the best weights based on validation loss.

## 💻 Technology Stack
* **Language**: Python 3.8+
* **Deep Learning Framework**: TensorFlow / Keras
* **Data Processing & Visualization**: NumPy, Matplotlib, Seaborn, Scikit-learn
* **Web Framework**: Gradio
* **Dataset Management**: Kagglehub

## 📁 Folder Structure
```text
VisionSort/
├── assets/               # Performance plots and metrics
├── docs/                 # System architecture documentation
├── models/               # Artifact store for saved model weights (.keras)
├── notebooks/            # Jupyter notebooks for training
├── scripts/              # Utility scripts for extracting and generating assets
├── Dockerfile            # Containerization setup for deployment
├── app.py                # Web application inference code
├── requirements.txt      # Pinned Python dependencies
└── README.md             # Project documentation
```

## 🛠 Installation

1. **Clone the Repository**
   ```bash
   git clone https://github.com/your-username/VisionSort.git
   cd VisionSort
   ```

2. **Set up a Virtual Environment (Optional but Recommended)**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows use `venv\Scripts\activate`
   ```

3. **Install Dependencies**
   ```bash
   pip install tensorflow keras scikit-learn matplotlib seaborn kagglehub gradio pillow numpy
   ```

## 🚀 Usage

### 1. Train the Model
Before running the application, you must train the model and generate the weight files:
* Navigate to the `notebooks/` directory.
* Open `GarbageClassification.ipynb` in Jupyter Notebook or VS Code.
* Run all cells. The notebook will automatically download the dataset, train the model, and save it as `EfficientNetV2B2.keras` in the `models/` directory.

### 2. Launch the Web Application
Once the model is trained, you can run the Gradio application directly from the root directory:
```bash
python app.py
```
* The application will start on a local server.
* Open your browser and navigate to `http://localhost:7860`.
* Upload a waste image to get real-time sorting recommendations!

### 3. Containerized Deployment (Docker)
For production deployment, you can run the entire application using Docker:
```bash
# Build the Docker image
docker build -t visionsort-app .

# Run the container
docker run -p 7860:7860 visionsort-app
```
The application will be accessible at `http://localhost:7860`.

## 📈 Evaluation & Results
The model's performance was evaluated meticulously using a 10% isolated test set. The use of robust Data Augmentation techniques allowed the EfficientNetV2B2 model to generalize exceptionally well without overfitting.

### Training & Validation Metrics
| Accuracy | Loss |
| :---: | :---: |
| ![Training Validation Accuracy](assets/training_validation_accuracy.png) | ![Training Validation Loss](assets/training_validation_loss.png) |

### Confusion Matrix
The confusion matrix below demonstrates the model's high precision and recall across all 6 waste categories:

![Confusion Matrix](assets/confusion_matrix.png)

### Classification Report
A detailed breakdown of the model's metrics per class:

![Classification Report](assets/classification_report.png)

### Sample Predictions
Real-time qualitative evaluation showing True vs. Predicted classes:

![Sample Predictions](assets/sample_predictions.png)

## 🔮 Future Scope
* **Mobile Application**: Deploying the model using TensorFlow Lite for on-the-go waste classification via smartphones.
* **Hardware Integration**: Integrating the vision system with an IoT-based smart dustbin or robotic sorting arm (e.g., using Raspberry Pi or Arduino).
* **Expanded Dataset**: Incorporating more diverse classes such as E-waste, Organic waste, and Hazardous waste to increase the system's utility.

## 👨‍💻 Author
**[Your Name / AICTE Intern]**
* GitHub: [@your-username](https://github.com/your-username)
* LinkedIn: [Your Profile](https://linkedin.com/in/your-profile)