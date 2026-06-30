# VisionSort Architecture & Design Decisions

## 1. System Overview
VisionSort is an end-to-end Machine Learning system designed to classify waste into 6 categories. The pipeline consists of three major components:
- **Data Ingestion**: Programmatic download of the Kaggle dataset.
- **Model Training**: A Jupyter Notebook environment for fine-tuning a pre-trained EfficientNetV2 model.
- **Inference Service**: A Gradio web application for real-time image classification.

## 2. Model Selection: EfficientNetV2B2
EfficientNetV2 was chosen due to its optimal balance between accuracy and computational efficiency. Unlike traditional ResNets or VGGs, EfficientNetV2 scales depth, width, and resolution evenly.
- **Frozen Layers**: The first 100 layers are frozen. This retains the generic edge/texture detection capabilities learned from ImageNet, reducing training time and preventing overfitting on our relatively small waste dataset (2.5k images).
- **Custom Head**: A Global Average Pooling layer followed by a Dropout (0.3) layer and a Dense Softmax layer ensures the model specifically learns to classify the 6 waste classes without memorizing the training data.

## 3. Deployment Architecture
The repository is structured to separate concerns:
- `notebooks/` handles exploratory data analysis, data augmentation, and model training.
- `models/` serves as the artifact store for the compiled `.keras` weights.
- `app/` contains the presentation layer and inference logic.

To facilitate production readiness, a `Dockerfile` is provided at the root level, allowing the entire system (model weights + Gradio server) to be containerized and deployed to cloud services like AWS ECS, Google Cloud Run, or HuggingFace Spaces seamlessly.
