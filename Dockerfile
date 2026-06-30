FROM python:3.10-slim

WORKDIR /workspace

# Copy requirements
COPY requirements.txt .

# Install dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy the app and models
COPY app.py .
COPY models/ models/

# Expose the Gradio port
EXPOSE 7860

# Run the Gradio application
CMD ["python", "app.py"]
