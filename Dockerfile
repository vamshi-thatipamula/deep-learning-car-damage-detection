# 1. Start from a small Linux system with Python 3.14
FROM python:3.14-slim

# 2. Work inside the folder /app in the container
WORKDIR /app

# 3. Install the libraries (CPU-only PyTorch keeps the container much smaller)
COPY requirements.txt .
RUN pip install --no-cache-dir \
    --extra-index-url https://download.pytorch.org/whl/cpu \
    -r requirements.txt

# 4. Copy the app code and the trained model
COPY model_helper.py app.py server.py start.sh ./
COPY saved_models/ ./saved_models/
RUN chmod +x start.sh

# 5. Open the ports: 8000 = FastAPI, 8501 = Streamlit
EXPOSE 8000 8501

# 6. Tell the Streamlit app to use the FastAPI server inside this container
ENV API_URL=http://localhost:8000/predict

# 7. Start both the FastAPI server and the Streamlit app
CMD ["./start.sh"]