#!/bin/sh
# Start the FastAPI server in the background
uvicorn server:app --host 0.0.0.0 --port 8000 &

# Start the Streamlit app
streamlit run app.py --server.address=0.0.0.0 --server.port=8501