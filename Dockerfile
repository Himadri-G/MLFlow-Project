FROM python:3.8-slim-buster

WORKDIR /App

# Copy only requirements first to leverage Docker layer caching
COPY requirements.txt .

# Install dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy the application code into the image
COPY . .

# Expose the port Uvicorn will listen on
EXPOSE 8000

# Run the FastAPI app with Uvicorn (exec form)
CMD ["sh", "-c", "uvicorn App:app --host 0.0.0.0 --port ${PORT:-8000}"]

