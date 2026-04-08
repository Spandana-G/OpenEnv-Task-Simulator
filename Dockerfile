FROM python:3.11-slim

# Set up working directory
WORKDIR /app

# Copy requirement and install
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy everything else
COPY . .

# Set up environment variables
ENV PYTHONUNBUFFERED=1

# For testing standard OpenEnv compliance or starting the inference baseline
CMD ["streamlit", "run", "ui/app.py", "--server.port=7860", "--server.address=0.0.0.0"]
