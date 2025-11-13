FROM python:3.13-slim

WORKDIR /app

# Copy requirements
COPY requirements.txt ./requirements.txt

# Install dependencies
RUN apt-get update && apt-get install -y \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libxrender1 \
    gcc \
    g++ \
    build-essential
RUN pip install --upgrade pip
RUN pip3 install -r requirements.txt

# Expose port
EXPOSE 8501

# Copy all the files needes for the application
COPY app.py /app
# COPY app.py /app
ADD model /app/model

# Create an entry point to make the image executable
ENTRYPOINT ["streamlit", "run"]
# Run the application app.py otherwise app_pipeline.py for the pipeline
CMD ["app.py"]
