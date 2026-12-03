FROM python:3.10-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    libusb-1.0-0 \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir \
    requests \
    numpy \
    opencv-python-headless \
    ultralytics \
    pyrealsense2==2.53.1.4623

WORKDIR /workspace
