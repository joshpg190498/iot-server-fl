"""Model registry of the FL server (MLOps, step B1).

- ``models``: registers a version (MODEL / MODEL_VERSION), uploads its files to the
  models bucket (S3) with the layout ``<name>/<version>/model.tflite`` and keeps its
  life cycle (candidate, approved, published, archived).
Devices download a version only through the mTLS artifact gateway (iot-server-background).
"""
