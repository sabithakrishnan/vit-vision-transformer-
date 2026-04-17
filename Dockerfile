FROM tensorflow/tensorflow:latest-jupyter
WORKDIR /tf
RUN pip install --no-cache-dir matplotlib numpy pillow
COPY Vit.ipynb /tf/
EXPOSE 8888
