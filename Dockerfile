FROM python:3.11-bullseye
WORKDIR /app
RUN apt-get update && apt-get install -y \
build-essential \
libatlas-base-dev \
gfortran \
libopenblas-dev \
liblapack-dev \
&& rm -rf /var/lib/apt/lists/*


COPY requirements.txt ./
RUN --mount=type=cache,target=/root/.cache/pip \
pip install -r requirements.txt


COPY app.py ./
COPY model.pkl ./
COPY model_meta.json ./


EXPOSE 8501
CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]
