# Pull base image
FROM python:3.8-bullseye

RUN apt-get -y update && \
    apt-get install -y --fix-missing \
    build-essential \
    cmake \
    gfortran \
    git \
    wget \
    gnupg \
    curl \
    graphicsmagick \
    libgraphicsmagick1-dev \
    libatlas-base-dev \
    libavcodec-dev \
    libavformat-dev \
    libboost-all-dev \
    libgtk2.0-dev \
    libjpeg-dev \
    liblapack-dev \
    libswscale-dev \
    pkg-config \
    python3-dev \
    python3-numpy \
    software-properties-common \
    zip \
    && apt-get clean && rm -rf /tmp/* /var/tmp/*


RUN echo "deb http://apt.postgresql.org/pub/repos/apt/ bullseye-pgdg main" > /etc/apt/sources.list.d/pgdg.list
RUN wget http://apt.postgresql.org/pub/repos/apt/ACCC4CF8.asc
RUN apt-key add ACCC4CF8.asc

RUN apt-get update \
    && apt-get install postgresql-client-12 -y \
    && apt-get clean

WORKDIR /code/
# Install dependencies
COPY ./requirements.txt /code/requirements.txt
RUN pip install --upgrade pip
RUN pip install -r requirements.txt
RUN pip install dlib deepface==0.0.93 keras Keras-Preprocessing tensorboard tensorboard-plugin-wit tensorflow tensorflow-estimator

# Set environment varibles
ENV PYTHONDONTWRITEBYTECODE 1
ENV PYTHONUNBUFFERED 1
# Install Face-Recognition Python Library
RUN pip install face-recognition


COPY . /code/

EXPOSE 7000

COPY ./dev.sh /dev.sh
RUN chmod +x /dev.sh

CMD ["/dev.sh"]