# A wheel of marble-quantum installed alone on one Linux, where tools/wheel_check.py must pass. From the repository's
# root, with the wheel in dist/ (the image must have a Python 3.12 or later with venv; SETUP installs what it lacks):
#
#   docker build -f tools/wheel/try.Dockerfile --build-arg IMAGE=python:3.13-slim .
#   docker build -f tools/wheel/try.Dockerfile --build-arg IMAGE=ubuntu:24.04 \
#     --build-arg SETUP="apt-get update && apt-get install -y python3-venv" .
#
# The build succeeds only if the check passes.
ARG IMAGE=python:3.12-slim
FROM ${IMAGE}
ARG SETUP=true
ARG PYTHON=python3
RUN sh -c "$SETUP"
COPY dist/ /wheel/
COPY tools/wheel_check.py /wheel/
RUN $PYTHON -m venv /try && /try/bin/python -m pip install --quiet /wheel/marble_quantum-*.whl \
 && cd /tmp && /try/bin/python /wheel/wheel_check.py
