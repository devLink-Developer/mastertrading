FROM python:3.11-slim
RUN pip install --no-cache-dir websockets==16.0
WORKDIR /opt
COPY *.py /opt/micro_scalping/
ENTRYPOINT ["python","-Bu","-m","micro_scalping.stream"]
