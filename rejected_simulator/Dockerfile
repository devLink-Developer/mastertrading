FROM python:3.11-slim
WORKDIR /observer
RUN pip install --no-cache-dir psycopg2-binary==2.9.12
COPY engine.py store.py source.py market.py report.py worker.py test_observer.py ./
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
USER 65532:65532
RUN python -m unittest test_observer
CMD ["python","worker.py"]
