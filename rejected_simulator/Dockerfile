FROM python:3.11-slim
WORKDIR /observer
RUN pip install --no-cache-dir psycopg2-binary==2.9.12
COPY engine.py store.py source.py market.py report.py worker.py test_observer.py long_rules.py long_lab.py test_long_lab.py ./
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
USER 65532:65532
RUN python -m unittest test_observer test_long_lab
CMD ["python","worker.py"]
