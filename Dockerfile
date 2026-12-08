# One image for both the gateway and the mock replicas; docker-compose picks the command.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app

# Dependencies first, in their own layer, so code changes don't reinstall them.
COPY pyproject.toml ./
RUN python -c "import tomllib; print('\n'.join(tomllib.load(open('pyproject.toml','rb'))['project']['dependencies']))" \
      > /tmp/requirements.txt \
 && pip install -r /tmp/requirements.txt

COPY gateway/ gateway/
COPY mockmodel/ mockmodel/
RUN pip install --no-deps .

RUN useradd --system --uid 10001 app
USER app
EXPOSE 8000

# One process per container; scale with more containers. Uvicorn's own workers would each keep separate
# in-flight counts, which is the same as more containers but harder to see in metrics.
CMD ["uvicorn", "--factory", "gateway.main:create_app", "--host", "0.0.0.0", "--port", "8000", "--no-access-log"]
