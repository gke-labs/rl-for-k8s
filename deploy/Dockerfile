# rl-scheduler image: the schedgym package, CPU-only JAX, and one trained
# checkpoint. Build from the repo root:
#   docker build -f deploy/Dockerfile -t rl-scheduler:dev .
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    JAX_PLATFORMS=cpu

# Versions match requirements-lock.txt (CPU jaxlib, no CUDA plugin).
RUN pip install \
      jax==0.10.2 jaxlib==0.10.2 flax==0.12.7 optax==0.2.8 distrax==0.1.9 \
      chex==0.1.92 numpy==2.5.1 PyYAML==6.0.3 kubernetes==37.0.3

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-deps .

ARG CHECKPOINT=runs/si3_L3_si30_ppo_kl0.5/checkpoints/si.pkl
COPY ${CHECKPOINT} /app/checkpoints/policy.pkl
ENV RL_SCHEDULER_CHECKPOINT=/app/checkpoints/policy.pkl

USER 65534:65534
ENTRYPOINT ["python", "-m", "schedgym.k8s.scheduler"]
