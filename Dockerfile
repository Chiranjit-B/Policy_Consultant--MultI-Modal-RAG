FROM python:3.12-slim

WORKDIR /app

# Create non-root user required by Hugging Face Spaces
RUN useradd -m -u 1000 user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    PYTHONUNBUFFERED=1

COPY requirements-app.txt .
RUN pip install --no-cache-dir -r requirements-app.txt

COPY pyproject.toml README.md ./
COPY configs ./configs
COPY src ./src
COPY .streamlit ./.streamlit
COPY app.py .

RUN pip install --no-cache-dir --no-deps -e . && \
    mkdir -p /app/logs && \
    chown -R user:user /app

USER user

EXPOSE 7860

CMD ["streamlit", "run", "app.py", "--server.port=7860", "--server.address=0.0.0.0"]
