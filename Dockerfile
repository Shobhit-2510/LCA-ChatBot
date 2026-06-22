# Hugging Face Spaces (Docker SDK) image for the Streamlit RAG chatbot.
# HF retired the standalone Streamlit SDK, so Streamlit now runs via Docker.
FROM python:3.11-slim

# Run as a non-root user (HF Spaces convention: UID 1000) with a writable HOME
# so the bge-large model can cache under ~/.cache/huggingface at first boot.
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    HF_HOME=/home/user/.cache/huggingface

WORKDIR /home/user/app

# Install deps first so this layer is cached across code changes.
COPY --chown=user requirements.txt ./
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements.txt

# Copy the app and the committed chroma_db/ vector store (resolved via Git LFS
# in the HF build context).
COPY --chown=user . .

# HF Spaces expects the app on port 7860. CORS/XSRF are disabled because the
# Space is served inside an iframe.
EXPOSE 7860
CMD ["streamlit", "run", "app/streamlit_app.py", \
     "--server.port=7860", "--server.address=0.0.0.0", \
     "--server.headless=true", \
     "--server.enableCORS=false", "--server.enableXsrfProtection=false"]
