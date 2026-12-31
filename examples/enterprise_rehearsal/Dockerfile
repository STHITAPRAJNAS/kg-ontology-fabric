# The production image, plus local embedding models and the pretend company. Build it from the repository root:
#   docker build -t kg-fabric:rehearsal-base .
#   docker build -t kg-fabric:rehearsal -f examples/enterprise_rehearsal/Dockerfile .
FROM kg-fabric:rehearsal-base
USER root
ENV HF_HOME=/models
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir "sentence-transformers>=3.0.0" pytest cryptography \
 && python -c "from sentence_transformers import SentenceTransformer as S; [S(m) for m in ('BAAI/bge-small-en-v1.5', 'sentence-transformers/all-MiniLM-L6-v2')]" \
 && chmod -R a+rX /models
COPY tests /app/tests
COPY examples/enterprise_rehearsal /rehearsal
USER kgfabric
