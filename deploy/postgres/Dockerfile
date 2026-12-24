# PostgreSQL with pgvector (vector index) and pg_textsearch (BM25 index), both open source under the PostgreSQL License.
# The service also runs without pg_textsearch, but it then works out the keyword ranking itself, which is much slower on large tenants.
FROM pgvector/pgvector:pg17

ARG PG_TEXTSEARCH=1.7.0
ARG TARGETARCH=amd64
ARG SHA_amd64=16deee97622f9b34cd2afd72a34aa960347a67d51025910e43e8e3cf7205a6cd
ARG SHA_arm64=246e6e5da1ff79e6dac1ef52a3ee30582f84fa0704c5b7b785bc88aaa897b181

RUN set -eu; apt-get update; apt-get install -y --no-install-recommends ca-certificates curl unzip; \
    if [ "$TARGETARCH" = arm64 ]; then sha=$SHA_arm64; else sha=$SHA_amd64; fi; \
    curl -fsSL -o /tmp/x.zip "https://github.com/timescale/pg_textsearch/releases/download/v${PG_TEXTSEARCH}/pg-textsearch-v${PG_TEXTSEARCH}-pg17-${TARGETARCH}.zip"; \
    echo "$sha  /tmp/x.zip" | sha256sum -c -; unzip -q /tmp/x.zip -d /tmp/x; \
    find /tmp/x -name '*.deb' -exec apt-get install -y --no-install-recommends {} +; \
    test -f /usr/lib/postgresql/17/lib/pg_textsearch.so; \
    apt-get purge -y curl unzip; apt-get autoremove -y; rm -rf /tmp/x /tmp/x.zip /var/lib/apt/lists/*

CMD ["postgres", "-c", "shared_preload_libraries=pg_textsearch"]
