"""
The simulated Confluence and Databricks as one HTTPS server with a certificate of a private company CA.
`/control/...` is for the rehearsal: it changes pages and makes the wiki fail.
"""
from __future__ import annotations

import base64
import datetime as dt
import sys
from pathlib import Path
from typing import Any

import httpx

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), "/app/tests", str(HERE.parents[1] / "tests")] if len(HERE.parents) > 1 else [str(HERE), "/app/tests"]
HOST = "saas.brightcart.test"


def make_certificates(folder: Path) -> None:
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.x509.oid import NameOID

    now = dt.datetime.now(dt.timezone.utc)

    def make(name: str, issuer: Any, key: Any, sign_with: Any, extensions: list[tuple[Any, bool]]) -> Any:
        b = (
            x509.CertificateBuilder().subject_name(x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, name)])).issuer_name(issuer)
            .public_key(key.public_key()).serial_number(x509.random_serial_number()).not_valid_before(now - dt.timedelta(days=1)).not_valid_after(now + dt.timedelta(days=365))
        )  # fmt: skip
        for ext, critical in extensions:
            b = b.add_extension(ext, critical)
        return b.sign(sign_with, hashes.SHA256())

    ca_key, key = ec.generate_private_key(ec.SECP256R1()), ec.generate_private_key(ec.SECP256R1())
    ca_name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "BrightCart Rehearsal CA")])
    usage = x509.KeyUsage(True, False, False, False, False, True, True, False, False)
    ca = make("BrightCart Rehearsal CA", ca_name, ca_key, ca_key, [(x509.BasicConstraints(True, None), True), (usage, True), (x509.SubjectKeyIdentifier.from_public_key(ca_key.public_key()), False)])
    names = x509.SubjectAlternativeName([x509.DNSName(HOST), x509.DNSName("localhost")])
    cert = make(HOST, ca_name, key, ca_key, [(x509.BasicConstraints(False, None), True), (names, False), (x509.AuthorityKeyIdentifier.from_issuer_public_key(ca_key.public_key()), False)])
    (folder / "ca.pem").write_bytes(ca.public_bytes(serialization.Encoding.PEM))
    (folder / "server.pem").write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    (folder / "server.key").write_bytes(key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()))


def build_app() -> Any:
    from company import DDL, LAKE_CLIENT, LAKE_SECRET, PEOPLE, WIKI, WIKI_TOKEN, WIKI_USER
    from fastapi import FastAPI, Request, Response
    from test_content_sources import Cloud

    from enterprise_kg_fabric.adapters.warehouse_adapters import build_unity_catalog_benchmark_asgi_app, ddl_to_unity_catalog_tables

    wiki = Cloud()
    wiki.page_size = 40
    wiki.space = [{"principal": {"type": "group", "id": "staff"}, "operation": {"key": "read", "targetType": "space"}}]
    insiders = [w for w, p in PEOPLE.items() if p.get("tenant_id") is None]
    wiki.groups = {g: [w for w in insiders if g in PEOPLE[w]["groups"]] for g in ("staff", "stores", "service", "finance", "hr", "data-users")}
    state = {"down": False}
    login = "Basic " + base64.b64encode(f"{WIKI_USER}:{WIKI_TOKEN}".encode()).decode()

    def limit(pid: str, group: str) -> None:
        wiki.limits.pop(pid, None)
        if group:
            wiki.limits[pid] = ("VIEW_RESTRICTED", [("read", "group", group)])

    def reset() -> None:
        wiki.pages.clear()
        wiki.limits.clear()
        for pid, (title, text, group) in WIKI.items():
            wiki.page(pid, text, title)
            limit(pid, group)

    reset()
    schemas = {s: ddl_to_unity_catalog_tables(ddl, catalog_name="retail_prod", schema_name=s) for s, ddl in DDL.items()}
    app = FastAPI()
    app.mount("/lake", build_unity_catalog_benchmark_asgi_app(catalog_name="retail_prod", schemas_by_name=schemas, client_id=LAKE_CLIENT, client_secret=LAKE_SECRET))

    @app.post("/control/{what}")
    async def control(what: str, body: dict[str, Any]) -> dict[str, Any]:
        if what == "page":
            wiki.page(body["id"], body["text"], body["title"])
        elif what == "limit":
            limit(body["id"], body["group"])
        elif what == "remove":
            state["kept"] = {pid: wiki.pages.pop(pid) for pid in body["ids"] if pid in wiki.pages}
        elif what == "restore":
            wiki.pages |= state.pop("kept", {})
        elif what == "down":
            state["down"] = bool(body["down"])
        elif what == "reset":
            reset()
        return {"pages": len(wiki.pages), "ids": list(wiki.pages), "down": state["down"]}

    @app.get("/wiki/{rest:path}")
    async def confluence(rest: str, request: Request) -> Response:
        if state["down"]:
            return Response(status_code=503, headers={"retry-after": "0"})
        if request.headers.get("authorization", "") != login:
            return Response(status_code=401)
        # The small wiki of the tests knows one space, called PAY. This company calls it SHOP
        r = wiki(httpx.Request("GET", str(request.url).replace("keys=SHOP", "keys=PAY"), headers=dict(request.headers)))
        body = r.content.replace(b'"key": "PAY"', b'"key": "SHOP"').replace(b'"key":"PAY"', b'"key":"SHOP"')
        return Response(content=body, status_code=r.status_code, media_type="application/json")

    return app


if __name__ == "__main__":
    import uvicorn

    work = Path(sys.argv[1])
    uvicorn.run(build_app(), host="0.0.0.0", port=int(sys.argv[2]), ssl_certfile=str(work / "server.pem"), ssl_keyfile=str(work / "server.key"), log_level="warning")
