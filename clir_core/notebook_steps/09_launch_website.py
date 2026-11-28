# This file launches the SETU web interface and its local services.
import os, time, subprocess, requests, sys, signal
from pathlib import Path

if WEBSITE_USE_FULL_POOL:
    from clir_core.full_qdrant import verify_full_database, URL

    live = verify_full_database(P)
    os.environ["CLIR_USE_FULL_QDRANT"] = "true"
    os.environ["CLIR_QDRANT_URL"] = URL
else:
    assert P.manifest.exists(), "Run §8 to build/verify the S4 demo database first."
    live = json.loads(P.manifest.read_text(encoding="utf8"))
    os.environ["CLIR_USE_FULL_QDRANT"] = "false"
assert (
    live.get("system") == LIVE_SYSTEM
), "Qdrant vectors and query encoder must be from the SAME model."
if WEBSITE_USE_FULL_POOL:
    assert (
        live.get("indexed") == live.get("pool_rows") and live.get("state") == "complete"
    ), "Full collection is not complete."
    print("Website verified full shared-pool passage count:", live["indexed"])
assert (
    CODE_ROOT / "web/api.py"
).exists(), "Embedded website source files are missing; rerun §1.2."

os.environ["CLIR_PROJECT_ROOT"] = str(PROJECT_ROOT)
os.environ["CLIR_LIVE_SYSTEM"] = LIVE_SYSTEM
os.environ["CLIR_ENABLE_RERANK"] = "true"
configure_hosted_generation()

PORT = 8000
SITE_LOG = "/content/setu_clir_website.log" if IN_COLAB else "./setu_clir_website.log"
if "web_server" in globals() and web_server.poll() is None:
    web_server.terminate()
    try:
        web_server.wait(timeout=12)
    except subprocess.TimeoutExpired:
        web_server.kill()
        web_server.wait()

log_stream = open(SITE_LOG, "a", buffering=1, encoding="utf8")
web_server = subprocess.Popen(
    [
        sys.executable,
        "-m",
        "uvicorn",
        "web.api:app",
        "--host",
        "0.0.0.0",
        "--port",
        str(PORT),
    ],
    cwd=str(CODE_ROOT),
    env=os.environ.copy(),
    stdout=log_stream,
    stderr=subprocess.STDOUT,
)
root_url = f"http://127.0.0.1:{PORT}"
for i in range(45):
    try:
        response = requests.get(root_url + "/api/health", timeout=2)
        response.raise_for_status()
        health = response.json()
        if health.get("status") == "ready" and health.get("system") == LIVE_SYSTEM:
            print("SETU server healthy:", health)
            break
    except requests.RequestException:
        pass
    if web_server.poll() is not None:
        raise RuntimeError(
            "Site process exited:\n" + Path(SITE_LOG).read_text(encoding="utf8")[-5000:]
        )
    time.sleep(1)
else:
    raise RuntimeError(
        "Site did not become healthy. See "
        + SITE_LOG
        + "\n"
        + Path(SITE_LOG).read_text(encoding="utf8")[-3000:]
    )

ngrok_token = project_secret("NGROK_AUTHTOKEN")

if IN_COLAB and ngrok_token:
    from pyngrok import ngrok, conf

    # Configure authentication BEFORE starting ngrok
    ngrok_token = ngrok_token.strip()
    ngrok.set_auth_token(ngrok_token)
    conf.get_default().auth_token = ngrok_token

    # Disconnect existing tunnels for this website
    try:
        for t in ngrok.get_tunnels():
            if t.config.get("addr") in (
                str(PORT),
                root_url,
                f"http://localhost:{PORT}",
            ):
                ngrok.disconnect(t.public_url)
    except Exception as error:
        print("Tunnel cleanup:", error)

    # Start public tunnel
    tunnel = ngrok.connect(addr=PORT, proto="http")
    SITE_URL = tunnel.public_url

    print("OPEN YOUR SETU RAG WEBSITE:", SITE_URL)
    display(Markdown(
        f"### [Open your multilingual SETU chat website]({SITE_URL})"
    ))
    
else:
    print("Server available locally at", root_url)
    if IN_COLAB:
        try:
            from google.colab import output

            print(
                "Colab-proxied link:",
                output.eval_js(f"google.colab.kernel.proxyPort({PORT})"),
            )
        except Exception:
            print("Add NGROK_AUTHTOKEN in Colab Secrets to generate a public tunnel.")
    else:
        print("Open", root_url, "in your browser.")
if IN_COLAB and ngrok_token and "SITE_URL" in globals():
    try:
        external = requests.get(SITE_URL.rstrip("/") + "/api/health", timeout=25)
        if external.ok and external.json().get("indexed_passages") == 500000:
            print("Public HTTPS check: HTTP 200; verified 500,000 Hindi passages.")
        else:
            print(
                "Public URL not verified (HTTP",
                external.status_code,
                "); check ngrok tunnel before presentation.",
            )
    except Exception as error:
        print(
            "Public URL check temporarily unavailable:",
            type(error).__name__,
            str(error)[:160],
        )
