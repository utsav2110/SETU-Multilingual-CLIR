# This file installs, launches, snapshots, and populates a full-pool Qdrant vector database.
from __future__ import annotations
import json, os, platform, shutil, subprocess, tarfile, tempfile, time, urllib.request
from pathlib import Path
import numpy as np
import requests
from qdrant_client import QdrantClient, models
from .artifacts import iter_pool
from .config import SYSTEMS

SYSTEM = "S4_bgem3_dense"
COLLECTION = "hindi_evidence"
PORT = 6339
URL = f"http://127.0.0.1:{PORT}"
QDRANT_VERSION = "v1.20.1"
RUNTIME_ROOT = Path("/content/setu_qdrant_full")
STORAGE = RUNTIME_ROOT / "storage"
SNAPSHOT_DIR = RUNTIME_ROOT / "snapshots"
BIN = RUNTIME_ROOT / "bin" / "qdrant"
LOG = RUNTIME_ROOT / "qdrant.log"
SERVER = None


def _paths(p):
    base = p.root / "artifacts" / "vector_db"
    return (
        base / "qdrant_full_s4.snapshot",
        base / "qdrant_full_s4.manifest.json",
        base / "qdrant_full_s4.checkpoint.json",
    )


def _source(p):
    ep = p.embeddings / f"{SYSTEM}.pool.fp16.npy"
    if not ep.is_file() or not p.pool.is_file():
        raise FileNotFoundError("Full-pool S4 embedding or pool TSV missing in Drive")
    a = np.load(ep, mmap_mode="r")
    if a.ndim != 2 or a.shape[1] != SYSTEMS[SYSTEM]["dim"]:
        raise ValueError(
            f'Expected saved S4 vectors with {SYSTEMS[SYSTEM]["dim"]} columns; got {a.shape}'
        )
    return (
        ep,
        a,
        {
            "system": SYSTEM,
            "dim": int(a.shape[1]),
            "pool_rows": int(a.shape[0]),
            "embedding_size_bytes": ep.stat().st_size,
            "pool_size_bytes": p.pool.stat().st_size,
            "pool_file": str(p.pool),
            "embedding_file": str(ep),
        },
    )


def _verify_metadata(meta, expected):
    for key, value in expected.items():
        if meta.get(key) != value:
            raise RuntimeError(
                f"Full Qdrant artifact/source mismatch on {key}: {meta.get(key)} != {value}. Do not reuse stale vectors."
            )


def _install():
    if BIN.is_file():
        try:
            probe = subprocess.run(
                [str(BIN), "--version"], capture_output=True, text=True
            )
        except OSError:
            probe = None
        if probe is not None and probe.returncode == 0:
            return BIN
        print(
            "[Qdrant] Cached executable is incompatible; switching to static MUSL build.",
            flush=True,
        )
        BIN.rename(BIN.with_name("qdrant.incompatible.previous"))
    if platform.system() != "Linux" or platform.machine().lower() not in (
        "x86_64",
        "amd64",
    ):
        raise RuntimeError(
            "This full-pool Qdrant launch is for Linux x86_64 Google Colab"
        )
    BIN.parent.mkdir(parents=True, exist_ok=True)
    url = f"https://github.com/qdrant/qdrant/releases/download/{QDRANT_VERSION}/qdrant-x86_64-unknown-linux-musl.tar.gz"
    print("[Qdrant] Downloading official server binary", QDRANT_VERSION, flush=True)
    with tempfile.TemporaryFile() as f:
        with urllib.request.urlopen(url, timeout=90) as r:
            shutil.copyfileobj(r, f, length=1024 * 1024)
        f.seek(0)
        with tarfile.open(fileobj=f, mode="r:gz") as tar:
            match = next(
                (
                    m
                    for m in tar.getmembers()
                    if m.isfile() and Path(m.name).name == "qdrant"
                ),
                None,
            )
            if match is None:
                raise RuntimeError("No Qdrant executable in official release archive")
            with tar.extractfile(match) as stream, BIN.open("wb") as out:
                shutil.copyfileobj(stream, out)
    BIN.chmod(0o755)
    return BIN


def _server_ready(timeout=1.5):
    try:
        return requests.get(URL + "/healthz", timeout=timeout).status_code == 200
    except requests.RequestException:
        return False


def start_server():
    global SERVER
    if _server_ready():
        return
    binary = _install()
    RUNTIME_ROOT.mkdir(parents=True, exist_ok=True)
    STORAGE.mkdir(parents=True, exist_ok=True)
    SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.update(
        {
            "QDRANT__SERVICE__HOST": "127.0.0.1",
            "QDRANT__SERVICE__HTTP_PORT": str(PORT),
            "QDRANT__SERVICE__GRPC_PORT": "6340",
            "QDRANT__STORAGE__STORAGE_PATH": str(STORAGE),
            "QDRANT__STORAGE__SNAPSHOTS_PATH": str(SNAPSHOT_DIR),
            "QDRANT__LOG_LEVEL": "WARN",
        }
    )
    with LOG.open("ab") as log:
        SERVER = subprocess.Popen(
            [str(binary)],
            cwd=str(RUNTIME_ROOT),
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
    for _ in range(50):
        if _server_ready():
            return
        if SERVER.poll() is not None:
            raise RuntimeError(
                "Qdrant server quit early:\n" + LOG.read_text(errors="replace")[-3000:]
            )
        time.sleep(1)
    raise RuntimeError("Qdrant server did not become healthy; inspect " + str(LOG))


def _client():
    start_server()
    return QdrantClient(url=URL, timeout=240)


def _valid_collection(client):
    if not client.collection_exists(COLLECTION):
        return False
    info = client.get_collection(COLLECTION)
    return info.status is not None


def _restore_snapshot(client, snapshot_path: Path):
    if not snapshot_path.is_file():
        return False
    print(
        "[Qdrant] Restoring collection snapshot from Drive:", snapshot_path, flush=True
    )

    approved_dir = SNAPSHOT_DIR / COLLECTION
    approved_dir.mkdir(parents=True, exist_ok=True)
    local_snapshot = approved_dir / ("setu_restore_" + snapshot_path.name)
    source_bytes = snapshot_path.stat().st_size
    if source_bytes < 1024:
        raise RuntimeError(
            "Drive Qdrant snapshot is unexpectedly small; refusing to restore."
        )

    if not local_snapshot.is_file() or local_snapshot.stat().st_size != source_bytes:
        tmp = approved_dir / (local_snapshot.name + ".partial")
        free = shutil.disk_usage(str(RUNTIME_ROOT)).free
        if free < source_bytes + 512 * 1024**2:
            raise RuntimeError(
                f"Not enough Colab disk to stage the saved Qdrant snapshot: "
                f"{free / 1e9:.2f} GB free, snapshot {source_bytes / 1e9:.2f} GB. "
                "Keep the Drive snapshot; free local /content space, then retry."
            )
        print(
            f"[Qdrant] Staging {source_bytes / 1e9:.2f} GB inside {approved_dir}",
            flush=True,
        )
        try:
            with snapshot_path.open("rb") as infile, tmp.open("wb") as outfile:
                shutil.copyfileobj(infile, outfile, length=8 * 1024**2)
            if tmp.stat().st_size != source_bytes:
                raise RuntimeError(
                    "Incomplete local Qdrant snapshot copy; Drive original is unchanged."
                )
            os.replace(tmp, local_snapshot)
        finally:
            tmp.unlink(missing_ok=True)
    else:
        print("[Qdrant] Reusing complete locally staged snapshot", flush=True)

    response = requests.put(
        URL + f"/collections/{COLLECTION}/snapshots/recover",
        params={"wait": "true"},
        json={"location": local_snapshot.resolve().as_uri(), "priority": "snapshot"},
        timeout=1800,
    )
    if not response.ok:
        raise RuntimeError(
            f"Qdrant snapshot restore failed HTTP {response.status_code}: "
            f"{response.text[:700]}. Staged file retained at {local_snapshot} for retry."
        )
    print(
        "[Qdrant] Snapshot recovery succeeded; validating point count next.", flush=True
    )
    local_snapshot.unlink(missing_ok=True)
    return True


def _save_snapshot(client, snapshot_path: Path, expected, rows, complete):
    print(
        f"[Qdrant] Snapshotting {rows:,} stored rows to Drive (checkpoint)...",
        flush=True,
    )
    obj = client.create_snapshot(collection_name=COLLECTION, wait=True)
    filename = obj.name
    src = SNAPSHOT_DIR / COLLECTION / filename
    if not src.exists():
        candidates = list(SNAPSHOT_DIR.rglob(filename))
        if not candidates:
            raise RuntimeError("Qdrant server snapshot file not found: " + filename)
        src = candidates[0]
    snapshot_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = snapshot_path.with_name(snapshot_path.name + ".writing")
    try:
        shutil.copyfile(src, tmp)
        if tmp.stat().st_size < 1024:
            raise RuntimeError("Snapshot file unexpectedly small")
        os.replace(tmp, snapshot_path)
        checkpoint = {
            "state": "complete" if complete else "checkpoint",
            "indexed": int(rows),
            "collection": COLLECTION,
            "snapshot_bytes": snapshot_path.stat().st_size,
            "retrieval_scope": "all rows of existing shared Hindi passage pool",
            **expected,
        }
        meta_path = snapshot_path.with_suffix(".json")
        pending = meta_path.with_name(meta_path.name + ".writing")
        pending.write_text(
            json.dumps(checkpoint, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        os.replace(pending, meta_path)
        return checkpoint
    finally:
        try:
            src.unlink()
        except OSError:
            pass


def ensure_full_database(p, force=False, checkpoint_every=100_000, batch_size=128):
    ep, arr, expected = _source(p)
    final_snap, manifest_path, checkpoint_path = _paths(p)
    if not (1 <= batch_size <= 512):
        raise ValueError("Choose batch size between 1 and 512")
    free = shutil.disk_usage("/content").free
    if free < max(12_000_000_000, ep.stat().st_size * 6):
        raise RuntimeError(
            f"Insufficient Colab scratch disk ({free/1e9:.1f} GB available). Need at least ~12GB for Qdrant storage and snapshots; do not run full import."
        )
    client = _client()
    saved = json.loads(manifest_path.read_text()) if manifest_path.exists() else None
    if saved and not force:
        _verify_metadata(saved, expected)
    if force:
        if client.collection_exists(COLLECTION):
            client.delete_collection(COLLECTION)
        saved = None
    if saved and saved.get("state") == "complete" and saved.get("indexed") == len(arr):
        if not client.collection_exists(COLLECTION):
            _restore_snapshot(client, final_snap)
        observed = client.count(COLLECTION, exact=True).count
        if observed == len(arr):
            print(
                f"[Qdrant] Reusing full collection: {observed:,}/{len(arr):,} passages",
                flush=True,
            )
            return saved
        raise RuntimeError(
            f"Loaded full collection has {observed}, expected {len(arr)}. Stop rather than silently claim full coverage."
        )
    if not client.collection_exists(COLLECTION):
        checkpoint = (
            json.loads(checkpoint_path.read_text())
            if checkpoint_path.exists()
            else None
        )
        if checkpoint and not force:
            _verify_metadata(checkpoint, expected)
            snap = checkpoint_path.with_suffix(".snapshot")
            if snap.exists():
                _restore_snapshot(client, snap)
        if not client.collection_exists(COLLECTION):
            print("[Qdrant] Creating new full S4 collection", flush=True)
            client.create_collection(
                collection_name=COLLECTION,
                vectors_config=models.VectorParams(
                    size=expected["dim"], distance=models.Distance.COSINE, on_disk=True
                ),
                on_disk_payload=True,
            )
    existing = client.count(COLLECTION, exact=True).count
    print(f"[Qdrant] Resuming at row {existing:,} / {len(arr):,}", flush=True)
    if existing > len(arr):
        raise RuntimeError("Existing collection has more points than the saved pool.")
    seen = set()
    batch = []
    processed = 0
    last_checkpoint = existing
    for row, did, txt in iter_pool(p.pool):
        processed += 1
        if row >= len(arr):
            raise ValueError(
                f"Pool has more rows than document embedding file ({len(arr)})."
            )
        if did in seen:
            raise ValueError(f"Duplicate document ID in pool: {did}")
        seen.add(did)
        if row < existing:
            continue
        vec = np.asarray(arr[row], dtype=np.float32)
        if not np.all(np.isfinite(vec)) or np.linalg.norm(vec) < 1e-8:
            raise ValueError(
                f"Invalid saved S4 vector at row {row}; abort before incorrectly claiming 500k coverage"
            )
        batch.append(
            models.PointStruct(
                id=int(row + 1),
                vector=vec.tolist(),
                payload={"doc_id": str(did), "hindi_text": txt, "source_row": int(row)},
            )
        )
        if len(batch) >= batch_size:
            client.upsert(collection_name=COLLECTION, points=batch, wait=True)
            batch.clear()
            if processed % max(1000, batch_size * 20) < batch_size:
                print(f"[Qdrant] Imported {processed:,}/{len(arr):,} rows", flush=True)
            if checkpoint_every > 0 and processed - last_checkpoint >= checkpoint_every:
                count = client.count(COLLECTION, exact=True).count
                if count != processed:
                    raise RuntimeError(
                        f"Incomplete upload: {count} points after {processed} rows"
                    )
                ck_snap = checkpoint_path.with_suffix(".snapshot")
                _save_snapshot(client, ck_snap, expected, processed, complete=False)
                last_checkpoint = processed
    if batch:
        client.upsert(collection_name=COLLECTION, points=batch, wait=True)
    if processed != len(arr):
        raise ValueError(
            f"Pool text count {processed:,} does not equal embedding row count {len(arr):,}"
        )
    total = client.count(collection_name=COLLECTION, exact=True).count
    if total != processed:
        raise RuntimeError(f"Qdrant count mismatch {total} != {processed}")
    result = _save_snapshot(client, final_snap, expected, total, complete=True)
    manifest_tmp = manifest_path.with_name(manifest_path.name + ".writing")
    result.update(
        {
            "scope": "full shared pool (not entire 8.84M IndicMARCO corpus)",
            "build_method": "S4 precomputed embeddings -> Qdrant server -> Drive snapshot",
        }
    )
    manifest_tmp.write_text(json.dumps(result, ensure_ascii=False, indent=2))
    os.replace(manifest_tmp, manifest_path)
    print(
        f"[Qdrant] FULL 500k shared-pool collection ready: {total:,} passages.",
        flush=True,
    )
    return result


def verify_full_database(p):
    ep, arr, expected = _source(p)
    final_snap, manifest_path, _ = _paths(p)
    if not manifest_path.exists():
        raise RuntimeError("Full database manifest absent; run full index cell first")
    manifest = json.loads(manifest_path.read_text())
    _verify_metadata(manifest, expected)
    if manifest.get("state") != "complete" or manifest.get("indexed") != len(arr):
        raise RuntimeError(
            "Full Qdrant import is incomplete; will not start website claiming full coverage"
        )
    client = _client()
    if not client.collection_exists(COLLECTION):
        _restore_snapshot(client, final_snap)
    n = client.count(COLLECTION, exact=True).count
    if n != len(arr):
        raise RuntimeError(f"Qdrant server has {n:,}, expected {len(arr):,}")
    return manifest
