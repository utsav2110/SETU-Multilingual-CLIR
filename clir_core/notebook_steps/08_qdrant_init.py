# This file initializes and validates the Qdrant vector database.
if WEBSITE_USE_FULL_POOL:
    assert (
        LIVE_SYSTEM == "S4_bgem3_dense"
    ), "Full website importer expects the existing S4 BGE-M3 document vectors."
    from clir_core.full_qdrant import ensure_full_database, verify_full_database, URL

    if BUILD_QDRANT_IF_MISSING:
        db_manifest = ensure_full_database(
            P, force=REBUILD_FULL_QDRANT, checkpoint_every=FULL_QDRANT_CHECKPOINT_EVERY
        )
    else:
        db_manifest = verify_full_database(P)
    assert db_manifest["state"] == "complete"
    assert (
        db_manifest["indexed"] == db_manifest["pool_rows"]
    ), "Qdrant must contain EVERY shared-pool row."
    os.environ["CLIR_USE_FULL_QDRANT"] = "true"
    os.environ["CLIR_QDRANT_URL"] = URL
    print(
        "FULL SHARED-POOL Qdrant ready:",
        db_manifest["indexed"],
        "Hindi passages; server:",
        URL,
    )
else:
    from clir_core.vector_db import build_demo_database

    LIVE_CAP = 12000
    manifest_file = P.manifest
    if manifest_file.exists():
        existing = json.loads(manifest_file.read_text(encoding="utf8"))
        print(
            "Existing Qdrant model:",
            existing.get("system"),
            "indexed passages:",
            existing.get("indexed"),
        )
    else:
        existing = {}
    needs_build = not (
        manifest_file.exists()
        and existing.get("system") == LIVE_SYSTEM
        and P.vector_path.exists()
    )
    if needs_build and not FORCE_QDRANT_REBUILD and manifest_file.exists():
        raise RuntimeError(
            "Existing demo Qdrant model differs; explicitly enable FORCE_QDRANT_REBUILD to replace demo only."
        )
    if BUILD_QDRANT_IF_MISSING:
        db_manifest = build_demo_database(
            P, system=LIVE_SYSTEM, cap=LIVE_CAP, force=FORCE_QDRANT_REBUILD
        )
    else:
        assert not needs_build, "Demo Qdrant database missing or mismatched."
        db_manifest = existing
    os.environ["CLIR_USE_FULL_QDRANT"] = "false"
    os.environ.pop("CLIR_QDRANT_URL", None)
    print("Demo Qdrant ready:", db_manifest.get("indexed"), "Hindi passages")
assert db_manifest["system"] == LIVE_SYSTEM
