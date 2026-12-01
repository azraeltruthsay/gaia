# GAIA contracts

- `schemas/`: payload schemas — CognitionPacket (web <-> core), JSON-RPC 2.0
  (core <-> mcp), the restart manifest.

What each service serves, what it calls, its ports, environment, volumes,
secrets and health check are generated from the code and compose into
`knowledge/blueprints/generated/` by `scripts/generate_inventory.py`
(gaia-doctor checks hourly that they match the code; the promotion pipeline
regenerates them). Role and purpose per service: `knowledge/blueprints/intent.json`.

The hand-kept per-service contracts that lived here (`services/*.yaml`,
`CONNECTIVITY.md`) drifted from the code and were archived on 2026-12-01:
`knowledge/archive/hand_kept_service_docs_2026-12-01/`.
