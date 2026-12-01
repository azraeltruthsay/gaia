# Hand-kept service descriptions (archived 2026-12-01, rdq1)

Each GAIA service used to be described by hand in up to five places that
drifted apart: `contracts/services/<svc>.yaml`, `knowledge/blueprints/<svc>.yaml`,
`<svc>.md`, `GAIA_<SVC>.md`, and a `contract.yaml` inside each package. Some
still described retired pieces (gaia-nano, the reversed-string approval
challenge, a CPU-only gaia-core). Her memory palace and the vector index read
them as reference, the doctor built its watch list from them, and a sleep task
reported the same 13 mismatches against the code every cycle.

They are replaced by one source:

- `knowledge/blueprints/generated/` — written by `scripts/generate_inventory.py`
  from the code and `docker compose config` (routes, calls between services,
  ports, environment, volumes, secrets, health checks). gaia-doctor checks
  hourly that it matches the code; containers mount it read-only.
- `knowledge/blueprints/intent.json` — the one hand-kept part: each service's
  role and purpose, which code can't say.

`gaia_common.utils.blueprint_io` builds each BlueprintModel from those two.
The registry scripts here (`compile_registry.py`, `refresh_blueprints.py`,
`validate_wiring.py`, `validate_paths.py`, `discover_blueprint.py`) compiled
and checked the hand-kept YAMLs; the promotion pipeline now runs
`generate_inventory.py` instead.

Kept as a record (design decisions and failure modes written Feb–Mar 2026),
not as a source.
