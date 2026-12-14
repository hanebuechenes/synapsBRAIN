# synapsBRAIN

Central neural and telemetry service under `synapsLABS`.

## Structure

- `src/brain_service.py` — service entry point and HTTP/UDP/telemetry handling.
- `src/worker.py` — background simulation and neural processing worker.
- `src/storage.py` — SQLite persistence layer (`data/synaps_brain.db`).
- `data/` and `logs/` — runtime state, WAL database files, and logs (ignored in Git).

## Runtime & Service

- Managed via `systemd` (`synaps-brain.service`, bound to `127.0.0.1:8765`).
