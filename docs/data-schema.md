# Racing data schemas

## Existing schema (v1)

- Horse files are `.npy` integer matrices with eight columns and no metadata.
- Race files are one-dimensional `.npy` arrays containing horse IDs followed by distance.
- Model files are object arrays containing horse histories, distance, and winner index.

## Target schema (v2)

The `.npy` payload layouts remain compatible. Every completed output gains an adjacent
`.npy.json` sidecar containing `source`, `source_date`, `schema_version`,
`completion_status`, completion time, shape, and type-specific details. Invalid or
empty input never replaces an existing output. Run status is written separately.

## Offline migration

Stop collection and transformation before migration. Back up the target folder, then
run `python3 scripts/backfill_metadata.py FOLDER --schema-version VERSION`. The command
rewrites each legacy payload through the validated atomic writer and creates its
sidecar. There is no online adapter or hot migration path.
