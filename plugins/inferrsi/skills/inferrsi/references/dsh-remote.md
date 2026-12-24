# DSH remote execution

## CLI and startup

In DSH remote mode, call `inferrsi_remote` with the tested
`remote.connectionId`, operation `cli` and CLI arguments in `args`. Verify
remote setup with `--version` and `--help`. `--plugin-info` is local-only.

## Running scripts

In DSH,
use `inferrsi_remote` and the tested `remote.connectionId`. Operation `cli`
runs the bundled CLI in the selected remote repository. Operation `run_script`
runs the user-designated benchmark or quality script. For long calls, set
`maxMinutes` using the remaining budget.

## Dashboard and cleanup

In DSH call `inferrsi_remote` with operation `dashboard`, the tested
`remote.connectionId` and `path`. Use the returned Host loopback `url` in a
separate page. Forward the port through the authorized connection if needed.

DSH `close` also releases other active operations on that
connection. Keep it open during an authorized measurement.
