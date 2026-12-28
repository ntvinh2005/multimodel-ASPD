#!/usr/bin/env bash
set -euo pipefail
src="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
runtime="$(cd -- "$src/../.." && pwd)"
viewer="${ASPD_FINANCE_VIEWER_DIR:-$runtime/finance-native-ondemand.g6WPbKTb}"
release="${1:?Specify private HTML release filename}"
shift
bash "$src/run.sh" "$src/export_continuation_workbench.py" "$viewer/experiment2_finance.json" "$@"
python3 "$src/overlay_finance_continuation.py" "$src/ExperimentTwo.tsx" "$viewer/ExperimentTwo.tsx"
cd "$viewer"
"$runtime/node-v22.14.0/bin/node" node_modules/typescript/bin/tsc --noEmit
"$runtime/node-v22.14.0/bin/node" node_modules/vite/bin/vite.js build --base ./ --outDir bundle
python3 inline.py --output "$release"
