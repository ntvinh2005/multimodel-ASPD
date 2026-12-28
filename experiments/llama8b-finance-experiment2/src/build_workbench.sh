#!/usr/bin/env bash
set -euo pipefail
src="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
pkg="$(dirname -- "$src")"
runtime="$(dirname -- "$pkg")"
viewer="$runtime/finance-native-ondemand.g6WPbKTb"
node="$runtime/node-v22.14.0/bin/node"
bash "$src/run.sh" "$src/export_workbench.py" "$pkg/artifacts/TASKS_V1.json" "$viewer/experiment2_finance.json" "$@"
cp "$src/ExperimentTwo.tsx" "$viewer/ExperimentTwo.tsx"
python3 "$src/register_workbench_tab.py" "$viewer/main.tsx"
cd "$viewer"
"$node" node_modules/typescript/bin/tsc --noEmit
"$node" node_modules/vite/bin/vite.js build --base ./ --outDir bundle
python3 inline.py --output "finance-em-experiment2-v1.html"
