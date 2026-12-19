#!/usr/bin/env bash
# Day 18: an end-to-end DVC demo in a throwaway Git repository.
#
#   bash labs/week_04/dvc_project/run_demo.sh
#
# Creates DEMO_DIR (default: labs/week_04/output/dvc-demo, git-ignored) as a *separate* Git repo,
# plus a local "remote" next to it. Set DEMO_DIR=/some/scratch/path to put it elsewhere.
# Nothing touches the workshop repository's own Git state.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$HERE/../../.." && pwd)"
DEMO_DIR="${DEMO_DIR:-$REPO_ROOT/labs/week_04/output/dvc-demo}"
REMOTE_DIR="${DEMO_DIR}-remote"
CLONE_DIR="${DEMO_DIR}-clone"

# Use the workshop virtualenv's python and dvc for every stage command.
export PATH="$REPO_ROOT/.venv/bin:$PATH"
export DVC_NO_ANALYTICS=1
export GIT_AUTHOR_NAME="DVC Demo" GIT_AUTHOR_EMAIL="demo@example.com"
export GIT_COMMITTER_NAME="DVC Demo" GIT_COMMITTER_EMAIL="demo@example.com"

step() { printf '\n\033[1m=== %s ===\033[0m\n' "$*"; }
git_q() { git -c commit.gpgsign=false -c tag.gpgsign=false "$@"; }

step "0. Fresh demo repo at $DEMO_DIR"
rm -rf "$DEMO_DIR" "$REMOTE_DIR" "$CLONE_DIR"
mkdir -p "$DEMO_DIR/data" "$REMOTE_DIR"
cp "$HERE/params.yaml" "$HERE/dvc.yaml" "$HERE/DATA_CARD.md" "$DEMO_DIR/"
cp -r "$HERE/src" "$DEMO_DIR/src"
cp "$REPO_ROOT/labs/week_04/pipeline.py" "$DEMO_DIR/src/pipeline.py"
rm -rf "$DEMO_DIR/src/__pycache__"
cd "$DEMO_DIR"
git_q init -q -b main
printf '__pycache__/\n' > .gitignore
dvc init -q
git_q add -A && git_q commit -q -m "Initialize DVC project"
git_q log --oneline

step "1. Version the dataset with dvc add"
# Make sure the course dataset exists, then take a copy as "data v1".
python -c "from labs.common.data import load_ci_runs; load_ci_runs(); load_ci_runs(drifted=True)"
cp "$REPO_ROOT/labs/data/ci_runs.csv" data/ci_runs.csv
dvc add -q data/ci_runs.csv
cat data/ci_runs.csv.dvc
echo "--- data/.gitignore (DVC keeps the real file out of Git):"
cat data/.gitignore
echo "--- cache entry (content-addressed by MD5):"
find .dvc/cache/files -type f | head -1
git_q add data/ci_runs.csv.dvc data/.gitignore && git_q commit -q -m "Data v1: 2026 CI runs"

step "2. Configure a remote (a local directory standing in for Blob/S3) and push"
dvc remote add -q -d storage "$REMOTE_DIR"
cat .dvc/config
git_q add .dvc/config && git_q commit -q -m "Add DVC remote"

step "3. Run the pipeline: dvc repro"
dvc repro
git_q add dvc.lock metrics.json models/.gitignore data/.gitignore && git_q commit -q -m "Pipeline v1"
git_q tag v1.0
dvc push -q
echo "--- metrics at v1.0:"
dvc metrics show

step "4. Change a TRAIN param: only train + evaluate re-run"
sed -i 's/alpha: 100.0 /alpha: 1000.0/' params.yaml
dvc status
dvc repro
dvc params diff
dvc metrics diff
git_q commit -q -am "Stronger regularisation (alpha=1000)"

step "5. Change an EVALUATE param: only evaluate re-runs"
sed -i 's/cost_fn: 5.0 /cost_fn: 10.0/' params.yaml
dvc repro
dvc metrics diff
git_q commit -q -am "Failures cost 10x a false alarm"

step "6. Nothing changed: dvc repro is a no-op"
dvc repro

step "7. Data v2: append next year's (drifted) runs, re-run everything"
python -c "
import pandas as pd
from labs.common.data import load_ci_runs
old = pd.read_csv('data/ci_runs.csv')
new = load_ci_runs(drifted=True).head(5000)
pd.concat([old, new]).to_csv('data/ci_runs.csv', index=False)
print(f'data v2: {len(old):,} + {len(new):,} rows')
"
dvc add -q data/ci_runs.csv
dvc repro
echo "--- metrics: v1.0 tag vs now"
dvc metrics diff v1.0
git_q add -A && git_q commit -q -m "Data v2: add 2027 Q1 runs"
git_q tag v2.0
dvc push -q
git_q log --oneline

step "8. Time travel: reproduce v1.0 exactly"
git_q checkout -q v1.0
dvc checkout -q
echo "data file md5 now : $(md5sum data/ci_runs.csv | cut -d' ' -f1)"
echo "md5 in .dvc file  : $(grep 'md5:' data/ci_runs.csv.dvc | awk '{print $3}')"
wc -l < data/ci_runs.csv | xargs echo "rows (incl. header):"
dvc status
cat metrics.json
git_q checkout -q main
dvc checkout -q

step "9. A teammate's fresh clone: git clone + dvc pull"
git_q clone -q "$DEMO_DIR" "$CLONE_DIR"
cd "$CLONE_DIR"
dvc remote list
dvc pull -q
dvc status
cd "$DEMO_DIR"

step "10. dvc exp: try a param without committing"
dvc exp run -q -S train.hyperparams.alpha=10.0 -n alpha-10
dvc exp show --no-pager --md --drop '.*' --keep 'Experiment|.*alpha|roc_auc|pr_auc|cost_per_run'

step "Done. Explore it yourself: cd $DEMO_DIR"
