#!/usr/bin/env bash
# Download comparison datasets into data/external/ (gitignored).
#
#   bash scripts/download_external.sh            # SQL benchmarks + LoCoMo
#   COSQL_SRC=/path/to/cosql_dataset bash scripts/download_external.sh
#   WITH_LONGMEMEVAL=1 bash scripts/download_external.sh   # + LongMemEval-S (~280MB)
#
# CoSQL (with the Spider SQLite databases) is not on a stable public mirror:
# download cosql_dataset.zip from https://yale-lily.github.io/cosql and point COSQL_SRC at
# the unzipped folder, or place it at data/external/cosql yourself.
set -euo pipefail
cd "$(dirname "$0")/.."
EXT=data/external
mkdir -p "$EXT"

hf() {  # hf <repo_id> <file> <dest>
  mkdir -p "$(dirname "$3")"
  [ -s "$3" ] || curl -fsSL "https://huggingface.co/datasets/$1/resolve/main/$2" -o "$3"
  echo "  $3"
}
gh_clone() {  # gh_clone <owner/repo> <dest>
  [ -d "$2/.git" ] || git clone -q --depth 1 "https://github.com/$1.git" "$2"
  echo "  $2"
}

echo "[CoSQL]"
if [ ! -d "$EXT/cosql/database" ]; then
  if [ -n "${COSQL_SRC:-}" ]; then cp -R "$COSQL_SRC" "$EXT/cosql"; else echo "  missing: set COSQL_SRC (see header)"; fi
fi
echo "  $EXT/cosql"

echo "[SParC] (questions; databases are the Spider DBs shipped with CoSQL)"
hf aherntech/sparc train.json "$EXT/sparc/train.json"
hf aherntech/sparc dev.json   "$EXT/sparc/dev.json"

echo "[MMSQL]"
hf GuoZiming/MMSQL MMSQL_train.json "$EXT/mmsql/MMSQL_train.json"
hf GuoZiming/MMSQL MMSQL_test.json  "$EXT/mmsql/MMSQL_test.json"

echo "[BIRD-Interact lite] (task file only; databases are PostgreSQL dumps distributed separately)"
hf birdsql/bird-interact-lite bird_interact_data.jsonl "$EXT/bird_interact/bird_interact_lite.jsonl"

echo "[DySQL-Bench]"
gh_clone Aurora-slz/DySQL-Bench "$EXT/dysql"

echo "[Lost in Conversation] (sharded instructions incl. a Spider/SQL task)"
gh_clone microsoft/lost_in_conversation "$EXT/lost_in_conversation"

echo "[LoCoMo]"
gh_clone snap-research/locomo "$EXT/locomo"

if [ "${WITH_LONGMEMEVAL:-0}" = "1" ]; then
  echo "[LongMemEval-S]"
  hf xiaowu0162/longmemeval-cleaned longmemeval_s_cleaned.json "$EXT/longmemeval/longmemeval_s_cleaned.json"
fi
echo "done."
