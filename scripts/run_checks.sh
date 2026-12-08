#!/usr/bin/env bash
# 全量检查：单元/集成测试 + 已知真值验证与三策略实验（生成 results/ 报告）。
# 用法：bash scripts/run_checks.sh [validate_seeds]
set -euo pipefail

cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
SEEDS="${1:-${VALIDATE_SEEDS:-8}}"

echo "==> [1/2] unittest discover (tests/)"
python3 -m unittest discover -s tests -v

echo "==> [2/2] release_gate.cli validate --seeds ${SEEDS}"
python3 -m release_gate.cli validate --seeds "${SEEDS}" --out results

echo "==> 样例批次门禁检查"
python3 -m release_gate.cli sample --out examples/sample_batch.json
python3 -m release_gate.cli check examples/sample_batch.json > /tmp/sample_check.json || {
  rc=$?
  echo "sample check exit code=${rc}（PASS=0/HOLD=2/BLOCK=1）"
  cat /tmp/sample_check.json
  exit "${rc}"
}
python3 -c "import json;d=json.load(open('/tmp/sample_check.json'));print('sample gate decision:',d['decision'])"

echo "全部检查完成。报告：results/validation_report.md"
