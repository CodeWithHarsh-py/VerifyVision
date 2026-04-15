import argparse
import json
from pathlib import Path
from statistics import median


def p95(values: list[float]) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = max(0, min(len(s) - 1, int(round(0.95 * (len(s) - 1)))))
    return float(s[idx])


def load_latencies(path: Path) -> list[float]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, dict) and "latencies_ms" in payload:
        vals = payload["latencies_ms"]
    else:
        vals = payload
    return [float(v) for v in vals if isinstance(v, (int, float))]


def main() -> int:
    ap = argparse.ArgumentParser(description="Check latency regression guardrail.")
    ap.add_argument("--baseline", required=True, help="JSON with baseline latencies_ms")
    ap.add_argument("--candidate", required=True, help="JSON with candidate latencies_ms")
    ap.add_argument("--max-regression-pct", type=float, default=10.0)
    args = ap.parse_args()

    b = load_latencies(Path(args.baseline))
    c = load_latencies(Path(args.candidate))
    if not b or not c:
        print("Missing latency values in baseline/candidate input.")
        return 2

    b_med = median(b)
    c_med = median(c)
    b_p95 = p95(b)
    c_p95 = p95(c)
    med_reg = ((c_med - b_med) / max(1.0, b_med)) * 100.0
    p95_reg = ((c_p95 - b_p95) / max(1.0, b_p95)) * 100.0
    print(f"baseline median={b_med:.1f}ms p95={b_p95:.1f}ms")
    print(f"candidate median={c_med:.1f}ms p95={c_p95:.1f}ms")
    print(f"regression median={med_reg:.2f}% p95={p95_reg:.2f}%")
    if p95_reg > args.max_regression_pct:
        print(
            f"FAIL: p95 regression {p95_reg:.2f}% exceeds {args.max_regression_pct:.2f}% threshold"
        )
        return 1
    print("PASS: latency guardrail satisfied")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
