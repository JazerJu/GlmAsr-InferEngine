#!/usr/bin/env python3
import argparse
import csv
import json
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Tuple


@dataclass
class KernelRow:
    name: str
    time_pct: float
    total_ns: float
    instances: int


ENCODER_PATTERNS = [
    r"cutlass::Kernel2",
    r"flash::flash_fwd_kernel",
    r"flash::flash_fwd_splitkv_kernel",
    r"encoder_flash_attention",
    r"rotary_kernel",
    r"rope_",
    r"layer_norm_kernel",
    r"GeluCUDAKernelImpl",
]

CONV_PATTERNS = [
    r"extract_conv_weight_slice",
    r"nchwToNhwcKernel",
    r"sm80_xmma_fprop_implicit_gemm",
    r"\bconv\b",
]


def run(cmd: List[str]) -> None:
    subprocess.run(cmd, check=True)


def rep_to_csv_path(rep_path: Path) -> Path:
    rep_str = str(rep_path)
    if rep_str.endswith(".nsys-rep"):
        base = rep_str[: -len(".nsys-rep")]
    else:
        base = str(rep_path.with_suffix(""))
    return Path(f"{base}_cuda_gpu_kern_sum.csv")


def ensure_kern_csv(rep_path: Path) -> Path:
    csv_path = rep_to_csv_path(rep_path)
    if csv_path.exists():
        return csv_path
    run(
        [
            "nsys",
            "stats",
            "--report",
            "cuda_gpu_kern_sum",
            "--format",
            "csv",
            "--output",
            ".",
            str(rep_path),
        ]
    )
    if not csv_path.exists():
        raise FileNotFoundError(f"Expected CSV not found after nsys stats: {csv_path}")
    return csv_path


def load_kernels(csv_path: Path) -> Tuple[List[KernelRow], float]:
    rows: List[KernelRow] = []
    total_ns = 0.0
    with csv_path.open(newline="") as f:
        reader = csv.DictReader(f)
        for r in reader:
            t_ns = float(r["Total Time (ns)"])
            row = KernelRow(
                name=r["Name"],
                time_pct=float(r["Time (%)"]),
                total_ns=t_ns,
                instances=int(r["Instances"]),
            )
            rows.append(row)
            total_ns += t_ns
    return rows, total_ns


def sum_patterns(rows: Iterable[KernelRow], patterns: List[str]) -> float:
    pats = [re.compile(p) for p in patterns]
    total = 0.0
    for row in rows:
        if any(p.search(row.name) for p in pats):
            total += row.total_ns
    return total


def parse_ie_log(log_path: Path) -> Dict[str, float]:
    txt = log_path.read_text(errors="ignore")
    out: Dict[str, float] = {}

    m = re.search(r"INFER_TIME:\s*([0-9.]+)\s*ms", txt)
    if m:
        out["infer_time_ms"] = float(m.group(1))

    m = re.search(r"prefill_audio_encode total_ms=([0-9.]+)", txt)
    if m:
        out["prefill_audio_encode_total_ms"] = float(m.group(1))

    m = re.search(
        r"encoder_attn_paths fa_calls=(\d+)\s+simple_calls=(\d+)\s+pipeline_calls=(\d+)",
        txt,
    )
    if m:
        out["fa_calls"] = float(m.group(1))
        out["simple_calls"] = float(m.group(2))
        out["pipeline_calls"] = float(m.group(3))

    return out


def parse_vllm_json(json_path: Path) -> Dict[str, float]:
    j = json.loads(json_path.read_text())
    out: Dict[str, float] = {}
    if "infer_window_s" in j:
        out["infer_time_ms"] = float(j["infer_window_s"]) * 1000.0
    if "wall_time_s" in j:
        out["wall_time_ms"] = float(j["wall_time_s"]) * 1000.0
    if "success" in j:
        out["success"] = float(j["success"])
    if "failed" in j:
        out["failed"] = float(j["failed"])
    return out


def top_kernels(rows: List[KernelRow], n: int = 10) -> List[KernelRow]:
    return sorted(rows, key=lambda r: r.total_ns, reverse=True)[:n]


def shorten(name: str, max_len: int = 90) -> str:
    if len(name) <= max_len:
        return name
    return name[: max_len - 1] + "…"


def build_report(
    ie_rows: List[KernelRow],
    ie_total_ns: float,
    ie_meta: Dict[str, float],
    vl_rows: List[KernelRow],
    vl_total_ns: float,
    vl_meta: Dict[str, float],
) -> str:
    ie_enc_ns = sum_patterns(ie_rows, ENCODER_PATTERNS)
    vl_enc_ns = sum_patterns(vl_rows, ENCODER_PATTERNS)
    ie_conv_ns = sum_patterns(ie_rows, CONV_PATTERNS)
    vl_conv_ns = sum_patterns(vl_rows, CONV_PATTERNS)

    ie_infer_ms = ie_meta.get("infer_time_ms")
    vl_infer_ms = vl_meta.get("infer_time_ms")
    ie_gpu_ms = ie_total_ns / 1e6
    vl_gpu_ms = vl_total_ns / 1e6

    lines: List[str] = []
    lines.append("# Runtime开销对比")
    lines.append("")
    lines.append(
        f"- Infer-engine: infer={ie_infer_ms:.3f} ms, gpu_kernel={ie_gpu_ms:.3f} ms"
        if ie_infer_ms is not None
        else f"- Infer-engine: gpu_kernel={ie_gpu_ms:.3f} ms"
    )
    lines.append(
        f"- vLLM: infer={vl_infer_ms:.3f} ms, gpu_kernel={vl_gpu_ms:.3f} ms"
        if vl_infer_ms is not None
        else f"- vLLM: gpu_kernel={vl_gpu_ms:.3f} ms"
    )
    if ie_infer_ms is not None and vl_infer_ms is not None:
        lines.append(f"- Infer-engine / vLLM infer 比值: {ie_infer_ms / vl_infer_ms:.3f}x")
    lines.append("")

    lines.append("# Encoder Kernel开销对比")
    lines.append("")
    lines.append(
        f"- Infer-engine: {ie_enc_ns / 1e6:.3f} ms ({ie_enc_ns / ie_total_ns * 100:.2f}% of GPU kernel)"
    )
    lines.append(
        f"- vLLM: {vl_enc_ns / 1e6:.3f} ms ({vl_enc_ns / vl_total_ns * 100:.2f}% of GPU kernel)"
    )
    lines.append("")

    lines.append("# Conv pipeline对比")
    lines.append("")
    lines.append(
        f"- Infer-engine conv family: {ie_conv_ns / 1e6:.3f} ms ({ie_conv_ns / ie_total_ns * 100:.2f}%)"
    )
    lines.append(
        f"- vLLM conv family: {vl_conv_ns / 1e6:.3f} ms ({vl_conv_ns / vl_total_ns * 100:.2f}%)"
    )
    if "pipeline_calls" in ie_meta and "fa_calls" in ie_meta:
        lines.append(
            f"- Infer-engine encoder FA path: pipeline_calls={int(ie_meta['pipeline_calls'])}, "
            f"fa_calls={int(ie_meta['fa_calls'])}"
        )
    if "prefill_audio_encode_total_ms" in ie_meta:
        lines.append(
            f"- Infer-engine prefill_audio_encode_total_ms={ie_meta['prefill_audio_encode_total_ms']:.3f}"
        )
    lines.append("")

    lines.append("# Top Kernels (Infer-engine)")
    lines.append("")
    lines.append("| Time% | Total ms | Instances | Kernel |")
    lines.append("|---:|---:|---:|---|")
    for r in top_kernels(ie_rows, 10):
        lines.append(
            f"| {r.time_pct:.1f} | {r.total_ns / 1e6:.3f} | {r.instances} | `{shorten(r.name)}` |"
        )
    lines.append("")

    lines.append("# Top Kernels (vLLM)")
    lines.append("")
    lines.append("| Time% | Total ms | Instances | Kernel |")
    lines.append("|---:|---:|---:|---|")
    for r in top_kernels(vl_rows, 10):
        lines.append(
            f"| {r.time_pct:.1f} | {r.total_ns / 1e6:.3f} | {r.instances} | `{shorten(r.name)}` |"
        )

    return "\n".join(lines) + "\n"


def main() -> None:
    p = argparse.ArgumentParser(description="Compare Infer-engine and vLLM nsys kernel/runtime metrics.")
    p.add_argument("--ie-rep", required=True, help="Infer-engine .nsys-rep path")
    p.add_argument("--vllm-rep", required=True, help="vLLM .nsys-rep path")
    p.add_argument("--ie-log", required=True, help="Infer-engine eval log path")
    p.add_argument("--vllm-json", required=True, help="vLLM throughput json path")
    p.add_argument("--out", default="", help="Output markdown file path; if empty, print to stdout")
    args = p.parse_args()

    ie_rep = Path(args.ie_rep)
    vl_rep = Path(args.vllm_rep)
    ie_log = Path(args.ie_log)
    vl_json = Path(args.vllm_json)

    ie_csv = ensure_kern_csv(ie_rep)
    vl_csv = ensure_kern_csv(vl_rep)
    ie_rows, ie_total_ns = load_kernels(ie_csv)
    vl_rows, vl_total_ns = load_kernels(vl_csv)

    ie_meta = parse_ie_log(ie_log)
    vl_meta = parse_vllm_json(vl_json)

    report = build_report(ie_rows, ie_total_ns, ie_meta, vl_rows, vl_total_ns, vl_meta)
    if args.out:
        out_path = Path(args.out)
        out_path.write_text(report)
        print(f"Report written: {out_path}")
    else:
        print(report)


if __name__ == "__main__":
    main()
