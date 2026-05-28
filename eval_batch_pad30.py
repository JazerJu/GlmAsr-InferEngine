"""
Pad30s evaluation — 256 audio files padded to 30s, using daemon batch mode.
Timing is infer-only: LOAD/MEL excluded, INFER TIME from submit to done.

Usage:
    GLMASR_MAX_NEW_TOKENS=1 python3 eval_batch_pad30.py
"""

import argparse
import glob
import os
import re
import subprocess
import sys
import time


ENGINE_BIN = "./glm_asr_infer"
MODEL_DIR = "/data/fwsr/glm-asr/GLM-ASR/glm-asr-nvfp4-awq"
MEL_FILTERS = "/data/fwsr/glm-asr/output/mel_filters.bin"
PCM_DIR = "/dev/shm/ie_pad30"
PAD_SECS = 30    # every file is exactly 30s


def parse_engine_output(lines: list[str], bin_files: list[str]) -> dict[str, str]:
    """Parse engine stdout lines to extract transcriptions keyed by bin file path."""
    results = {}
    pattern = re.compile(r"^(.+):\s*(.+)$")

    for line in lines:
        line = line.strip()
        match = pattern.match(line)
        if match:
            path, text = match.groups()
            results[path] = text

    return results


class EngineDaemon:
    """Long-running engine process — model loaded once, batch submissions via stdin/stdout."""

    def __init__(self, engine: str, model: str, mel: str):
        self.proc = subprocess.Popen(
            [engine, "--daemon"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=sys.stderr,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        self._send(f"LOAD {model}")
        self._drain_until_ready()
        self._send(f"MEL {mel}")
        self._drain_until_ready()

    def _send(self, line: str):
        self.proc.stdin.write(line + "\n")
        self.proc.stdin.flush()

    def _drain_until_ready(self):
        lines = []
        for line in self.proc.stdout:
            line = line.rstrip("\n")
            if line == "READY":
                return lines
            lines.append(line)
        return lines

    def run_batch(
        self, bin_files: list[str], timeout: int = 600
    ) -> tuple[list[str], str, float, int]:
        self._send(f"BATCH {len(bin_files)}")
        for bf in bin_files:
            self._send(bf)
        self._send("RUN")

        all_lines = self._drain_until_ready()

        infer_ms = 0.0
        infer_line = ""
        output_tokens = 0
        output_lines = []
        for line in all_lines:
            if line.startswith("INFER_TIME:"):
                infer_line = line
                m = re.match(r"INFER_TIME:\s+([\d.]+)\s+ms", line)
                if m:
                    infer_ms = float(m.group(1))
            elif line.startswith("OUTPUT_TOKENS:"):
                m = re.match(r"OUTPUT_TOKENS:\s+(\d+)", line)
                if m:
                    output_tokens = int(m.group(1))
            else:
                output_lines.append(line)

        return output_lines, infer_line, infer_ms, output_tokens

    def close(self):
        try:
            self._send("QUIT")
            self.proc.wait(timeout=10)
        except Exception:
            self.proc.kill()
            self.proc.wait()


def main():
    parser = argparse.ArgumentParser(description="Evaluate GLM-ASR on pad30s PCM")
    parser.add_argument("--num", type=int, default=256, help="Number of samples")
    parser.add_argument("--engine", default=ENGINE_BIN, help="Path to glm_asr_infer binary")
    parser.add_argument("--model", default=MODEL_DIR, help="Model directory")
    parser.add_argument("--mel", default=MEL_FILTERS, help="Mel filters file")
    args = parser.parse_args()

    pcm_files = sorted(glob.glob(os.path.join(PCM_DIR, "pad30_*.bin")))[:args.num]
    n = len(pcm_files)
    if n == 0:
        print(f"No PCM files in {PCM_DIR}")
        sys.exit(1)

    print(f"Using {n} pad30s PCM files from {PCM_DIR}")
    print(f"Each is {PAD_SECS}s → total audio = {n * PAD_SECS}s")

    print("\nStarting engine daemon...")
    daemon = EngineDaemon(args.engine, args.model, args.mel)
    print("Engine loaded.\n")

    print(f"RUN: {n} samples in single batch")
    output_lines, infer_line, infer_ms, output_tokens = daemon.run_batch(pcm_files)

    daemon.close()

    print(f"\n{'=' * 60}")
    results = parse_engine_output(output_lines, pcm_files)
    ok = 0
    for i, f in enumerate(pcm_files):
        pred = results.get(f, "[NO OUTPUT]")
        if pred and pred != "[NO OUTPUT]":
            ok += 1
        if i < 10 or i % 40 == 0:
            print(f"  [{i}] {pred[:80]}")

    total_audio_s = n * PAD_SECS
    rtfx = total_audio_s / (infer_ms / 1000.0) if infer_ms > 0 else 0
    tok_s = output_tokens / (infer_ms / 1000.0) if infer_ms > 0 else 0
    tok_sample = output_tokens / n if n > 0 else 0
    print(f"\n{'=' * 60}")
    print(f"INFER TIME: {infer_ms/1000:.1f}s ({n} samples)")
    print(f"AVG: {infer_ms/n:.1f} ms/sample | RTFx: {rtfx:.1f}x")
    print(f"OUTPUT TOKENS: {output_tokens} | TOK/s: {tok_s:.1f} | TOK/sample: {tok_sample:.2f}")
    print(f"ok={ok}/{n}")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
