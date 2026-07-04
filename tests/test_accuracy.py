#!/usr/bin/env python3
"""
VoiceInject ASR + Polish accuracy test suite.

Usage:
    # Run all tests against the running backend
    python tests/test_accuracy.py

    # Run with a specific backend URL
    python tests/test_accuracy.py --url http://127.0.0.1:9091

    # Test ASR only (skip polish)
    python tests/test_accuracy.py --asr-only

    # Test polish only (no audio, just text correction)
    python tests/test_accuracy.py --polish-only

    # Generate TTS test audio files first (requires macOS `say` command)
    python tests/test_accuracy.py --generate-audio

Test cases are defined in TEST_CASES below. Each has:
    - text: the ground truth (what was actually said)
    - context: email/chat/doc/general
    - focus_app: simulated target app
    - asr_expected: what we expect ASR to produce (may have errors)
    - polish_expected: what we expect after polish (should match text)
"""

import argparse
import asyncio
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

# Add parent dir to path
sys.path.insert(0, str(Path(__file__).parent.parent))

# ─── Test Cases ───

TEST_CASES = [
    # Basic Chinese
    {
        "id": "zh_basic_1",
        "text": "今天天气不错，适合出去走走。",
        "context": "chat",
        "focus_app": "WeChat",
    },
    {
        "id": "zh_basic_2",
        "text": "把你的机器人拉到群里来玩。",
        "context": "chat",
        "focus_app": "Slack",
    },
    {
        "id": "zh_basic_3",
        "text": "我觉得这个方案不太行，需要再想想。",
        "context": "general",
        "focus_app": "",
    },

    # Technical Chinese
    {
        "id": "zh_tech_1",
        "text": "这个API的响应时间应该在100毫秒以内。",
        "context": "code_comment",
        "focus_app": "VS Code",
    },
    {
        "id": "zh_tech_2",
        "text": "把这个数据库的表单导出来。",
        "context": "general",
        "focus_app": "Terminal",
    },
    {
        "id": "zh_tech_3",
        "text": "我们需要部署一个新的服务器。",
        "context": "chat",
        "focus_app": "Slack",
    },

    # Mixed Chinese-English
    {
        "id": "mix_1",
        "text": "帮我查一下React的最新版本。",
        "context": "general",
        "focus_app": "Chrome",
    },
    {
        "id": "mix_2",
        "text": "这个bug是在Python代码里面。",
        "context": "code_comment",
        "focus_app": "VS Code",
    },

    # Internet slang
    {
        "id": "zh_slang_1",
        "text": "这个操作太秀了，666。",
        "context": "chat",
        "focus_app": "WeChat",
    },

    # Email
    {
        "id": "zh_email_1",
        "text": "帮我定一下明天上午十点的会议。",
        "context": "email",
        "focus_app": "Mail",
    },

    # English
    {
        "id": "en_basic_1",
        "text": "Can you help me with this project?",
        "context": "general",
        "focus_app": "",
        "language": "en",
    },
    {
        "id": "en_tech_1",
        "text": "We need to optimize the database query performance.",
        "context": "code_comment",
        "focus_app": "VS Code",
        "language": "en",
    },

    # Filler words (should be removed by polish)
    {
        "id": "zh_filler_1",
        "text": "我觉得这个项目进度有点慢。",
        "tts_text": "嗯，那个，我觉得，就是，这个项目进度有点慢。",
        "context": "chat",
        "focus_app": "Slack",
    },

    # Long sentence
    {
        "id": "zh_long_1",
        "text": "我们公司最近在做一个新的产品，主要是面向企业用户的，预计下个月就可以上线了。",
        "context": "chat",
        "focus_app": "WeChat",
    },
]


# ─── Audio Generation (macOS TTS) ───

def generate_test_audio(test_cases: list, output_dir: Path):
    """Generate WAV files using macOS `say` command."""
    output_dir.mkdir(parents=True, exist_ok=True)

    for tc in test_cases:
        wav_path = output_dir / f"{tc['id']}.wav"
        if wav_path.exists():
            print(f"  [skip] {tc['id']}: already exists")
            continue

        # Use tts_text if provided (for filler word tests), otherwise use text
        tts_text = tc.get("tts_text", tc["text"])
        lang = tc.get("language", "zh")
        voice = "Tingting" if lang == "zh" else "Samantha"

        aiff_path = output_dir / f"{tc['id']}.aiff"
        subprocess.run(
            ["say", "-v", voice, "-o", str(aiff_path), tts_text],
            check=True,
        )
        # Convert to WAV
        subprocess.run(
            ["afconvert", "-f", "WAVE", "-d", "LEI16@16000", str(aiff_path), str(wav_path)],
            check=True,
        )
        aiff_path.unlink()
        print(f"  [gen] {tc['id']}: {wav_path}")


# ─── Character Error Rate ───

def cer(reference: str, hypothesis: str) -> float:
    """Calculate Character Error Rate using edit distance."""
    ref = list(reference.replace(" ", ""))
    hyp = list(hypothesis.replace(" ", ""))
    n = len(ref)
    m = len(hyp)
    if n == 0:
        return 0.0 if m == 0 else 1.0

    d = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        d[i][0] = i
    for j in range(m + 1):
        d[0][j] = j

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            if ref[i - 1] == hyp[j - 1]:
                d[i][j] = d[i - 1][j - 1]
            else:
                d[i][j] = 1 + min(d[i - 1][j], d[i][j - 1], d[i - 1][j - 1])

    return d[n][m] / n


# ─── Test Runners ───

async def test_asr(backend_url: str, audio_dir: Path, test_cases: list) -> list:
    """Test ASR accuracy by sending audio files."""
    import httpx

    results = []
    for tc in test_cases:
        wav_path = audio_dir / f"{tc['id']}.wav"
        if not wav_path.exists():
            print(f"  [skip] {tc['id']}: no audio file")
            continue

        lang = tc.get("language", "zh")
        async with httpx.AsyncClient(timeout=30) as client:
            with open(wav_path, "rb") as f:
                resp = await client.post(
                    f"{backend_url}/v1/transcribe",
                    files={"audio": (wav_path.name, f, "audio/wav")},
                    data={"context": tc["context"], "language": lang, "polish": "false"},
                )
            data = resp.json()

        raw = data.get("raw_text", "")
        expected = tc.get("tts_text", tc["text"])  # Compare against what was actually spoken
        error_rate = cer(expected, raw)

        results.append({
            "id": tc["id"],
            "expected": expected,
            "got": raw,
            "cer": error_rate,
            "latency_ms": data.get("stt_latency_ms", 0),
        })

        status = "PASS" if error_rate < 0.15 else "FAIL"
        print(f"  [{status}] {tc['id']}: CER={error_rate:.1%} | expected: {expected[:40]} | got: {raw[:40]}")

    return results


async def test_polish(backend_url: str, test_cases: list) -> list:
    """Test polish accuracy by sending raw text for correction."""
    import httpx

    results = []
    for tc in test_cases:
        # Simulate ASR errors for polish testing
        raw_text = tc.get("tts_text", tc["text"])
        expected = tc["text"]
        lang = tc.get("language", "zh")

        async with httpx.AsyncClient(timeout=30) as client:
            resp = await client.post(
                f"{backend_url}/v1/polish",
                json={
                    "text": raw_text,
                    "context": tc["context"],
                    "language": lang,
                    "polish": True,
                },
            )
            data = resp.json()

        polished = data.get("polished_text", "")
        error_rate = cer(expected, polished)

        results.append({
            "id": tc["id"],
            "input": raw_text,
            "expected": expected,
            "got": polished,
            "cer": error_rate,
            "latency_ms": data.get("latency_ms", 0),
        })

        status = "PASS" if error_rate < 0.1 else "FAIL"
        print(f"  [{status}] {tc['id']}: CER={error_rate:.1%} | got: {polished[:50]}")

    return results


async def test_e2e(backend_url: str, audio_dir: Path, test_cases: list) -> list:
    """End-to-end test: audio → ASR → polish → compare with ground truth."""
    import httpx

    results = []
    for tc in test_cases:
        wav_path = audio_dir / f"{tc['id']}.wav"
        if not wav_path.exists():
            continue

        expected = tc["text"]
        lang = tc.get("language", "zh")

        async with httpx.AsyncClient(timeout=30) as client:
            with open(wav_path, "rb") as f:
                resp = await client.post(
                    f"{backend_url}/v1/transcribe",
                    files={"audio": (wav_path.name, f, "audio/wav")},
                    data={"context": tc["context"], "language": lang, "polish": "true"},
                )
            data = resp.json()

        raw = data.get("raw_text", "")
        polished = data.get("polished_text", "")
        raw_cer = cer(expected, raw)
        polished_cer = cer(expected, polished)
        improvement = raw_cer - polished_cer

        results.append({
            "id": tc["id"],
            "expected": expected,
            "raw": raw,
            "polished": polished,
            "raw_cer": raw_cer,
            "polished_cer": polished_cer,
            "improvement": improvement,
            "total_latency_ms": data.get("total_latency_ms", 0),
        })

        status = "PASS" if polished_cer < 0.15 else "FAIL"
        marker = "+" if improvement > 0 else ""
        print(f"  [{status}] {tc['id']}: raw_CER={raw_cer:.1%} → polished_CER={polished_cer:.1%} ({marker}{improvement:.1%}) | {polished[:50]}")

    return results


# ─── Report ───

def print_report(title: str, results: list, metric_key: str = "cer"):
    if not results:
        return
    avg = sum(r[metric_key] for r in results) / len(results)
    passed = sum(1 for r in results if r[metric_key] < 0.15)
    total_latency = sum(r.get("latency_ms", r.get("total_latency_ms", 0)) for r in results)

    print(f"\n{'='*60}")
    print(f" {title}")
    print(f"{'='*60}")
    print(f" Tests:    {len(results)}")
    print(f" Passed:   {passed}/{len(results)} ({passed/len(results):.0%})")
    print(f" Avg CER:  {avg:.1%}")
    print(f" Latency:  {total_latency}ms total, {total_latency//max(len(results),1)}ms avg")
    print(f"{'='*60}\n")


# ─── Main ───

async def main():
    parser = argparse.ArgumentParser(description="VoiceInject accuracy test")
    parser.add_argument("--url", default="http://127.0.0.1:9091", help="Backend URL")
    parser.add_argument("--generate-audio", action="store_true", help="Generate TTS test audio")
    parser.add_argument("--asr-only", action="store_true", help="Test ASR only")
    parser.add_argument("--polish-only", action="store_true", help="Test polish only")
    parser.add_argument("--audio-dir", default="tests/audio", help="Audio files directory")
    args = parser.parse_args()

    audio_dir = Path(args.audio_dir)

    if args.generate_audio:
        print("\n[Generating test audio files]")
        generate_test_audio(TEST_CASES, audio_dir)
        print("Done.\n")
        return

    print(f"\nBackend: {args.url}\n")

    if args.polish_only:
        print("[Polish Test]")
        results = await test_polish(args.url, TEST_CASES)
        print_report("Polish Accuracy", results)
        return

    if args.asr_only:
        print("[ASR Test]")
        results = await test_asr(args.url, audio_dir, TEST_CASES)
        print_report("ASR Accuracy", results)
        return

    # Full E2E test
    print("[End-to-End Test: Audio → ASR → Polish]")
    results = await test_e2e(args.url, audio_dir, TEST_CASES)
    print_report("End-to-End Accuracy", results, metric_key="polished_cer")

    # Save results as JSON
    report_path = Path("tests/results.json")
    report_path.parent.mkdir(exist_ok=True)
    with open(report_path, "w") as f:
        json.dump({
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "backend": args.url,
            "results": results,
        }, f, indent=2, ensure_ascii=False)
    print(f"Results saved to {report_path}")


if __name__ == "__main__":
    asyncio.run(main())
