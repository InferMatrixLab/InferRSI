import argparse
import json
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from statistics import mean, median

PROMPT = (
    "At night, while their owner sleeps in a bedroom, three cats march in "
    "loudly playing tiny brass instruments, then abruptly file out."
)


def probe_mp4(path: Path) -> dict:
    info = {
        "exists": path.exists(),
        "size_bytes": path.stat().st_size if path.exists() else 0,
        "valid_decode": False,
        "streams": [],
        "error": None,
    }
    if not path.exists() or info["size_bytes"] == 0:
        info["error"] = "missing_or_empty"
        return info
    try:
        out = subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "stream=index,codec_type,codec_name,width,height,r_frame_rate,nb_frames,duration,sample_rate,channels",
                "-of",
                "json",
                str(path),
            ],
            stderr=subprocess.STDOUT,
            text=True,
            timeout=60,
        )
        data = json.loads(out)
        info["streams"] = data.get("streams", [])
        types = {s.get("codec_type") for s in info["streams"]}
        info["has_video"] = "video" in types
        info["has_audio"] = "audio" in types
        proc = subprocess.run(
            ["ffmpeg", "-v", "error", "-i", str(path), "-map", "0:v:0", "-map", "0:a:0", "-f", "null", "-"],
            capture_output=True,
            text=True,
            timeout=120,
        )
        info["valid_decode"] = proc.returncode == 0
        if proc.returncode != 0:
            info["error"] = proc.stderr.strip()[:500]
    except Exception as exc:
        info["error"] = str(exc)[:500]
    return info


def run_omni_request(
    port: int,
    out_path: Path,
    steps: int,
    duration: float | None,
    num_frames: int | None,
    fps: int | None,
    quality: str | None,
    timeout: int,
    *,
    prompt: str = PROMPT,
    seed: int = 1101,
    width: int = 1344,
    height: int = 768,
    aspect_ratio: str = "16:9",
    flow_shift: float = 12.0,
    audio_flow_shift: float = 3.0,
    task: str = "t2va",
) -> dict:
    extra_params = {"task": task, "audio_flow_shift": audio_flow_shift}
    if duration is not None:
        extra_params["duration"] = duration
    cmd = [
        "curl",
        "-sS",
        "-w",
        "\n__HTTP_CODE__:%{http_code}\n",
        "--max-time",
        str(timeout),
        "-X",
        "POST",
        f"http://127.0.0.1:{port}/v1/videos/sync",
        "-F",
        f"prompt={prompt}",
        "-F",
        f"width={width}",
        "-F",
        f"height={height}",
        "-F",
        f"aspect_ratio={aspect_ratio}",
        "-F",
        f"num_inference_steps={steps}",
        "-F",
        f"flow_shift={flow_shift}",
        "-F",
        f"seed={seed}",
        "-F",
        f"extra_params={json.dumps(extra_params)}",
        "-o",
        str(out_path),
    ]
    if num_frames is not None:
        cmd.extend(["-F", f"num_frames={num_frames}"])
    if fps is not None:
        cmd.extend(["-F", f"fps={fps}"])
    if quality is not None:
        cmd.extend(["-F", f"quality={quality}"])

    t0 = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True)
    elapsed = time.perf_counter() - t0
    http_code = None
    for line in proc.stdout.splitlines():
        if line.startswith("__HTTP_CODE__:"):
            try:
                http_code = int(line.split(":", 1)[1].strip())
            except ValueError:
                pass
    rec = {
        "e2e_s": round(elapsed, 4),
        "rc": proc.returncode,
        "http_code": http_code,
        "stderr": proc.stderr.strip()[:500],
        "output_path": str(out_path),
    }
    if proc.returncode == 0 and http_code == 200:
        rec["mp4"] = probe_mp4(out_path)
    else:
        body = ""
        if out_path.exists() and out_path.stat().st_size < 16384:
            body = out_path.read_text(errors="replace")[:500]
        rec["error_body"] = body
    return rec


def http_json(url: str, payload: dict | None = None, timeout: int = 60) -> tuple[int, dict | str]:
    data = None
    headers = {}
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            try:
                return resp.status, json.loads(raw)
            except Exception:
                return resp.status, raw
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", errors="replace")
        return e.code, raw


def run_sglang_request(
    port: int,
    out_path: Path,
    steps: int,
    duration: float,
    model_name: str,
    quality: str | None,
    timeout: int,
    *,
    prompt: str = PROMPT,
    seed: int = 1101,
    width: int = 1344,
    height: int = 768,
    aspect_ratio: str = "16:9",
    flow_shift: float = 12.0,
    audio_flow_shift: float = 3.0,
    task: str = "t2va",
) -> dict:
    payload = {
        "model": model_name,
        "prompt": prompt,
        "seconds": int(round(duration)),
        "task": task,
        "conditions": [],
        "target": {
            "short_edge": height,
            "aspect_ratio": aspect_ratio,
            "duration_seconds": duration,
        },
        "num_outputs_per_prompt": 1,
        "num_inference_steps": steps,
        "flow_shift": flow_shift,
        "audio_flow_shift": audio_flow_shift,
        "seed": seed,
    }
    if quality is not None:
        payload["quality"] = quality

    t0 = time.perf_counter()
    code, resp = http_json(f"http://127.0.0.1:{port}/v1/videos", payload=payload, timeout=120)
    if code not in (200, 201) or not isinstance(resp, dict) or not resp.get("id"):
        return {
            "e2e_s": round(time.perf_counter() - t0, 4),
            "http_code": code,
            "error": f"submit_failed: {str(resp)[:500]}",
        }
    vid = resp["id"]
    job_info = resp
    deadline = t0 + timeout
    while time.perf_counter() < deadline:
        sc, st = http_json(f"http://127.0.0.1:{port}/v1/videos/{vid}", timeout=30)
        if sc == 200 and isinstance(st, dict):
            job_info = st
            status = st.get("status")
            if status == "completed":
                break
            if status in ("failed", "cancelled", "error"):
                return {
                    "e2e_s": round(time.perf_counter() - t0, 4),
                    "video_id": vid,
                    "status": status,
                    "job_info": job_info,
                    "error": f"job_{status}",
                }
        time.sleep(0.1)
    else:
        return {
            "e2e_s": round(time.perf_counter() - t0, 4),
            "video_id": vid,
            "status": "timeout",
            "job_info": job_info,
            "error": "poll_timeout",
        }

    t_completed = time.perf_counter() - t0
    dl_cmd = [
        "curl",
        "-sS",
        "-L",
        "-w",
        "\n__HTTP_CODE__:%{http_code}\n",
        "--max-time",
        "120",
        f"http://127.0.0.1:{port}/v1/videos/{vid}/content",
        "-o",
        str(out_path),
    ]
    proc = subprocess.run(dl_cmd, capture_output=True, text=True)
    t_total = time.perf_counter() - t0
    http_code = None
    for line in proc.stdout.splitlines():
        if line.startswith("__HTTP_CODE__:"):
            try:
                http_code = int(line.split(":", 1)[1].strip())
            except ValueError:
                pass
    rec = {
        "e2e_s": round(t_total, 4),
        "poll_completed_s": round(t_completed, 4),
        "download_s": round(t_total - t_completed, 4),
        "video_id": vid,
        "http_code": http_code,
        "rc": proc.returncode,
        "job_info": job_info,
        "output_path": str(out_path),
    }
    if proc.returncode == 0 and http_code == 200:
        rec["mp4"] = probe_mp4(out_path)
    return rec


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--framework", choices=["omni", "sglang"], required=True)
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--tag", required=True)
    p.add_argument("--steps", type=int, default=50)
    p.add_argument("--duration", type=float, default=5.0)
    p.add_argument("--omit-duration", action="store_true")
    p.add_argument("--num-frames", type=int, default=None)
    p.add_argument("--fps", type=int, default=None)
    p.add_argument("--quality", type=str, default=None)
    p.add_argument("--task", type=str, default="t2va",
                   help="request task sent to the server (t2va or fl2va)")
    p.add_argument("--model-name", type=str, default="MiniMaxAI/MiniMax-H3")
    p.add_argument("--prompt", default=PROMPT)
    p.add_argument("--seed", type=int, default=1101)
    p.add_argument("--width", type=int, default=1344)
    p.add_argument("--height", type=int, default=768)
    p.add_argument("--aspect-ratio", default="16:9")
    p.add_argument("--flow-shift", type=float, default=12.0)
    p.add_argument("--audio-flow-shift", type=float, default=3.0)
    p.add_argument("--warmups", type=int, default=1)
    p.add_argument("--runs", type=int, default=3)
    p.add_argument("--timeout", type=int, default=1800)
    p.add_argument("--result-json", type=Path, required=True)
    args = p.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.result_json.parent.mkdir(parents=True, exist_ok=True)

    results = {
        "tag": args.tag,
        "framework": args.framework,
        "steps": args.steps,
        "duration": None if args.omit_duration else args.duration,
        "num_frames": args.num_frames,
        "fps": args.fps,
        "quality": args.quality,
        "warmups": [],
        "runs": [],
    }

    def fire(label: str) -> dict:
        out_path = args.out_dir / f"{args.tag}_{label}.mp4"
        now_s = time.strftime("%T")
        print(f"[{now_s}] {args.tag} {label} start (steps={args.steps})", flush=True)
        if args.framework == "omni":
            rec = run_omni_request(
                port=args.port,
                out_path=out_path,
                steps=args.steps,
                duration=None if args.omit_duration else args.duration,
                num_frames=args.num_frames,
                fps=args.fps,
                quality=args.quality,
                timeout=args.timeout,
                prompt=args.prompt,
                seed=args.seed,
                width=args.width,
                height=args.height,
                aspect_ratio=args.aspect_ratio,
                flow_shift=args.flow_shift,
                audio_flow_shift=args.audio_flow_shift,
                task=args.task,
            )
        else:
            rec = run_sglang_request(
                port=args.port,
                out_path=out_path,
                steps=args.steps,
                duration=args.duration,
                model_name=args.model_name,
                quality=args.quality,
                timeout=args.timeout,
                prompt=args.prompt,
                seed=args.seed,
                width=args.width,
                height=args.height,
                aspect_ratio=args.aspect_ratio,
                flow_shift=args.flow_shift,
                audio_flow_shift=args.audio_flow_shift,
                task=args.task,
            )
        ok = bool(rec.get("mp4", {}).get("valid_decode"))
        now_s = time.strftime("%T")
        e2e_v = rec.get("e2e_s")
        http_v = rec.get("http_code")
        print(f"[{now_s}] {args.tag} {label} done e2e={e2e_v}s http={http_v} valid_mp4={ok}", flush=True)
        return rec

    for i in range(args.warmups):
        rec = fire(f"warmup{i + 1}")
        results["warmups"].append(rec)
        args.result_json.write_text(json.dumps(results, indent=2))
        if not rec.get("mp4", {}).get("valid_decode"):
            print(f"FATAL: warmup failed for {args.tag}", flush=True)
            sys.exit(2)

    for i in range(args.runs):
        rec = fire(f"run{i + 1}")
        results["runs"].append(rec)
        args.result_json.write_text(json.dumps(results, indent=2))
        if not rec.get("mp4", {}).get("valid_decode"):
            print(f"FATAL: run{i + 1} failed for {args.tag}", flush=True)
            sys.exit(3)

    e2es = [r["e2e_s"] for r in results["runs"]]
    if e2es:
        results["summary"] = {
            "e2e_list_s": e2es,
            "mean_e2e_s": round(mean(e2es), 4),
            "median_e2e_s": round(median(e2es), 4),
            "derived_rtf_mean_5s": round(mean(e2es) / 5.0, 4),
            "derived_rtf_median_5s": round(median(e2es) / 5.0, 4),
        }
    args.result_json.write_text(json.dumps(results, indent=2))
    print(f"SUMMARY {args.tag}: {json.dumps(results.get('summary'))}", flush=True)


if __name__ == "__main__":
    main()
