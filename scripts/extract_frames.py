"""Standalone blackboard keyframe extractor for any lecture (including already-processed ones).

Usage via environment variables:
  COURSE_ID          Required. Target iCourse course_id.
  SUB_IDS            Optional. Comma-separated sub_ids to extract.
                     If empty, extracts the most recent RECENT_N lectures with playback.
  RECENT_N           Optional. Number of recent lectures when SUB_IDS is empty (default: 2).
  FRAME_INTERVAL_SEC Optional. Seconds between frames (default: 180).
  FRAMES_DIR         Optional. Output root directory (default: data/frames).
"""

from concurrent.futures import ThreadPoolExecutor, as_completed
import os
import re
import subprocess
import sys
import threading
import time

# Ensure project root is importable when invoked as `python scripts/extract_frames.py`
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.api.icourse import ICourseClient
from src.api.webvpn import SecondFactorError, WebVPNSession


def login_with_retry(max_attempts: int = 8) -> WebVPNSession:
    for attempt in range(max_attempts):
        vpn = WebVPNSession()
        try:
            print(f"\n[Login] WebVPN (attempt {attempt + 1}/{max_attempts})...", flush=True)
            vpn.login()
            print("[Login] iCourse CAS...", flush=True)
            vpn.authenticate_icourse()
            if not ICourseClient(vpn).check_alive():
                raise RuntimeError("iCourse auth not verified via API")
            return vpn
        except SecondFactorError:
            vpn.session.close()
            raise
        except Exception as e:
            vpn.session.close()
            if attempt < max_attempts - 1:
                print(f"  Failed: {type(e).__name__}: {e}; retrying...", flush=True)
                time.sleep(5)
            else:
                raise


def _safe_name(text: str, max_len: int = 48) -> str:
    cleaned = re.sub(r'[\\/:*?"<>|\s]+', "_", str(text or "")).strip("_")
    return (cleaned or "untitled")[:max_len]


def _rename_with_timestamps(frame_dir: str, interval_sec: int) -> int:
    files = sorted(f for f in os.listdir(frame_dir) if f.startswith("frame_") and f.endswith(".jpg"))
    for idx, fname in enumerate(files):
        sec = idx * interval_sec
        mm, ss = divmod(sec, 60)
        new_name = f"{mm:03d}m{ss:02d}s.jpg"
        os.replace(os.path.join(frame_dir, fname), os.path.join(frame_dir, new_name))
    return len(files)


def main() -> int:
    course_id = os.environ.get("COURSE_ID", "").strip()
    if not course_id:
        print("ERROR: COURSE_ID is required.")
        return 1

    raw_sub_ids = os.environ.get("SUB_IDS", "").strip()
    wanted_subs = [s.strip() for s in raw_sub_ids.split(",") if s.strip()]
    recent_n = max(1, int(os.environ.get("RECENT_N", "2") or "2"))
    interval_sec = max(15, int(os.environ.get("FRAME_INTERVAL_SEC", "180") or "180"))
    frames_root = os.environ.get("FRAMES_DIR", os.path.join("data", "frames"))

    vpn = login_with_retry()
    client = ICourseClient(vpn)

    detail = client.get_course_detail(course_id)
    course_title = detail.get("title", course_id)
    lectures = detail.get("lectures", [])
    print(f"[Course] {course_title} ({course_id}), total lectures: {len(lectures)}")

    if wanted_subs:
        by_id = {str(l["sub_id"]): l for l in lectures}
        targets = []
        for sid in wanted_subs:
            if sid in by_id:
                targets.append(by_id[sid])
            else:
                targets.append({"sub_id": sid, "sub_title": f"sub_{sid}", "date": ""})
    else:
        with_video = [l for l in lectures if l.get("has_playback")]
        pool = with_video or lectures
        pool.sort(key=lambda l: (l.get("date") or "", str(l.get("sub_id") or "")))
        targets = pool[-recent_n:]

    if not targets:
        print("No target lectures found.")
        return 0

    max_workers = max(1, min(4, int(os.environ.get("MAX_WORKERS", "2") or "2")))
    client_lock = threading.Lock()

    def process_one(lec: dict) -> int:
        sub_id = str(lec["sub_id"])
        sub_title = lec.get("sub_title") or f"sub_{sub_id}"
        print(f"\n[Extract] {sub_title} (sub_id={sub_id})...", flush=True)

        with client_lock:
            if not client.check_alive():
                client.vpn = login_with_retry()
                client._userinfo = None
            url = client.get_video_url(course_id, sub_id)
            if not url:
                print(f"  [SKIP] No video URL available for {sub_id}", flush=True)
                return 0
            vpn_url, headers = client.get_stream_params(url)

        folder = f"{_safe_name(course_title, 28)}_{_safe_name(sub_title, 32)}_{sub_id}"
        out_dir = os.path.join(frames_root, folder)
        os.makedirs(out_dir, exist_ok=True)

        cmd = [
            "ffmpeg", "-y",
            "-skip_frame", "nokey",
            "-headers", headers,
            "-reconnect", "1",
            "-reconnect_streamed", "1",
            "-reconnect_delay_max", "5",
            "-i", vpn_url,
            "-an",
            "-vf", f"fps=1/{interval_sec},scale=1280:-2",
            "-q:v", "5",
            os.path.join(out_dir, "frame_%04d.jpg"),
        ]
        res = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        if res.returncode != 0:
            err_tail = res.stderr.decode("utf-8", errors="replace")[-600:]
            print(f"  [WARN] ffmpeg exited {res.returncode} for {sub_id}:\n{err_tail}", flush=True)
            return 0

        count = _rename_with_timestamps(out_dir, interval_sec)
        print(f"  [OK] Saved {count} frames -> {out_dir}", flush=True)
        return count

    total_frames = 0
    workers = min(max_workers, len(targets))
    print(f"[Plan] Extracting {len(targets)} lecture(s) with {workers} worker(s)...", flush=True)
    if workers == 1:
        for lec in targets:
            total_frames += process_one(lec)
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = [pool.submit(process_one, lec) for lec in targets]
            for fut in as_completed(futs):
                total_frames += fut.result()

    print(f"\n[Done] Total frames extracted: {total_frames}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
