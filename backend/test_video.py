"""Exercise the real video through Express with YOLO and VLM concurrently."""
import base64
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import statistics
import time
from urllib.request import Request, urlopen
import cv2

ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads((ROOT / "local-config.json").read_text())
BASE = "http://127.0.0.1:3000"


def request(route, body=None):
    req = Request(BASE + route, data=json.dumps(body).encode() if body is not None else None,
                  headers={"Content-Type": "application/json"})
    with urlopen(req, timeout=40) as response:
        return json.load(response)


def main():
    health = request("/api/local/health")
    assert health["ready"] and health["yolo"]["device"] == "cuda"
    assert Path(health["yolo"]["weights"]).resolve() == (ROOT / CONFIG["yoloWeights"]).resolve()
    video = cv2.VideoCapture(str(ROOT / CONFIG["testVideo"]))
    assert video.isOpened(), "Cannot open test video"
    fps = video.get(cv2.CAP_PROP_FPS)
    frame_count = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = frame_count / fps
    records, analyses = [], []
    pending = None
    start = time.perf_counter()
    next_vlm = 0
    last_frame = -1
    with ThreadPoolExecutor(max_workers=1) as pool:
        while time.perf_counter() - start < duration:
            elapsed = time.perf_counter() - start
            frame_index = min(int(elapsed * fps), frame_count - 1)
            if frame_index == last_frame:
                time.sleep(.001)
                continue
            # Decode forward and drop frames already behind wall clock, like live playback.
            for _ in range(frame_index - last_frame):
                ok, frame = video.read()
                if not ok:
                    break
            if not ok:
                break
            last_frame = frame_index
            ok, encoded = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
            assert ok
            encoded = base64.b64encode(encoded).decode()
            tick = time.perf_counter()
            detected = request('/api/yolo/infer', {'imageBase64': encoded,
                'confThreshold': CONFIG.get('confidenceThreshold', .25)})
            detections = detected['detections']
            assert all(d['label'] in health['yolo']['classes'].values() for d in detections)
            assert all(0 <= v <= 1 for d in detections for v in d['bbox'].values())
            records.append({'frame': frame_index, 'video_seconds': frame_index / fps,
                'yolo_ms': detected['inferenceMs'], 'round_trip_ms': round((time.perf_counter()-tick)*1000, 1),
                'detections': len(detections), 'vlm_in_flight': pending is not None and not pending.done()})
            if pending is not None and pending.done():
                analyses.append(pending.result())
                pending = None
            if elapsed >= next_vlm and pending is None:
                pending = pool.submit(request, '/api/vlm/analyze', {'imageBase64': encoded,
                    'detections': detections, 'frameId': frame_index, 'videoTime': frame_index / fps,
                    'vlmConfig': {'provider': 'local-backend'}})
                next_vlm = elapsed + 1
        if pending:
            analyses.append(pending.result())
    video.release()
    assert records and analyses, "Both YOLO and VLM must produce actual results"
    assert all(a['inferencePerformed'] and a['analysis']['narrativeSummary'] for a in analyses)
    assert any(r['vlm_in_flight'] for r in records), "YOLO must continue during VLM inference"
    assert any(r['detections'] for r in records), "No bounding boxes returned for this test video"
    assert len(analyses) >= 8, "VLM must refresh continuously, even for empty detections"
    report = {'video': str((ROOT / CONFIG['testVideo']).resolve()), 'health': health,
        'source_fps': fps, 'source_duration_seconds': duration,
        'processed_frames': len(records), 'effective_detection_fps': round(len(records)/duration, 2),
        'median_yolo_ms': statistics.median(r['yolo_ms'] for r in records),
        'median_round_trip_ms': statistics.median(r['round_trip_ms'] for r in records),
        'vlm_results': len(analyses), 'median_vlm_ms': statistics.median(a['latencyMs'] for a in analyses),
        'yolo_frames_while_vlm_busy': sum(r['vlm_in_flight'] for r in records),
        'frames_with_detections': sum(r['detections'] > 0 for r in records),
        'analyses': analyses, 'frames': records}
    (ROOT / '.runtime').mkdir(exist_ok=True)
    (ROOT / '.runtime/video-test.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps({k: v for k, v in report.items() if k not in ('health', 'frames', 'analyses')}, indent=2))


if __name__ == '__main__':
    main()
