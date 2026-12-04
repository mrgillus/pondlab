# PondLab 0.1.0

Windows-local recording inventory and metadata validation. Python 3.10+ and Git required; FFmpeg/ffprobe required for probe. No third-party Python packages yet.

Run in PowerShell from the cloned repository:

```powershell
py -3 pondlab.py --recordings "E:\PondCamera" --data "E:\PondLab" scan
py -3 pondlab.py --recordings "E:\PondCamera" --data "E:\PondLab" probe --limit 10
py -3 pondlab.py --recordings "E:\PondCamera" --data "E:\PondLab" serve
```

Open http://127.0.0.1:8765. If ffprobe is unavailable, install FFmpeg and reopen PowerShell. The scan and probe commands do not write to the camera archive. Do not expose the dashboard publicly; it has no authentication and binds only to loopback.

## Limitations
Inventory is a snapshot and does not remove deleted source entries yet. Metadata probing is not full video decoding. No live stream, GPU inference, fish identity, alerts or automated scheduling implemented yet. File modification times are not verified capture times. No actual camera footage has been tested.

## Next milestones
1. Validate video decoding and capture timestamps on real recordings; implement safe incremental ingestion and resource limits.
2. Benchmark local GPU inference, add animal detection and tracking.
3. Build fish enrollment, uncertainty-aware re-identification and human review.
4. Census and seasonal sighting baselines; event clips and notifications.
5. Authenticated remote access and optional environmental sensors.

Keep all recordings, credentials and databases local. Never commit camera configuration or personal imagery.
