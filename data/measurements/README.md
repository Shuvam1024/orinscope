# Measurements from the device

Outputs recorded on the Jetson Orin Nano (8 GB developer kit). These are the
only device numbers quoted in the main README.

| File | What it is |
| --- | --- |
| `csi_frame_report.json` | Frame health and memory pricing for one 1920x1080 CSI camera frame |
| `voice_capture_report.json` | Geometry, level, and bit-use checks on a 10 s USB-microphone voice clip |
| `av_sync_session.json` | Paired audio and camera decisions from an A/V calibration session, with capture/available/decided stamps |

Raw audio and images are not kept. Re-run the commands in the main README on
the board to regenerate or extend these.
