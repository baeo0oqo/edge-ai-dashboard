# Edge AI Hardware Benchmark Dashboard

YOLOv8n benchmark dashboard comparing Raspberry Pi 5 + Hailo-8 and Jetson Orin Nano using the uploaded three-run power datasets.

## Run

1. Install Python 3.10+.
2. In this folder, run:

```bash
pip install -r requirements.txt
streamlit run app.py
```

Your browser should open the dashboard (typically http://localhost:8501).

## Notes

- Hailo: USB-C DC input for Pi 5 + Hailo-8, 10 Hz; batch power windows are estimated rather than timestamp-synchronized.
- Jetson: VDD_IN module input from tegrastats. Different power boundaries mean FPS/W comparisons are illustrative, not an absolute hardware efficiency ranking.
- All benchmark figures come from the uploaded November 18–21 power-run files, not the earlier project report.
- Power traces are included for both devices, with Jetson sample indices rather than inferred time offsets.
