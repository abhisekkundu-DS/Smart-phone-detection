# PhoneDetect AI (Flask)

Modular Python Flask implementation of **PhoneDetect AI | Real-Time Mobile Phone Detection**.

## Project Structure

```
mobile-phone/
├── run.py
├── config.py
├── requirements.txt
├── model/
│   └── best_100-epoches.pt         # Custom YOLO phone detection model (auto-loaded)
├── app/
│   ├── __init__.py
│   ├── routes/
│   │   ├── pages.py
│   │   └── api.py
│   ├── services/
│   │   ├── detector.py
│   │   ├── snapshot_store.py
│   │   └── stats_tracker.py
│   ├── templates/
│   │   ├── base.html
│   │   ├── index.html
│   │   └── partials/
│   │       ├── _header.html
│   │       ├── _video_stage.html
│   │       └── _sidebar.html
│   └── static/
│       ├── css/
│       │   ├── variables.css
│       │   ├── layout.css
│       │   └── components.css
│       └── js/
│           ├── state.js
│           ├── logger.js
│           ├── api.js
│           ├── renderer.js
│           ├── snapshots.js
│           ├── camera.js
│           └── main.js
└── tests/
    └── test_app.py
```

## Quick Start

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python run.py
```

Then open http://localhost:5000.

## Tests

```bash
.venv/bin/pytest
```
