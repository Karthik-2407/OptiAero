# AeroTwin-AI

**AI-Enabled Real-Time Digital Twin System for Health Monitoring, Fault Prediction and Mission Reliability Enhancement of Aero Piston Engines used in MALE UAVs.**

> **Research Prototype** — Built for Smart India Hackathon 2026 (SIH26054). This simulator uses physics-informed models based on publicly available Rotax 912-class engine parameters. It does not represent any specific DRDO engine. Real UAV telemetry is not used; the system is designed so that real telemetry could be integrated later.

## Quick Start

### Prerequisites
- Python 3.11+

### Setup
```bash
cd AeroTwin-AI
pip install -r requirements.txt
```

### Run Demo
```bash
# Healthy engine mission
python scripts/demo_telemetry.py

# With fault injection
python scripts/demo_telemetry.py --fault bearing_degradation --severity 0.6
```

### Generate Dataset
```bash
python scripts/generate_dataset.py --missions 100
```

### Run Tests
```bash
pytest tests/ -v
```

## Architecture

```
Simulator (UAV + Engine + Sensors)
    → Offline Dataset Generation
    → ML Training (Phase 2)
    → Real-Time Inference (Phase 3)
    → Digital Twin (Phase 4)
    → Dashboard (Phase 5)
```

## Project Structure

```
AeroTwin-AI/
├── backend/
│   └── simulator/       # Physics-informed simulation
│       ├── physics.py       # Atmospheric & thermal models
│       ├── engine_model.py  # Piston engine simulation
│       ├── uav_model.py     # UAV flight model
│       ├── mission.py       # Mission profile manager
│       ├── sensors.py       # Sensor noise layer
│       └── fault_manager.py # Fault injection
├── scripts/
│   ├── demo_telemetry.py    # CLI demo
│   └── generate_dataset.py  # Dataset generation
└── tests/
    └── test_simulator.py    # Physics validation tests
```

## Engine Reference

The simulator is based on the **Rotax 912-class** four-cylinder, four-stroke aero piston engine:
- Displacement: 1352 cc
- Rated power: 100 HP @ 5500 RPM
- Max RPM: 5800 (5-minute limit)
- CHT limit: 150°C
- EGT limit: 900°C
- Oil pressure: 2.0–5.0 bar
- TBO: 2000 hours

## License

Research prototype — SIH 2026.
