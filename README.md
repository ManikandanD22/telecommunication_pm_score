# Telecom PM Automation — ML Integration

## Project Structure

```
telecom_pm_ml/
├── app.py                          ← Main Flask app (run this)
├── requirements.txt
├── models/                         ← Auto-created when app starts
│   ├── battery_model.pkl
│   ├── battery_scaler.pkl
│   ├── anomaly_model.pkl
│   └── anomaly_scaler.pkl
└── ml_models/
    ├── battery_predictor.py        ← ML 1: Battery failure prediction
    ├── anomaly_detector.py         ← ML 2: DG anomaly detection
    ├── photo_analyzer.py           ← ML 3: Computer vision (OpenCV + CNN)
    └── nlp_analyzer.py             ← ML 4: NLP field notes analysis
```

## Setup

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. (Optional) Install spaCy for better NLP
pip install spacy
python -m spacy download en_core_web_sm

# 3. (Optional) Install TensorFlow for CNN photo analysis
pip install tensorflow

# 4. Run the app
python app.py
```

App runs at: http://localhost:5000

## ML Models Explained

| Model | Input | Output | Algorithm |
|-------|-------|--------|-----------|
| Battery predictor | Voltage (V) | Days to failure | Random Forest |
| DG anomaly detector | DG run hours | Normal / Anomaly | Isolation Forest |
| Photo analyzer | PM photo | Faults detected | OpenCV / CNN |
| NLP analyzer | Field notes | Structured summary | Rule-based / spaCy |

## API Endpoint

**POST /api/analyze**

Form fields:
- `site_id` (str)
- `voltage` (float) — battery voltage in volts
- `dg_run_hours` (float) — DG hours this month
- `dg_prev_month` (float) — DG hours last month
- `field_notes` (str) — free-form engineer notes
- `photo` (file) — PM site photo

Response:
```json
{
  "battery":    { "status": "WARNING", "days_to_failure": 32.4, "recommendation": "..." },
  "dg_anomaly": { "is_anomaly": true, "status": "ANOMALY", "reasons": [...] },
  "photo":      { "overall_condition": "POOR", "faults_detected": [...] },
  "nlp":        { "ticket_priority": "P2 - High", "components_mentioned": [...] }
}
```

## Improving the Models

1. **Battery model**: Replace `generate_sample_data()` in `battery_predictor.py`
   with your real CSV of historical battery readings.

2. **Anomaly model**: Replace `generate_sample_dg_data()` in `anomaly_detector.py`
   with your real DG run hour history.

3. **Photo model**: Collect 500+ labeled telecom site images per fault class,
   then fine-tune MobileNetV2 in `photo_analyzer.py` using transfer learning.

4. **NLP model**: Add more keywords to the dictionaries in `nlp_analyzer.py`
   based on your engineers' vocabulary.
