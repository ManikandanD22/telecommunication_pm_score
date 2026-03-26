"""
Telecom PM Automation — ML-Integrated Flask Backend
Integrates: Battery Predictor, Anomaly Detector, Photo Analyzer, NLP Analyzer
"""

from flask import Flask, request, jsonify, render_template_string
from flask_cors import CORS
import os
import sys
import traceback

sys.path.insert(0, os.path.dirname(__file__))

from ml_models.battery_predictor import predict_battery_health, train_battery_model
from ml_models.anomaly_detector import detect_dg_anomaly, train_anomaly_model
from ml_models.photo_analyzer import analyze_pm_photo
from ml_models.nlp_analyzer import analyze_field_notes
def convert_numpy(obj):
    import numpy as np

    if isinstance(obj, dict):
        return {k: convert_numpy(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [convert_numpy(i) for i in obj]
    elif isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return float(obj)
    elif isinstance(obj, np.bool_):
        return bool(obj)
    else:
        return obj
app = Flask(__name__)
CORS(app)


# ─── Pre-train models on startup ────────────────────────────────────

print("[Startup] Initializing ML models...")
try:
    train_battery_model()
    train_anomaly_model()
    print("[Startup] All models ready.")
except Exception as e:
    print(f"[Startup] Warning: {e}")


# ─── HTML Frontend ───────────────────────────────────────────────────

FRONTEND = """
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8"/>
  <meta name="viewport" content="width=device-width, initial-scale=1.0"/>
  <title>Telecom PM Automation — ML Powered</title>
  <style>
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body { font-family: 'Segoe UI', sans-serif; background: #f0f4f8; color: #1a202c; }
    .header { background: linear-gradient(135deg, #1a365d, #2b6cb0); color: white;
              padding: 24px 32px; }
    .header h1 { font-size: 22px; font-weight: 600; }
    .header p  { font-size: 13px; opacity: 0.8; margin-top: 4px; }
    .container { max-width: 900px; margin: 32px auto; padding: 0 16px; }
    .card { background: white; border-radius: 12px; padding: 24px; margin-bottom: 20px;
            box-shadow: 0 1px 3px rgba(0,0,0,0.1); }
    .card h2 { font-size: 16px; font-weight: 600; margin-bottom: 16px; color: #2d3748;
               padding-bottom: 10px; border-bottom: 1px solid #e2e8f0; }
    .form-row { display: grid; grid-template-columns: 1fr 1fr; gap: 14px; margin-bottom: 14px; }
    label { font-size: 13px; font-weight: 500; color: #4a5568; display: block; margin-bottom: 5px; }
    input, textarea { width: 100%; padding: 9px 12px; border: 1px solid #cbd5e0;
                      border-radius: 8px; font-size: 14px; outline: none;
                      transition: border-color 0.2s; }
    input:focus, textarea:focus { border-color: #3182ce; }
    textarea { min-height: 80px; resize: vertical; }
    .btn { background: #2b6cb0; color: white; border: none; padding: 11px 28px;
           border-radius: 8px; font-size: 14px; font-weight: 500; cursor: pointer;
           transition: background 0.2s; }
    .btn:hover { background: #2c5282; }
    .btn:disabled { background: #a0aec0; cursor: not-allowed; }
    .result { margin-top: 20px; display: none; }
    .result-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 12px; }
    .metric { padding: 14px; border-radius: 8px; text-align: center; }
    .metric .value { font-size: 24px; font-weight: 700; }
    .metric .label { font-size: 12px; margin-top: 4px; opacity: 0.8; }
    .status-CRITICAL, .status-ANOMALY { background: #fff5f5; border: 1px solid #fc8181; color: #c53030; }
    .status-WARNING  { background: #fffaf0; border: 1px solid #f6ad55; color: #c05621; }
    .status-MONITOR  { background: #fffff0; border: 1px solid #f6e05e; color: #744210; }
    .status-HEALTHY, .status-NORMAL, .status-GOOD { background: #f0fff4; border: 1px solid #68d391; color: #276749; }
    .status-FAIR     { background: #ebf8ff; border: 1px solid #63b3ed; color: #2c5282; }
    .status-POOR     { background: #fffaf0; border: 1px solid #f6ad55; color: #c05621; }
    .issues { margin-top: 14px; }
    .issue-item { padding: 10px 14px; border-radius: 6px; margin-bottom: 8px;
                  background: #fff5f5; border-left: 3px solid #fc8181; font-size: 13px; }
    .rec { padding: 10px 14px; border-radius: 6px; background: #ebf8ff;
           border-left: 3px solid #63b3ed; font-size: 13px; margin-top: 12px; }
    .loading { display: none; text-align: center; padding: 20px; color: #718096; font-size: 14px; }
    .spinner { display: inline-block; width: 20px; height: 20px; border: 2px solid #e2e8f0;
               border-top-color: #3182ce; border-radius: 50%; animation: spin 0.8s linear infinite;
               margin-right: 8px; vertical-align: middle; }
    @keyframes spin { to { transform: rotate(360deg); } }
    .tag { display: inline-block; padding: 2px 10px; border-radius: 20px; font-size: 12px;
           font-weight: 500; margin: 2px; background: #ebf8ff; color: #2b6cb0; }
    @media (max-width: 600px) { .form-row { grid-template-columns: 1fr; } }
  </style>
</head>
<body>
<div class="header">
  <h1>Telecom PM Automation</h1>
  <p>ML-Powered Preventive Maintenance Analysis</p>
</div>
<div class="container">

  <!-- Input Form -->
  <div class="card">
    <h2>Site Information</h2>
    <div class="form-row">
      <div>
        <label>Site ID</label>
        <input id="siteId" type="text" placeholder="e.g. TN-CHN-0042"/>
      </div>
      <div>
        <label>Battery Voltage (V)</label>
        <input id="voltage" type="number" step="0.1" placeholder="e.g. 12.4"/>
      </div>
    </div>
    <div class="form-row">
      <div>
        <label>DG Run Hours (this month)</label>
        <input id="dgHours" type="number" placeholder="e.g. 65"/>
      </div>
      <div>
        <label>DG Hours (last month)</label>
        <input id="dgPrev" type="number" placeholder="e.g. 50"/>
      </div>
    </div>
    <div style="margin-bottom:14px">
      <label>Upload PM Photo</label>
      <input id="pmPhoto" type="file" accept="image/*"/>
    </div>
    <div style="margin-bottom:16px">
      <label>Field Notes (optional)</label>
      <textarea id="fieldNotes" placeholder="e.g. Found rust on battery terminals. Cable ties broken near sector antenna. Replaced fuse."></textarea>
    </div>
    <button class="btn" onclick="analyzeAll()" id="analyzeBtn">Analyze with ML</button>
  </div>

  <!-- Loading -->
  <div class="loading" id="loading">
    <span class="spinner"></span> Running ML analysis...
  </div>

  <!-- Results -->
  <div class="result" id="results">
  <div class="card" id="pmScoreCard">
    <h2>Overall PM Score</h2>
    <div id="pmScoreResult"></div>
  </div>
    <div class="card" id="batteryCard">
      <h2>Battery Health Prediction</h2>
      <div class="result-grid" id="batteryResult"></div>
    </div>

    <div class="card" id="dgCard">
      <h2>DG Anomaly Detection</h2>
      <div id="dgResult"></div>
    </div>

    <div class="card" id="photoCard">
      <h2>Photo Fault Analysis</h2>
      <div id="photoResult"></div>
    </div>

    <div class="card" id="nlpCard">
      <h2>Field Notes Analysis</h2>
      <div id="nlpResult"></div>
    </div>

  </div>
</div>

<script>
async function analyzeAll() {
  const btn = document.getElementById('analyzeBtn');
  const loading = document.getElementById('loading');
  const results = document.getElementById('results');

  const voltage = parseFloat(document.getElementById('voltage').value);
  const dgHours = parseFloat(document.getElementById('dgHours').value);
  const dgPrev  = parseFloat(document.getElementById('dgPrev').value) || 45;
  const siteId  = document.getElementById('siteId').value || 'UNKNOWN';
  const notes   = document.getElementById('fieldNotes').value || '';
  const photoFile = document.getElementById('pmPhoto').files[0];

  if (!voltage || !dgHours) {
    alert('Please enter Battery Voltage and DG Run Hours.');
    return;
  }

  btn.disabled = true;
  loading.style.display = 'block';
  results.style.display = 'none';

  const formData = new FormData();
  formData.append('site_id', siteId);
  formData.append('voltage', voltage);
  formData.append('dg_run_hours', dgHours);
  formData.append('dg_prev_month', dgPrev);
  formData.append('field_notes', notes);
  if (photoFile) formData.append('photo', photoFile);

  try {
    const resp = await fetch('/api/analyze', { method: 'POST', body: formData });
    const data = await resp.json();

    if (data.error) { alert('Error: ' + data.error); return; }

    renderBattery(data.battery);
    renderDG(data.dg_anomaly);
    renderPhoto(data.photo);
    renderNLP(data.nlp);
    renderPMScore(data.pm_score, data.overall_status);

    results.style.display = 'block';
    results.scrollIntoView({ behavior: 'smooth' });
  } catch (err) {
    alert('Request failed: ' + err.message);
  } finally {
    btn.disabled = false;
    loading.style.display = 'none';
  }
}

function renderBattery(b) {
  const el = document.getElementById('batteryResult');
  el.innerHTML = `
    <div class="metric status-${b.status}">
      <div class="value">${b.days_to_failure}d</div>
      <div class="label">Days to Failure</div>
    </div>
    <div class="metric status-${b.status}">
      <div class="value">${b.status}</div>
      <div class="label">Battery Status</div>
    </div>
    <div class="metric status-${b.status}">
      <div class="value">${b.voltage}V</div>
      <div class="label">Current Voltage</div>
    </div>
  `;
  el.innerHTML += `<div class="rec" style="grid-column:1/-1">${b.recommendation}</div>`;
}

function renderDG(d) {
  const el = document.getElementById('dgResult');
  const cls = d.is_anomaly ? 'status-ANOMALY' : 'status-NORMAL';
  el.innerHTML = `
    <div class="metric ${cls}" style="display:inline-block;min-width:200px;margin-bottom:12px">
      <div class="value">${d.status}</div>
      <div class="label">${d.dg_run_hours} hrs this month</div>
    </div>
  `;
  if (d.reasons && d.reasons.length) {
    el.innerHTML += '<div class="issues">' +
      d.reasons.map(r => `<div class="issue-item">${r}</div>`).join('') +
      `<div class="rec">Action: ${d.action}</div></div>`;
  }
}

function renderPhoto(p) {
  const el = document.getElementById('photoResult');
  if (!p || p.skipped) {
    el.innerHTML = '<p style="color:#718096;font-size:13px">No photo uploaded. Upload a PM photo for fault analysis.</p>';
    return;
  }
  if (p.error) { el.innerHTML = `<p style="color:red">${p.error}</p>`; return; }

  const cls = 'status-' + (p.overall_condition || 'GOOD');
  el.innerHTML = `
    <div class="metric ${cls}" style="display:inline-block;min-width:200px;margin-bottom:12px">
      <div class="value">${p.overall_condition}</div>
      <div class="label">Site Condition</div>
    </div>
    <div class="rec">${p.summary}</div>
  `;
  if (p.faults_detected && p.faults_detected.length) {
    el.innerHTML += '<div class="issues" style="margin-top:12px">' +
      p.faults_detected.map(f =>
        `<div class="issue-item"><strong>[${f.severity}]</strong> ${f.fault}
         (confidence: ${(f.confidence * 100).toFixed(0)}%)</div>`
      ).join('') + '</div>';
  }
}

function renderNLP(n) {
  const el = document.getElementById('nlpResult');
  if (!n || n.skipped) {
    el.innerHTML = '<p style="color:#718096;font-size:13px">No field notes provided.</p>';
    return;
  }
  el.innerHTML = `
    <div style="margin-bottom:10px">
      <strong>Priority:</strong> <span class="tag">${n.ticket_priority}</span>
      <strong style="margin-left:12px">Urgency:</strong> <span class="tag">${n.urgency}</span>
    </div>
    <div style="margin-bottom:10px">
      <strong>Components:</strong>
      ${(n.components_mentioned||[]).map(c=>`<span class="tag">${c}</span>`).join('')||'None detected'}
    </div>
    <div style="margin-bottom:10px">
      <strong>Actions:</strong>
      ${(n.actions_identified||[]).map(a=>`<span class="tag">${a}</span>`).join('')||'None detected'}
    </div>
    <div class="rec">${n.structured_summary}</div>
  `;
}
function renderPMScore(score, status) {
  const el = document.getElementById('pmScoreResult');

  let cls = 'status-GOOD';
  if (status === 'CRITICAL') cls = 'status-CRITICAL';
  else if (status === 'MODERATE') cls = 'status-WARNING';

  el.innerHTML = `
    <div class="metric ${cls}" style="display:inline-block;min-width:200px;">
      <div class="value">${score}</div>
      <div class="label">PM Score</div>
    </div>

    <div class="metric ${cls}" style="display:inline-block;min-width:200px;margin-left:10px;">
      <div class="value">${status}</div>
      <div class="label">Overall Status</div>
    </div>
  `;
}
</script>
</body>
</html>
"""


# ─── API Routes ──────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template_string(FRONTEND)
# ✅ PLACE HERE (TOP AREA)

def calculate_pm_score(battery, dg, photo, nlp):
    score = 0

    battery_score = min(100, battery.get("days_to_failure", 50))
    dg_score = 100 if not dg.get("is_anomaly", False) else 40

    if photo.get("skipped"):
        photo_score = 70
    else:
        photo_score = 100 if photo.get("overall_condition") == "GOOD" else 50

    if nlp.get("skipped"):
        nlp_score = 70
    else:
        nlp_score = 100 if nlp.get("urgency") == "LOW" else 60

    final_score = (
        0.3 * battery_score +
        0.3 * dg_score +
        0.2 * photo_score +
        0.2 * nlp_score
    )

    return round(final_score, 2)


@app.route("/api/analyze", methods=["POST"])
def analyze():
    try:
        voltage = float(request.form.get("voltage", 12.0))
        dg_hours = float(request.form.get("dg_run_hours", 50))
        dg_prev = float(request.form.get("dg_prev_month", 45))
        field_notes = request.form.get("field_notes", "").strip()
        photo_file = request.files.get("photo")

        # 1. Battery
        battery_result = predict_battery_health(voltage, dg_hours)

        # 2. DG
        dg_result = detect_dg_anomaly(
            dg_run_hours=dg_hours,
            dg_run_prev_month=dg_prev,
            dg_run_3m_avg=(dg_hours + dg_prev) / 2
        )

        # 3. Photo
        if photo_file and photo_file.filename:
            photo_bytes = photo_file.read()
            photo_result = analyze_pm_photo(photo_bytes)
        else:
            photo_result = {"skipped": True}

        # 4. NLP
        if field_notes:
            nlp_result = analyze_field_notes(field_notes)
        else:
            nlp_result = {"skipped": True}

        # ✅ PLACE YOUR CODE HERE
        pm_score = calculate_pm_score(
            battery_result,
            dg_result,
            photo_result,
            nlp_result
        )

        if pm_score >= 80:
            status = "GOOD"
        elif pm_score >= 60:
            status = "MODERATE"
        else:
            status = "CRITICAL"

        # ✅ RESPONSE
        response = {
            "battery": battery_result,
            "dg_anomaly": dg_result,
            "photo": photo_result,
            "nlp": nlp_result,
            "pm_score": pm_score,
            "overall_status": status
        }

        # ✅ FIX JSON ERROR HERE
        clean_response = convert_numpy(response)

        return jsonify(clean_response)

    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "ml_models": ["battery", "anomaly", "photo", "nlp"]})


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)