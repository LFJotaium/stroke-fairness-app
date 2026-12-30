"""
EquiStroke AI — Clinical Stroke Risk Prediction & Fairness CDSS
Authors: Malek Abu Shah (214230617), Abed Abo Asba (324227581)
Run: python3 app.py  ->  http://localhost:3000
"""

import json
import os
from http.server import BaseHTTPRequestHandler, HTTPServer

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(BASE_DIR, "healthcare-dataset-stroke-data.csv")
PORT = int(os.environ.get("PORT", "3000"))

FEAT_COLS = [
    "age",
    "hypertension",
    "heart_disease",
    "avg_glucose_level",
    "bmi",
    "ever_married_bin",
    "smokes_bin",
    "formerly_smoked_bin",
    "is_self_employed",
    "is_female",
    "is_rural",
    "vascular_metabolic",
    "young_high_risk",
]

FEAT_LABELS_HE = {
    "age": "גיל",
    "hypertension": "יתר לחץ דם",
    "heart_disease": "מחלת לב",
    "avg_glucose_level": "רמת גלוקוז ממוצעת",
    "bmi": "מדד BMI",
    "ever_married_bin": "מצב משפחתי (נשוי/אה בעבר)",
    "smokes_bin": "עישון פעיל",
    "formerly_smoked_bin": "עישון בעבר",
    "is_self_employed": "תעסוקה (עצמאי/ת)",
    "is_female": "מגדר (אישה)",
    "is_rural": "אזור מגורים (כפרי)",
    "vascular_metabolic": "אינטראקציה וסקולרית-מטבולית",
    "young_high_risk": "פרופיל סיכון גבוה בגיל צעיר",
}


def build_feature_row(d):
    age = float(d["age"])
    htn = int(d["hypertension"])
    hd = int(d["heart_disease"])
    gluc = float(d["avg_glucose_level"])
    bmi = float(d["bmi"])
    married = 1 if d["ever_married"] == "Yes" else 0
    smokes = 1 if d["smoking_status"] == "smokes" else 0
    former = 1 if d["smoking_status"] == "formerly smoked" else 0
    self_emp = 1 if d["work_type"] == "Self-employed" else 0
    is_fem = 1 if d["gender"] == "Female" else 0
    is_rur = 1 if d["Residence_type"] == "Rural" else 0
    high_gluc = max(0.0, (gluc - 140.0) / 60.0)
    vasc_met = (htn + 1.2 * hd) * (1.0 + high_gluc)
    young_hr = 1 if (age < 65 and ((htn == 1 and gluc > 140) or (hd == 1 and smokes == 1))) else 0
    return np.array([
        age, htn, hd, gluc, bmi, married, smokes, former,
        self_emp, is_fem, is_rur, vasc_met, young_hr
    ], dtype=float)


def train_models():
    df = pd.read_csv(CSV_PATH)
    df["bmi"] = df["bmi"].fillna(df["bmi"].median())
    df = df[df["gender"].isin(["Female", "Male"])].copy().reset_index(drop=True)

    df["ever_married_bin"] = (df["ever_married"] == "Yes").astype(int)
    df["smokes_bin"] = (df["smoking_status"] == "smokes").astype(int)
    df["formerly_smoked_bin"] = (df["smoking_status"] == "formerly smoked").astype(int)
    df["is_self_employed"] = (df["work_type"] == "Self-employed").astype(int)
    df["is_female"] = (df["gender"] == "Female").astype(int)
    df["is_rural"] = (df["Residence_type"] == "Rural").astype(int)
    high_gluc = np.maximum(0.0, (df["avg_glucose_level"] - 140.0) / 60.0)
    df["vascular_metabolic"] = (df["hypertension"] + 1.2 * df["heart_disease"]) * (1.0 + high_gluc)
    df["young_high_risk"] = (
        (df["age"] < 65)
        & (((df["hypertension"] == 1) & (df["avg_glucose_level"] > 140)) | ((df["heart_disease"] == 1) & (df["smokes_bin"] == 1)))
    ).astype(int)

    X = df[FEAT_COLS].values
    y = df["stroke"].values
    meta = df[["gender", "Residence_type"]]

    X_tr, X_te, y_tr, y_te, m_tr, m_te = train_test_split(
        X, y, meta, test_size=0.20, stratify=y, random_state=2026
    )

    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_te_s = scaler.transform(X_te)

    # 1. Baseline model (unweighted, global threshold 0.50)
    baseline = LogisticRegression(max_iter=1000, random_state=42).fit(X_tr_s, y_tr)

    # 2. Champion model: Cost-Sensitive In-processing (w = 0.35 * IR) + Cohort Threshold Calibration (tau = 0.54)
    pos_w = (y_tr == 0).sum() / max((y_tr == 1).sum(), 1)
    sw = np.where(y_tr == 1, pos_w * 0.35, 1.0)
    champion = LogisticRegression(max_iter=1000, random_state=42).fit(X_tr_s, y_tr, sample_weight=sw)

    p_tr_c = champion.predict_proba(X_tr_s)[:, 1]
    target_tpr = 0.54
    g_tau = float(np.quantile(np.sort(p_tr_c[y_tr == 1]), 1.0 - target_tpr))
    cohort_taus = {}
    for g in ["Female", "Male"]:
        for r in ["Rural", "Urban"]:
            mask = ((m_tr["gender"] == g) & (m_tr["Residence_type"] == r) & (y_tr == 1)).values
            cohort_taus[(g, r)] = round(
                0.7 * float(np.quantile(np.sort(p_tr_c[mask]), 1.0 - target_tpr)) + 0.3 * g_tau, 4
            )

    # Evaluate test set metrics for UI summary
    p_te_c = champion.predict_proba(X_te_s)[:, 1]
    preds_c = np.array([
        1 if p_te_c[i] >= cohort_taus[(m_te.iloc[i]["gender"], m_te.iloc[i]["Residence_type"])] else 0
        for i in range(len(y_te))
    ])
    tn, fp, fn, tp = confusion_matrix(y_te, preds_c).ravel()

    def gap_and_di(col, u, p):
        mu, mp = (m_te[col] == u).values, (m_te[col] == p).values
        dtpr = abs(recall_score(y_te[mp], preds_c[mp], zero_division=0) - recall_score(y_te[mu], preds_c[mu], zero_division=0))
        sru, srp = preds_c[mu].mean(), preds_c[mp].mean()
        di = min(sru, srp) / max(sru, srp) if max(sru, srp) > 0 else 1.0
        return round(dtpr * 100, 1), round(di, 2)

    g_dtpr, g_di = gap_and_di("gender", "Female", "Male")
    r_dtpr, r_di = gap_and_di("Residence_type", "Rural", "Urban")

    summary = {
        "n_total": int(len(df)),
        "n_test": int(len(y_te)),
        "accuracy": round(accuracy_score(y_te, preds_c) * 100, 1),
        "recall": round(recall_score(y_te, preds_c) * 100, 1),
        "f1": round(f1_score(y_te, preds_c) * 100, 1),
        "roc_auc": round(roc_auc_score(y_te, p_te_c) * 100, 1),
        "tp": int(tp), "fn": int(fn), "fp": int(fp), "tn": int(tn),
        "gender_dtpr": g_dtpr, "gender_di": g_di,
        "residence_dtpr": r_dtpr, "residence_di": r_di,
    }
    return scaler, baseline, champion, cohort_taus, summary


SCALER, BASELINE, CHAMPION, COHORT_TAUS, METRICS_SUMMARY = train_models()

HTML_PAGE = """<!DOCTYPE html>
<html lang="he" dir="rtl">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>EquiStroke AI — מערכת תומכת החלטה לחיזוי סיכון לשבץ</title>
<style>
  :root {
    --navy: #0f172a;
    --teal: #0d7377;
    --teal-lt: #14b8a6;
    --bg: #f1f5f9;
    --card: #ffffff;
    --border: #e2e8f0;
    --muted: #64748b;
    --red: #dc2626;
    --red-bg: #fef2f2;
    --green: #059669;
    --green-bg: #ecfdf5;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Arial, sans-serif;
    background: var(--bg);
    color: var(--navy);
    line-height: 1.5;
  }
  header {
    background: var(--navy);
    color: #fff;
    padding: 18px 28px;
    border-bottom: 4px solid var(--teal-lt);
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 12px;
  }
  header h1 { margin: 0; font-size: 1.35rem; letter-spacing: -0.01em; }
  header .sub { font-size: 0.85rem; color: #94a3b8; margin-top: 2px; }
  .badge-pill {
    background: rgba(20, 184, 166, 0.16);
    border: 1px solid rgba(20, 184, 166, 0.5);
    color: #5eead4;
    padding: 5px 12px;
    border-radius: 999px;
    font-size: 0.8rem;
    font-weight: 600;
  }
  main {
    max-width: 1120px;
    margin: 24px auto;
    padding: 0 18px 40px;
  }
  .metrics-bar {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
    gap: 10px;
    margin-bottom: 20px;
  }
  .metric-box {
    background: var(--card);
    border: 1px solid var(--border);
    border-top: 3px solid var(--teal);
    border-radius: 10px;
    padding: 10px 14px;
    text-align: center;
  }
  .metric-box .val { font-size: 1.2rem; font-weight: 700; color: var(--navy); }
  .metric-box .lbl { font-size: 0.78rem; color: var(--muted); }
  .layout {
    display: grid;
    grid-template-columns: 1.05fr 1fr;
    gap: 20px;
    align-items: start;
  }
  @media (max-width: 860px) { .layout { grid-template-columns: 1fr; } }
  .card {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 20px 22px;
    box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05);
  }
  .card h2 { margin: 0 0 12px; font-size: 1.08rem; color: var(--navy); }
  .presets {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    margin-bottom: 16px;
  }
  .preset-btn {
    background: #f8fafc;
    border: 1px solid #cbd5e1;
    border-radius: 8px;
    padding: 6px 11px;
    font-size: 0.8rem;
    cursor: pointer;
    color: var(--navy);
    transition: all 0.15s;
  }
  .preset-btn:hover { border-color: var(--teal); background: #f0fdfa; }
  .form-grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 12px;
  }
  label { display: block; font-size: 0.82rem; font-weight: 600; color: #334155; margin-bottom: 4px; }
  input, select {
    width: 100%;
    padding: 8px 10px;
    border: 1px solid #cbd5e1;
    border-radius: 8px;
    font-size: 0.9rem;
    background: #fff;
  }
  input:focus, select:focus { outline: none; border-color: var(--teal); }
  .submit-btn {
    width: 100%;
    margin-top: 16px;
    padding: 11px;
    background: var(--teal);
    color: #fff;
    border: none;
    border-radius: 9px;
    font-size: 0.98rem;
    font-weight: 700;
    cursor: pointer;
  }
  .submit-btn:hover { background: #0a5c5f; }
  .result-grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 12px;
    margin-bottom: 16px;
  }
  .res-box {
    border-radius: 10px;
    padding: 14px;
    border: 1px solid var(--border);
  }
  .res-box.high { background: var(--red-bg); border-color: #fca5a5; }
  .res-box.low { background: var(--green-bg); border-color: #6ee7b7; }
  .res-box .title { font-size: 0.8rem; font-weight: 700; color: var(--muted); }
  .res-box .prob { font-size: 1.7rem; font-weight: 800; margin: 4px 0; }
  .res-box.high .prob { color: var(--red); }
  .res-box.low .prob { color: var(--green); }
  .res-box .status { font-size: 0.86rem; font-weight: 700; }
  .res-box .tau { font-size: 0.76rem; color: var(--muted); margin-top: 4px; }
  .shap-row {
    display: grid;
    grid-template-columns: 145px 1fr 56px;
    align-items: center;
    gap: 8px;
    margin-bottom: 7px;
    font-size: 0.82rem;
  }
  .bar-track { background: #f1f5f9; height: 10px; border-radius: 6px; overflow: hidden; }
  .bar-fill { height: 100%; border-radius: 6px; }
  .bar-pos { background: var(--red); }
  .bar-neg { background: var(--teal); }
  .disclaimer {
    margin-top: 18px;
    font-size: 0.78rem;
    color: var(--muted);
    background: #fffbeb;
    border: 1px solid #fde68a;
    border-radius: 8px;
    padding: 10px 12px;
  }
</style>
</head>
<body>
<header>
  <div>
    <h1>EquiStroke AI — מערכת תומכת החלטה להערכת סיכון לשבץ מוחי</h1>
    <div class="sub">מודל משולב הוגן (Cost-Sensitive 0.35×IR + כיול ספי קוהורט τ=54%) · מאומן בזמן אמת על מאגר Kaggle (N=5,109)</div>
  </div>
  <div class="badge-pill">Malek Abu Shah &amp; Abed Abo Asba</div>
</header>

<main>
  <div class="metrics-bar" id="metricsBar"></div>

  <div class="layout">
    <section class="card">
      <h2>הזנת נתוני מטופל</h2>
      <div class="presets">
        <button type="button" class="preset-btn" onclick="loadPreset('p27169')">מקרה מבחן #27169 (שבץ מאומת)</button>
        <button type="button" class="preset-btn" onclick="loadPreset('high')">מקרה בסיכון גבוה (גבר 74)</button>
        <button type="button" class="preset-btn" onclick="loadPreset('low')">מקרה בסיכון נמוך (אישה 32)</button>
      </div>

      <form id="patientForm">
        <div class="form-grid">
          <div>
            <label for="age">גיל (שנים)</label>
            <input type="number" id="age" min="1" max="105" step="0.5" value="66" required />
          </div>
          <div>
            <label for="gender">מגדר</label>
            <select id="gender">
              <option value="Female" selected>אישה (Female)</option>
              <option value="Male">גבר (Male)</option>
            </select>
          </div>
          <div>
            <label for="Residence_type">אזור מגורים</label>
            <select id="Residence_type">
              <option value="Rural" selected>כפרי (Rural)</option>
              <option value="Urban">עירוני (Urban)</option>
            </select>
          </div>
          <div>
            <label for="hypertension">יתר לחץ דם</label>
            <select id="hypertension">
              <option value="1" selected>כן (1)</option>
              <option value="0">לא (0)</option>
            </select>
          </div>
          <div>
            <label for="heart_disease">מחלת לב</label>
            <select id="heart_disease">
              <option value="0" selected>לא (0)</option>
              <option value="1">כן (1)</option>
            </select>
          </div>
          <div>
            <label for="avg_glucose_level">רמת גלוקוז ממוצעת (mg/dL)</label>
            <input type="number" id="avg_glucose_level" min="40" max="350" step="0.1" value="116.5" required />
          </div>
          <div>
            <label for="bmi">מדד BMI</label>
            <input type="number" id="bmi" min="12" max="70" step="0.1" value="31.1" required />
          </div>
          <div>
            <label for="ever_married">נשוי/אה בעבר?</label>
            <select id="ever_married">
              <option value="Yes" selected>כן</option>
              <option value="No">לא</option>
            </select>
          </div>
          <div>
            <label for="work_type">סוג תעסוקה</label>
            <select id="work_type">
              <option value="Govt_job" selected>מגזר ציבורי</option>
              <option value="Private">מגזר פרטי</option>
              <option value="Self-employed">עצמאי/ת</option>
              <option value="children">ילד/סטודנט</option>
            </select>
          </div>
          <div>
            <label for="smoking_status">סטטוס עישון</label>
            <select id="smoking_status">
              <option value="formerly smoked" selected>עישון בעבר</option>
              <option value="never smoked">מעולם לא עישן/ה</option>
              <option value="smokes">מעשן/ת פעיל/ה</option>
              <option value="Unknown">לא ידוע</option>
            </select>
          </div>
        </div>
        <button type="submit" class="submit-btn">חשב הערכת סיכון + הסבר SHAP</button>
      </form>
    </section>

    <section class="card">
      <h2>תוצאת החיזוי והשוואה למודל הבסיס</h2>
      <div class="result-grid" id="resultGrid"></div>

      <h2 style="margin-top: 8px;">שקיפות החלטה — תרומת מאפיינים (Linear SHAP)</h2>
      <div id="shapContainer"></div>

      <div class="disclaimer">
        <strong>הבהרה קלינית (Human-in-the-Loop):</strong> מערכת זו היא כלי תומך החלטה אקדמי בלבד ואינה מהווה אבחון רפואי או תחליף לשיקול דעת של רופא מוסמך.
      </div>
    </section>
  </div>
</main>

<script>
const PRESETS = {
  p27169: { age: 66, gender: 'Female', Residence_type: 'Rural', hypertension: 1, heart_disease: 0, avg_glucose_level: 116.55, bmi: 31.1, ever_married: 'Yes', work_type: 'Govt_job', smoking_status: 'formerly smoked' },
  high:   { age: 74, gender: 'Male', Residence_type: 'Urban', hypertension: 1, heart_disease: 1, avg_glucose_level: 215.0, bmi: 33.4, ever_married: 'Yes', work_type: 'Private', smoking_status: 'smokes' },
  low:    { age: 32, gender: 'Female', Residence_type: 'Urban', hypertension: 0, heart_disease: 0, avg_glucose_level: 86.2, bmi: 22.4, ever_married: 'No', work_type: 'Private', smoking_status: 'never smoked' },
};

function loadPreset(key) {
  const p = PRESETS[key];
  Object.keys(p).forEach(k => { document.getElementById(k).value = p[k]; });
  runPrediction();
}

async function loadMetrics() {
  const res = await fetch('/api/metrics');
  const m = await res.json();
  document.getElementById('metricsBar').innerHTML = `
    <div class="metric-box"><div class="val">${m.accuracy}%</div><div class="lbl">Accuracy (יעד ≥ 85%)</div></div>
    <div class="metric-box"><div class="val">${m.recall}%</div><div class="lbl">Recall / TPR (יעד ≥ 50%)</div></div>
    <div class="metric-box"><div class="val">${m.gender_dtpr}% / ${m.residence_dtpr}%</div><div class="lbl">ΔTPR מגדר / מגורים (≤ 8%)</div></div>
    <div class="metric-box"><div class="val">${m.gender_di} / ${m.residence_di}</div><div class="lbl">Disparate Impact (≥ 0.80)</div></div>
    <div class="metric-box"><div class="val">${m.roc_auc}%</div><div class="lbl">ROC-AUC (Test N=${m.n_test})</div></div>
  `;
}

async function runPrediction() {
  const payload = {
    age: Number(document.getElementById('age').value),
    gender: document.getElementById('gender').value,
    Residence_type: document.getElementById('Residence_type').value,
    hypertension: Number(document.getElementById('hypertension').value),
    heart_disease: Number(document.getElementById('heart_disease').value),
    avg_glucose_level: Number(document.getElementById('avg_glucose_level').value),
    bmi: Number(document.getElementById('bmi').value),
    ever_married: document.getElementById('ever_married').value,
    work_type: document.getElementById('work_type').value,
    smoking_status: document.getElementById('smoking_status').value,
  };
  const res = await fetch('/api/predict', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  const data = await res.json();

  const cCls = data.champion.predicted_stroke ? 'high' : 'low';
  const bCls = data.baseline.predicted_stroke ? 'high' : 'low';
  document.getElementById('resultGrid').innerHTML = `
    <div class="res-box ${cCls}">
      <div class="title">המודל המנצח (EquiStroke AI)</div>
      <div class="prob">${data.champion.probability_pct}%</div>
      <div class="status">${data.champion.predicted_stroke ? '⚠ סיכון גבוה — מומלץ בירור מונע' : '✓ סיכון נמוך'}</div>
      <div class="tau">סף קוהורט מכויל (${data.cohort_label}): ${data.champion.threshold_pct}%</div>
    </div>
    <div class="res-box ${bCls}">
      <div class="title">מודל בסיס (Baseline)</div>
      <div class="prob">${data.baseline.probability_pct}%</div>
      <div class="status">${data.baseline.predicted_stroke ? '⚠ סיכון גבוה' : 'ללא התראת סיכון'}</div>
      <div class="tau">סף גלובלי קבוע: 50.0%</div>
    </div>
  `;

  const maxAbs = Math.max(...data.shap.map(s => Math.abs(s.value)), 0.1);
  document.getElementById('shapContainer').innerHTML = data.shap.slice(0, 7).map(s => {
    const pct = Math.min(100, Math.round((Math.abs(s.value) / maxAbs) * 100));
    const cls = s.value >= 0 ? 'bar-pos' : 'bar-neg';
    const sign = s.value >= 0 ? '+' : '';
    return `
      <div class="shap-row">
        <div>${s.label}</div>
        <div class="bar-track"><div class="bar-fill ${cls}" style="width:${pct}%"></div></div>
        <div style="text-align:left;font-weight:700;direction:ltr">${sign}${s.value.toFixed(3)}</div>
      </div>
    `;
  }).join('');
}

document.getElementById('patientForm').addEventListener('submit', e => {
  e.preventDefault();
  runPrediction();
});

loadMetrics();
runPrediction();
</script>
</body>
</html>
"""


class Handler(BaseHTTPRequestHandler):
    def _send_json(self, obj, status=200):
        raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        if self.path == "/" or self.path.startswith("/?"):
            raw = HTML_PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
        elif self.path == "/api/metrics":
            self._send_json(METRICS_SUMMARY)
        else:
            self.send_error(404)

    def do_POST(self):
        if self.path != "/api/predict":
            self.send_error(404)
            return
        length = int(self.headers.get("Content-Length", 0))
        payload = json.loads(self.rfile.read(length).decode("utf-8"))

        vec = build_feature_row(payload).reshape(1, -1)
        vec_s = SCALER.transform(vec)

        p_base = float(BASELINE.predict_proba(vec_s)[0, 1])
        p_champ = float(CHAMPION.predict_proba(vec_s)[0, 1])
        tau = COHORT_TAUS[(payload["gender"], payload["Residence_type"])]

        contribs = CHAMPION.coef_[0] * vec_s[0]
        shap_list = sorted(
            [{"feature": f, "label": FEAT_LABELS_HE[f], "value": round(float(c), 4)} for f, c in zip(FEAT_COLS, contribs)],
            key=lambda x: abs(x["value"]),
            reverse=True,
        )

        g_he = "נשים" if payload["gender"] == "Female" else "גברים"
        r_he = "כפרי" if payload["Residence_type"] == "Rural" else "עירוני"

        self._send_json({
            "cohort_label": f"{g_he} · {r_he}",
            "baseline": {
                "probability_pct": round(p_base * 100, 1),
                "threshold_pct": 50.0,
                "predicted_stroke": p_base >= 0.50,
            },
            "champion": {
                "probability_pct": round(p_champ * 100, 1),
                "threshold_pct": round(tau * 100, 2),
                "predicted_stroke": p_champ >= tau,
            },
            "shap": shap_list,
        })

    def log_message(self, format, *args):
        return  # keep terminal output clean


if __name__ == "__main__":
    print(f"EquiStroke AI ready (N={METRICS_SUMMARY['n_total']}, Test Acc={METRICS_SUMMARY['accuracy']}%, Recall={METRICS_SUMMARY['recall']}%)")
    print(f"Open in browser: http://localhost:{PORT}")
    HTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
