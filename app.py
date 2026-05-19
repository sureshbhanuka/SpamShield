
from flask import Flask, request, jsonify, render_template_string
import pickle
import os

app = Flask(__name__)

app.config['JSON_SORT_KEYS'] = False

MODEL_PATH      = "random_forest_model.pkl"
VECTORIZER_PATH = "tfidf_vectorizer.pkl"

def load_model():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Model file '{MODEL_PATH}' not found.\n"
            "Run python 3_random_forest.py first to train and save the model."
        )
    if not os.path.exists(VECTORIZER_PATH):
        raise FileNotFoundError(
            f"Vectorizer file '{VECTORIZER_PATH}' not found.\n"
            "Run python 3_random_forest.py first."
        )
    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)
    with open(VECTORIZER_PATH, "rb") as f:
        vectorizer = pickle.load(f)
    return model, vectorizer

model, vectorizer = load_model()
print("  Model loaded successfully.")


HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>SpamShield — AI Spam Detector</title>
<link href="https://fonts.googleapis.com/css2?family=Syne:wght@400;500;700&family=DM+Mono:wght@400;500&display=swap" rel="stylesheet">
<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/@tabler/icons-webfont@latest/tabler-icons.min.css">
<style>
  :root {
    --bg: #0a0a0f;
    --surface: #13131a;
    --surface2: #1a1a24;
    --border: rgba(255,255,255,0.08);
    --accent: #534AB7;
    --danger: #E24B4A;
    --safe: #639922;
    --safe-light: #C0DD97;
    --text: #e8e8f0;
    --muted: #6b6b80;
    --syne: 'Syne', sans-serif;
    --mono: 'DM Mono', monospace;
  }

  * { margin: 0; padding: 0; box-sizing: border-box; }

  body {
    background: var(--bg);
    color: var(--text);
    font-family: var(--syne);
    min-height: 100vh;
    display: flex;
    flex-direction: column;
    align-items: center;
    padding: 40px 20px 60px;
  }

  body::before {
    content: '';
    position: fixed;
    inset: 0;
    background-image:
      linear-gradient(rgba(83,74,183,0.04) 1px, transparent 1px),
      linear-gradient(90deg, rgba(83,74,183,0.04) 1px, transparent 1px);
    background-size: 40px 40px;
    pointer-events: none;
    z-index: 0;
  }

  .container {
    width: 100%;
    max-width: 900px;
    position: relative;
    z-index: 1;
  }

  /* ── Header ── */
  header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding-bottom: 20px;
    border-bottom: 0.5px solid var(--border);
    margin-bottom: 28px;
  }

  .logo {
    display: flex;
    align-items: center;
    gap: 10px;
    font-size: 17px;
    font-weight: 700;
    letter-spacing: -0.3px;
  }

  .logo-icon {
    width: 34px; height: 34px;
    background: var(--accent);
    border-radius: 8px;
    display: flex; align-items: center; justify-content: center;
    color: #fff;
    font-size: 17px;
  }

  .live-badge {
    font-family: var(--mono);
    font-size: 11px;
    padding: 4px 10px;
    border-radius: 20px;
    background: rgba(99,153,34,0.15);
    color: var(--safe-light);
    border: 0.5px solid rgba(99,153,34,0.35);
    display: flex;
    align-items: center;
    gap: 5px;
  }

  .live-dot {
    width: 6px; height: 6px;
    border-radius: 50%;
    background: var(--safe-light);
    animation: pulse 1.8s ease-in-out infinite;
  }

  @keyframes pulse { 0%,100%{opacity:1} 50%{opacity:0.3} }

  /* ── Session Stats ── */
  .stats-row {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 10px;
    margin-bottom: 22px;
  }

  .stat-card {
    background: var(--surface);
    border: 0.5px solid var(--border);
    border-radius: 10px;
    padding: 14px 18px;
  }

  .stat-label {
    font-family: var(--mono);
    font-size: 10px;
    color: var(--muted);
    text-transform: uppercase;
    letter-spacing: 0.1em;
    margin-bottom: 6px;
  }

  .stat-val {
    font-size: 26px;
    font-weight: 700;
    letter-spacing: -1px;
    line-height: 1;
  }

  /* ── Main grid ── */
  .main-grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 14px;
    align-items: start;
  }

  /* ── Panel ── */
  .panel {
    background: var(--surface);
    border: 0.5px solid var(--border);
    border-radius: 12px;
    overflow: hidden;
  }

  .panel-head {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 14px 18px;
    border-bottom: 0.5px solid var(--border);
  }

  .panel-title {
    font-family: var(--mono);
    font-size: 11px;
    color: var(--muted);
    text-transform: uppercase;
    letter-spacing: 0.1em;
  }

  /* ── Input area ── */
  .input-area { padding: 16px 18px; }

  .field-row {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 12px;
    margin-bottom: 12px;
  }

  .field-group label {
    font-family: var(--mono);
    font-size: 10px;
    color: var(--muted);
    text-transform: uppercase;
    letter-spacing: 0.1em;
    display: block;
    margin-bottom: 6px;
  }

  input[type="text"], textarea {
    width: 100%;
    background: var(--bg);
    border: 0.5px solid var(--border);
    border-radius: 8px;
    padding: 10px 13px;
    color: var(--text);
    font-family: var(--mono);
    font-size: 13px;
    outline: none;
    transition: border-color 0.2s;
  }

  input[type="text"]:focus,
  textarea:focus { border-color: var(--accent); }

  input[type="text"]::placeholder,
  textarea::placeholder { color: var(--muted); opacity: 0.5; }

  textarea {
    resize: none;
    min-height: 140px;
    line-height: 1.6;
  }

  .btn-analyze {
    width: 100%;
    margin-top: 12px;
    padding: 13px;
    background: var(--accent);
    color: #fff;
    font-family: var(--mono);
    font-size: 12px;
    font-weight: 500;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    border: none;
    border-radius: 8px;
    cursor: pointer;
    display: flex;
    align-items: center;
    justify-content: center;
    gap: 8px;
    transition: opacity 0.2s, transform 0.1s;
  }

  .btn-analyze:hover  { opacity: 0.88; }
  .btn-analyze:active { transform: scale(0.99); }
  .btn-analyze:disabled { opacity: 0.35; cursor: not-allowed; }

  .spinning { animation: spin 0.75s linear infinite; display: inline-block; }
  @keyframes spin { to { transform: rotate(360deg); } }

  /* ── Result Panel ── */
  .result-idle {
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    padding: 52px 24px;
    gap: 12px;
    color: var(--muted);
    font-family: var(--mono);
    font-size: 12px;
    text-align: center;
    min-height: 360px;
  }

  .result-idle i { font-size: 34px; opacity: 0.25; display: block; margin-bottom: 4px; }

  .result-content {
    display: none;
    padding: 20px 20px 24px;
    animation: fadeIn 0.35s ease;
  }

  @keyframes fadeIn {
    from { opacity:0; transform: translateY(6px); }
    to   { opacity:1; transform: none; }
  }

  /* Big verdict hero */
  .verdict-hero {
    border-radius: 10px;
    padding: 26px 20px 22px;
    text-align: center;
    margin-bottom: 20px;
    border: 0.5px solid transparent;
  }

  .verdict-hero.spam {
    background: rgba(226,75,74,0.08);
    border-color: rgba(226,75,74,0.28);
  }

  .verdict-hero.ham {
    background: rgba(99,153,34,0.08);
    border-color: rgba(99,153,34,0.28);
  }

  .verdict-emoji { font-size: 44px; line-height: 1; margin-bottom: 10px; }

  .verdict-title {
    font-size: 22px;
    font-weight: 700;
    letter-spacing: -0.5px;
    margin-bottom: 5px;
  }

  .verdict-hero.spam .verdict-title { color: #F09595; }
  .verdict-hero.ham  .verdict-title { color: var(--safe-light); }

  .verdict-conf {
    font-family: var(--mono);
    font-size: 12px;
    color: var(--muted);
  }

  .divider {
    height: 0.5px;
    background: var(--border);
    margin-bottom: 18px;
  }

  .section-label {
    font-family: var(--mono);
    font-size: 10px;
    color: var(--muted);
    text-transform: uppercase;
    letter-spacing: 0.1em;
    margin-bottom: 10px;
  }

  /* Confidence bars */
  .score-row {
    display: flex;
    align-items: center;
    gap: 10px;
    margin-bottom: 9px;
  }

  .score-label {
    font-family: var(--mono);
    font-size: 11px;
    color: var(--muted);
    width: 78px;
    flex-shrink: 0;
  }

  .score-track {
    flex: 1;
    height: 5px;
    background: var(--surface2);
    border-radius: 99px;
    overflow: hidden;
    border: 0.5px solid var(--border);
  }

  .score-fill {
    height: 100%;
    border-radius: 99px;
    transition: width 0.65s cubic-bezier(.4,0,.2,1);
  }

  .score-num {
    font-family: var(--mono);
    font-size: 11px;
    font-weight: 500;
    width: 36px;
    text-align: right;
    color: var(--text);
  }

  /* Info cells */
  .info-grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 8px;
    margin-top: 16px;
  }

  .info-cell {
    background: var(--surface2);
    border-radius: 8px;
    padding: 10px 12px;
    border: 0.5px solid var(--border);
  }

  .info-cell-label {
    font-family: var(--mono);
    font-size: 10px;
    color: var(--muted);
    text-transform: uppercase;
    letter-spacing: 0.08em;
    margin-bottom: 4px;
  }

  .info-cell-val {
    font-family: var(--mono);
    font-size: 12px;
    color: var(--text);
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
  }

  /* Advisory */
  .advisory {
    margin-top: 14px;
    padding: 12px 14px;
    border-radius: 8px;
    font-size: 12px;
    line-height: 1.6;
    font-family: var(--mono);
    border: 0.5px solid transparent;
  }

  .advisory.spam {
    background: rgba(226,75,74,0.07);
    border-color: rgba(226,75,74,0.2);
    color: #F09595;
  }

  .advisory.ham {
    background: rgba(99,153,34,0.07);
    border-color: rgba(99,153,34,0.2);
    color: var(--safe-light);
  }

  .advisory i { margin-right: 6px; vertical-align: -2px; }

  footer {
    text-align: center;
    font-family: var(--mono);
    font-size: 11px;
    color: var(--muted);
    margin-top: 28px;
    letter-spacing: 0.05em;
  }
</style>
</head>
<body>
<div class="container">

  <header>
    <div class="logo">
      <div class="logo-icon"><i class="ti ti-shield-check"></i></div>
      SpamShield
    </div>
    <div class="live-badge">
      <div class="live-dot"></div>
      Random Forest · Active
    </div>
  </header>

  <!-- Session stats -->
  <div class="stats-row">
    <div class="stat-card">
      <div class="stat-label">Analyzed</div>
      <div class="stat-val" id="s-total">0</div>
    </div>
    <div class="stat-card">
      <div class="stat-label">Spam caught</div>
      <div class="stat-val" id="s-spam" style="color:#E24B4A;">0</div>
    </div>
    <div class="stat-card">
      <div class="stat-label">Clean</div>
      <div class="stat-val" id="s-ham" style="color:#C0DD97;">0</div>
    </div>
  </div>

  <!-- Main layout -->
  <div class="main-grid">

    <!-- LEFT: Input -->
    <div class="panel">
      <div class="panel-head">
        <span class="panel-title">Email Input</span>
        <span style="font-family:var(--mono);font-size:11px;color:var(--muted);">Ctrl+Enter to analyse</span>
      </div>
      <div class="input-area">
        <div class="field-row">
          <div class="field-group">
            <label>From (sender)</label>
            <input type="text" id="sender" placeholder="sender@example.com">
          </div>
          <div class="field-group">
            <label>Subject</label>
            <input type="text" id="subject" placeholder="Email subject line">
          </div>
        </div>
        <div class="field-group">
          <label>Message body</label>
          <textarea id="message" placeholder="Paste the email body here..."></textarea>
        </div>
        <button class="btn-analyze" id="analyzeBtn" onclick="predict()">
          <i class="ti ti-scan" id="btn-icon"></i>
          <span id="btn-text">Analyse Email</span>
        </button>
      </div>
    </div>

    <!-- RIGHT: Detection Result -->
    <div class="panel">
      <div class="panel-head">
        <span class="panel-title">Detection Result</span>
        <span id="result-tag" style="font-family:var(--mono);font-size:11px;color:var(--muted);">—</span>
      </div>

      <!-- Idle state -->
      <div class="result-idle" id="resultIdle">
        <i class="ti ti-mail-search"></i>
        Submit an email on the left<br>to see the detection result here.
      </div>

      <!-- Result (shown after prediction) -->
      <div class="result-content" id="resultContent">

        <div class="verdict-hero" id="verdictHero">
          <div class="verdict-emoji" id="verdictEmoji">—</div>
          <div class="verdict-title" id="verdictTitle">—</div>
          <div class="verdict-conf"  id="verdictConf"></div>
        </div>

        <div class="divider"></div>

        <div class="section-label">Model confidence</div>
        <div class="score-row">
          <span class="score-label">Spam</span>
          <div class="score-track"><div class="score-fill" id="bar-spam" style="width:0%;background:#E24B4A;"></div></div>
          <span class="score-num" id="num-spam">0%</span>
        </div>
        <div class="score-row">
          <span class="score-label">Legitimate</span>
          <div class="score-track"><div class="score-fill" id="bar-legit" style="width:0%;background:#639922;"></div></div>
          <span class="score-num" id="num-legit">0%</span>
        </div>

        <div class="info-grid">
          <div class="info-cell">
            <div class="info-cell-label">Sender</div>
            <div class="info-cell-val" id="disp-sender">—</div>
          </div>
          <div class="info-cell">
            <div class="info-cell-label">Subject</div>
            <div class="info-cell-val" id="disp-subject">—</div>
          </div>
        </div>

        <div class="advisory" id="advisory"></div>

      </div>
    </div>

  </div><!-- /main-grid -->

  <footer>SpamShield · Random Forest Model · TF-IDF · Enron Dataset</footer>
</div>

<script>
const sessionStats = { total: 0, spam: 0, ham: 0 };

async function predict() {
  const sender  = document.getElementById('sender').value.trim();
  const subject = document.getElementById('subject').value.trim();
  const message = document.getElementById('message').value.trim();

  if (!message && !subject) {
    alert('Please enter a subject or message to analyse.');
    return;
  }

  const btn  = document.getElementById('analyzeBtn');
  const icon = document.getElementById('btn-icon');
  btn.disabled = true;
  document.getElementById('btn-text').textContent = 'Scanning…';
  icon.className = 'ti ti-loader spinning';

  try {
    const res  = await fetch('/predict', {
      method:  'POST',
      headers: { 'Content-Type': 'application/json' },
      body:    JSON.stringify({ subject, message })
    });
    const data = await res.json();
    if (data.error) throw new Error(data.error);
    applyResult(data, sender, subject);
  } catch (e) {
    showError();
  } finally {
    btn.disabled = false;
    document.getElementById('btn-text').textContent = 'Analyse Email';
    icon.className = 'ti ti-scan';
  }
}

function applyResult(data, sender, subject) {
  const isSpam   = data.prediction === 'SPAM';
  const conf     = parseFloat(data.confidence);
  const cls      = isSpam ? 'spam' : 'ham';
  const spamPct  = isSpam ? conf : +(100 - conf).toFixed(1);
  const legitPct = isSpam ? +(100 - conf).toFixed(1) : conf;

  // Swap idle → result
  document.getElementById('resultIdle').style.display    = 'none';
  document.getElementById('resultContent').style.display = 'block';

  // Header tag
  const tag = document.getElementById('result-tag');
  tag.textContent = isSpam ? 'SPAM' : 'HAM';
  tag.style.color = isSpam ? '#F09595' : '#C0DD97';

  // Hero
  document.getElementById('verdictHero').className       = 'verdict-hero ' + cls;
  document.getElementById('verdictEmoji').textContent    = isSpam ? '🚨' : '✅';
  document.getElementById('verdictTitle').textContent    = isSpam ? 'Spam Detected' : 'Legitimate Email';
  document.getElementById('verdictConf').textContent     = conf + '% model confidence';

  // Bars
  setTimeout(() => {
    document.getElementById('bar-spam').style.width  = spamPct  + '%';
    document.getElementById('num-spam').textContent  = spamPct  + '%';
    document.getElementById('bar-legit').style.width = legitPct + '%';
    document.getElementById('num-legit').textContent = legitPct + '%';
  }, 60);

  // Info cells
  document.getElementById('disp-sender').textContent  = sender  || '(not provided)';
  document.getElementById('disp-subject').textContent = subject || '(not provided)';

  // Advisory
  const adv = document.getElementById('advisory');
  adv.className = 'advisory ' + cls;
  adv.innerHTML = isSpam
    ? '<i class="ti ti-alert-triangle"></i>Exercise caution — do not click links or share personal information from this email.'
    : '<i class="ti ti-circle-check"></i>No significant spam signals detected. This email appears to be legitimate.';

  // Stats
  sessionStats.total++;
  sessionStats[cls]++;
  document.getElementById('s-total').textContent = sessionStats.total;
  document.getElementById('s-spam').textContent  = sessionStats.spam;
  document.getElementById('s-ham').textContent   = sessionStats.ham;
}

function showError() {
  document.getElementById('resultIdle').style.display    = 'none';
  document.getElementById('resultContent').style.display = 'block';
  document.getElementById('verdictHero').className       = 'verdict-hero spam';
  document.getElementById('verdictEmoji').textContent    = '⚠️';
  document.getElementById('verdictTitle').textContent    = 'Connection Error';
  document.getElementById('verdictConf').textContent     = 'Could not reach server. Is app.py running?';
  document.getElementById('advisory').className          = '';
  document.getElementById('advisory').innerHTML          = '';
  document.getElementById('result-tag').textContent      = 'Error';
  document.getElementById('result-tag').style.color      = '#F09595';
}

document.addEventListener('keydown', e => {
  if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') predict();
});
</script>
</body>
</html>
"""


@app.route("/")
def index():
    return render_template_string(HTML)


@app.route("/predict", methods=["POST"])
def predict():
    data    = request.get_json()
    subject = data.get("subject", "")
    message = data.get("message", "")

    combined = f"{subject} {message}".strip()

    if not combined:
        return jsonify({"error": "No text provided"}), 400

    features   = vectorizer.transform([combined])
    prediction = model.predict(features)[0]
    confidence = round(model.predict_proba(features).max() * 100, 1)

    return jsonify({
        "prediction": "SPAM" if prediction == 1 else "HAM",
        "confidence": confidence
    })




if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)