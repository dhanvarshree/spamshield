const emailInput = document.getElementById('emailInput');
const classifyBtn = document.getElementById('classifyBtn');
const resultBox = document.getElementById('resultBox');
const sampleSpamBtn = document.getElementById('sampleSpamBtn');
const sampleHamBtn = document.getElementById('sampleHamBtn');

const SPAM_SAMPLE = "CONGRATULATIONS!!! You have been selected to receive a FREE iPhone 16! Click here to claim now: http://claim-prize-now.win Don't miss this once in a lifetime opportunity!";
const HAM_SAMPLE = "Hi Team, just wanted to follow up on our meeting yesterday regarding the product launch timeline. Could you please send me the report before end of day tomorrow? Thanks again for your time.";

sampleSpamBtn.addEventListener('click', () => {
  emailInput.value = SPAM_SAMPLE;
});

sampleHamBtn.addEventListener('click', () => {
  emailInput.value = HAM_SAMPLE;
});

function setLoading() {
  resultBox.className = 'result-box';
  resultBox.innerHTML = '<span class="result-placeholder">Analyzing…</span>';
}

function showResult(data) {
  resultBox.className = 'result-box ' + (data.is_spam ? 'spam' : 'ham');
  const icon = data.is_spam ? '⚠️' : '✅';
  const label = data.is_spam ? 'SPAM' : 'NOT SPAM';
  const conf = data.confidence !== null && data.confidence !== undefined
    ? `Confidence: ${data.confidence}%`
    : '';
  resultBox.innerHTML = `
    <div class="result-icon">${icon}</div>
    <div class="result-label">${label}</div>
    <div class="result-confidence">${conf}</div>
  `;
}

function showError(msg) {
  resultBox.className = 'result-box';
  resultBox.innerHTML = `<span class="result-placeholder">${msg}</span>`;
}

async function classifyEmail() {
  const text = emailInput.value.trim();
  if (!text) {
    showError('Please paste some email text first.');
    return;
  }

  setLoading();

  try {
    const res = await fetch('/predict', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ email_text: text })
    });
    const data = await res.json();

    if (!res.ok) {
      showError(data.error || 'Something went wrong.');
      return;
    }

    showResult(data);
  } catch (err) {
    showError('Could not reach the server. Is app.py running?');
  }
}

classifyBtn.addEventListener('click', classifyEmail);

emailInput.addEventListener('keydown', (e) => {
  if (e.key === 'Enter' && (e.metaKey || e.ctrlKey)) {
    classifyEmail();
  }
});
