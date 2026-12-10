const form = document.getElementById('predictionForm');
const resultBox = document.getElementById('resultBox');
const submitBtn = document.getElementById('submitBtn');

const API_BASE_URL = 'https://mental-health-risk-prediction-an5w.onrender.com';

form.addEventListener('submit', async (e) => {
  e.preventDefault();

  submitBtn.disabled = true;
  submitBtn.textContent = 'Predicting...';
  resultBox.className = 'result-box';
  resultBox.innerHTML = '';

  const payload = {
    Age: parseInt(document.getElementById('Age').value, 10),
    Gender: document.getElementById('Gender').value,
    Country: document.getElementById('Country').value.trim(),
    Academic_Level: document.getElementById('Academic_Level').value,
    Most_Used_Platform: document.getElementById('Most_Used_Platform').value,
    Purpose_Of_Use: document.getElementById('Purpose_Of_Use').value,
    Avg_Daily_Usage_Hours: parseFloat(document.getElementById('Avg_Daily_Usage_Hours').value),
    Daily_Unlocks: parseInt(document.getElementById('Daily_Unlocks').value, 10),
    Study_Hours: parseFloat(document.getElementById('Study_Hours').value),
    Physical_Activity_Hours: parseFloat(document.getElementById('Physical_Activity_Hours').value),
    Sleep_Hours_Per_Night: parseFloat(document.getElementById('Sleep_Hours_Per_Night').value),
    Stress_Level: document.getElementById('Stress_Level').value
  };

  try {
    const response = await fetch(`${API_BASE_URL}/predict`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload)
    });

    const data = await response.json();

    if (!response.ok) {
      const errorDetail = data.detail ? JSON.stringify(data.detail) : 'Prediction failed.';
      throw new Error(errorDetail);
    }

    const statusLower = (data.status || 'moderate').toLowerCase();
    resultBox.className = `result-box ${statusLower}`;
    resultBox.innerHTML = `
      <div>Predicted Mental Health Score</div>
      <div class="score-value">${data.predicted_mental_health_score}</div>
      <span class="status-badge">${data.status}</span>
    `;
  } catch (error) {
    resultBox.className = 'result-box weak';
    resultBox.innerHTML = `
      <strong>Error connecting to API:</strong><br/>
      ${error.message}<br/>
      <small>Render service wake-up ya network check karein (${API_BASE_URL})</small>
    `;
  } finally {
    submitBtn.disabled = false;
    submitBtn.textContent = 'Predict Mental Health Score';
  }
});