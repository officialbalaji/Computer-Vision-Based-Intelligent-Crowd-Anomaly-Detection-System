// static/js/main.js
document.addEventListener('DOMContentLoaded', function(){
  const btnStart = document.getElementById('btnStart');
  const btnStop = document.getElementById('btnStop');
  const sourceType = document.getElementById('sourceType');
  const deviceConfig = document.getElementById('deviceConfig');
  const ipConfig = document.getElementById('ipConfig');
  const deviceIndex = document.getElementById('deviceIndex');
  const deviceIndex2 = document.getElementById('deviceIndex2');
  const ipUrl = document.getElementById('ipUrl');
  const frameWidth = document.getElementById('frameWidth');
  const frameHeight = document.getElementById('frameHeight');
  const streamEl = document.getElementById('stream');
  const topLabel = document.getElementById('topLabel');
  const snapBtn = document.getElementById('snapshotBtn');

  const alertBanner = document.getElementById('alertBanner');
  const alertLabel = document.getElementById('alertLabel');
  const alertDetails = document.getElementById('alertDetails');
  const dismissAlert = document.getElementById('dismissAlert');

  const thresholdRange = document.getElementById('thresholdRange');
  const thresholdNumber = document.getElementById('thresholdNumber');

  let audioCtx = null;
  let chart = null;
  let pollInterval = null;

  sourceType.addEventListener('change', ()=>{
    if(sourceType.value === 'ip'){
      deviceConfig.style.display = 'none';
      ipConfig.style.display = 'block';
    } else {
      deviceConfig.style.display = 'block';
      ipConfig.style.display = 'none';
    }
  });

  btnStart.addEventListener('click', async ()=>{
    const payload = {
      source_type: sourceType.value,
      device_index: parseInt(deviceIndex.value || deviceIndex2.value || 0),
      ip_url: ipUrl.value || '',
      width: parseInt(frameWidth.value)||640,
      height: parseInt(frameHeight.value)||480
    };
    await fetch('/start', {
      method:'POST',
      headers: {'Content-Type':'application/json'},
      body: JSON.stringify(payload)
    });
    streamEl.src = '/video_feed';
    startPollingPredictions();
  });

  btnStop.addEventListener('click', async ()=>{
    await fetch('/stop', {method:'POST'});
    streamEl.src = '';
    stopPollingPredictions();
  });

  function initChart(labels){
    const ctx = document.getElementById('probChart').getContext('2d');
    if(chart) chart.destroy();
    chart = new Chart(ctx, {
      type: 'bar',
      data: {
        labels: labels,
        datasets: [{
          label: 'Confidence',
          data: labels.map(()=>0),
          backgroundColor: labels.map((l,i)=> l.toLowerCase().includes('anomal') ? 'rgba(239,68,68,0.75)' : 'rgba(34,197,94,0.7)'),
        }]
      },
      options: {
        animation: {duration: 200},
        scales: { y: {beginAtZero:true, max:1, ticks: { stepSize: 0.2 } } },
        plugins: { legend: {display:false} },
      }
    });
  }

  initChart(classNames);

  function startPollingPredictions(){
    if(pollInterval) return;
    pollInterval = setInterval(async ()=>{
      try {
        const res = await fetch('/latest_prediction');
        const j = await res.json();
        if(j && j.confidences){
          updateChart(j.class_names, j.confidences);
          if(j.latest){
            topLabel.textContent = `${j.latest.label} — ${(j.latest.confidence*100).toFixed(1)}%`;
            if(String(j.latest.label).toLowerCase().includes('anomal') && j.latest.confidence >= parseFloat(thresholdNumber.value)){
              topLabel.style.color = '#ffd7d7';
            } else {
              topLabel.style.color = '#d9fdd8';
            }
          }
          if(j.latest_alert){
            showAlertBanner(j.latest_alert);
          }
        }
      } catch(e){}
    }, 600);
  }
  function stopPollingPredictions(){
    if(pollInterval) clearInterval(pollInterval);
    pollInterval = null;
  }

  function updateChart(labels, confidences){
    if(!chart) initChart(labels);
    chart.data.labels = labels;
    chart.data.datasets[0].data = confidences;
    chart.update();
  }

  snapBtn.addEventListener('click', ()=>{
    const canvas = document.createElement('canvas');
    canvas.width = streamEl.naturalWidth || 1280;
    canvas.height = streamEl.naturalHeight || 720;
    const ctx = canvas.getContext('2d');
    try {
      ctx.drawImage(streamEl, 0, 0, canvas.width, canvas.height);
    } catch(e){
      alert("Snapshot failed: stream not available");
      return;
    }
    const dataUrl = canvas.toDataURL('image/png');
    const a = document.createElement('a');
    a.href = dataUrl;
    a.download = `jarvis_snapshot_${Date.now()}.png`;
    a.click();
  });

  function showAlertBanner(alert){
    alertBanner.style.display = 'block';
    alertLabel.textContent = `ALERT: ${alert.label}`;
    alertDetails.textContent = `${new Date(alert.timestamp).toLocaleString()} — ${(alert.confidence*100).toFixed(1)}%`;
    playTone();
  }
  dismissAlert.addEventListener('click', ()=>{ alertBanner.style.display = 'none'; });

  function playTone(){
    try {
      if(!audioCtx) audioCtx = new (window.AudioContext || window.webkitAudioContext)();
      const o = audioCtx.createOscillator();
      const g = audioCtx.createGain();
      o.type = 'sine';
      o.frequency.setValueAtTime(880, audioCtx.currentTime);
      g.gain.setValueAtTime(0.0001, audioCtx.currentTime);
      g.gain.exponentialRampToValueAtTime(0.2, audioCtx.currentTime + 0.02);
      o.connect(g);
      g.connect(audioCtx.destination);
      o.start();
      setTimeout(()=> {
        g.gain.exponentialRampToValueAtTime(0.0001, audioCtx.currentTime + 0.02);
        try { o.stop(); } catch(e){}
      }, 450);
    } catch (e) { console.warn("Audio tone failed:", e); }
  }

  // Threshold controls: link range + number, and POST to server
  function setThresholdOnServer(value){
    fetch('/set_threshold', {
      method: 'POST',
      headers: {'Content-Type':'application/json'},
      body: JSON.stringify({threshold: value})
    }).then(r=>r.json()).then(j=>{
      if(!j.ok) console.warn('set_threshold failed', j);
    }).catch(e=>console.warn(e));
  }

  thresholdRange.addEventListener('input', (e)=>{
    const v = parseFloat(e.target.value);
    thresholdNumber.value = v.toFixed(2);
  });
  thresholdRange.addEventListener('change', (e)=>{
    const v = parseFloat(e.target.value);
    setThresholdOnServer(v);
  });
  thresholdNumber.addEventListener('change', (e)=>{
    let v = parseFloat(e.target.value);
    if(isNaN(v)) v = 0.5;
    v = Math.max(0, Math.min(1, v));
    thresholdNumber.value = v.toFixed(2);
    thresholdRange.value = v;
    setThresholdOnServer(v);
  });

});