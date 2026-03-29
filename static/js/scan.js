// static/js/scan.js
document.addEventListener('DOMContentLoaded', function(){
  const uploadForm = document.getElementById('uploadForm');
  const btnUpload = document.getElementById('btnUpload');
  const btnClear = document.getElementById('btnClear');
  const progress = document.getElementById('progress');
  const resultBox = document.getElementById('resultBox');

  uploadForm.addEventListener('submit', async function(e){
    e.preventDefault();
    resultBox.textContent = '';
    progress.textContent = 'Uploading...';
    const fileInput = document.getElementById('videoFile');
    if(!fileInput.files || fileInput.files.length === 0){
      progress.textContent = 'No file selected.';
      return;
    }
    const formData = new FormData();
    formData.append('video', fileInput.files[0]);
    formData.append('frame_skip', document.getElementById('frameSkip').value || 5);
    formData.append('alert_threshold', document.getElementById('alertThreshold').value || 0.8);

    btnUpload.disabled = true;
    try {
      const resp = await fetch('/upload_scan', { method: 'POST', body: formData });
      if(!resp.ok){
        const txt = await resp.text();
        progress.textContent = 'Scan failed: ' + resp.status + ' ' + resp.statusText;
        resultBox.textContent = txt;
        btnUpload.disabled = false;
        return;
      }
      progress.textContent = 'Processing...';
      const j = await resp.json();
      if(!j.ok){
        progress.textContent = 'Scan returned error';
        resultBox.textContent = JSON.stringify(j, null, 2);
      } else {
        progress.textContent = `Scanned: ${j.result.frames_scanned} frames, detections: ${j.result.detections_count}`;
        // pretty print detections
        if(j.result.detections && j.result.detections.length){
          let out = [];
          j.result.detections.forEach(function(d,i){
            out.push(`${i+1}. ${d.label} @ ${new Date(d.timestamp).toLocaleString()} — ${(d.confidence*100).toFixed(1)}%`);
            out.push(`   image: ${d.image_path}`);
          });
          resultBox.textContent = out.join('\n');
        } else {
          resultBox.textContent = 'No detections';
        }
      }
    } catch(err){
      progress.textContent = 'Upload error';
      resultBox.textContent = String(err);
    } finally {
      btnUpload.disabled = false;
    }
  });

  btnClear.addEventListener('click', function(){
    document.getElementById('videoFile').value = '';
    document.getElementById('frameSkip').value = 5;
    resultBox.textContent = '—';
    progress.textContent = 'No scan yet.';
  });
});