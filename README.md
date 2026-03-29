Put train_VGG16.h5 in the project root (same folder as app.py), or change MODEL_PATH in app.py.

Edit model_utils.CLASS_NAMES or the CLASS_NAMES variable in app.py to match your model's output order (very important).

Create a virtualenv and install requirements:

python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt

Run:

python app.py

Open http://localhost:5000 in your browser.

To use laptop cam: select "Internal / USB Device" and device index 0.

To use external USB camera: set device index 1 (or check OS device manager for index).

To use IP camera: select "IP Camera" and paste the RTSP/HTTP URL.

Production tips:

Use gunicorn -w 4 app:app behind an Nginx reverse proxy for production.

For GPU inference, install TensorFlow GPU and ensure CUDA/cuDNN are configured.

For higher throughput, batch predictions or run inference in a separate worker thread/queue and use frame sampling."# Computer-Vision-Based-Intelligent-Crowd-Anomaly-Detection-System" 
