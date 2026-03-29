# model_utils.py
import numpy as np
import cv2
from tensorflow.keras.models import load_model

# If your saved model is a classifier (outputs probabilities/logits) we use them directly.
# If your saved model is an autoencoder (outputs a reconstruction) or a scalar
# reconstruction error, we convert that into a 0..1 anomaly probability using a
# simple mapping that you can tune via RECON_SENSITIVITY.

RECON_SENSITIVITY = 50.0   # higher -> small reconstruction errors map to higher anomaly probs
# If you trained an AE with normalized pixel ranges 0..1, RECON_SENSITIVITY ~ 50 is reasonable.
# If errors are very small, reduce (e.g., 20). If too sensitive, increase.

def load_vgg_model(model_path):
    """
    Load model with compile=False (more robust across TF/Keras versions).
    """
    model = load_model(model_path, compile=False)
    return model

def prepare_raw_image_for_reconstruction(frame, target_size=(224,224)):
    """
    Return:
      - img_uint8: resized RGB image in uint8 [0..255] (shape H,W,3)
      - img_norm01: float32 [0..1] normalized (shape 1,H,W,3) for autoencoders expecting 0..1 inputs
      - img_vgg: float32 preprocessed for VGG if used as classifier (shape 1,H,W,3)
    """
    img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    img_resized = cv2.resize(img, target_size)
    img_uint8 = img_resized.copy()
    img_norm01 = img_resized.astype(np.float32) / 255.0
    # VGG preprocess is optional for classifier models trained with VGG preprocessing
    from tensorflow.keras.applications.vgg16 import preprocess_input as vgg_preprocess
    img_vgg = vgg_preprocess(img_resized.astype(np.float32))
    # expand dims for batch
    return img_uint8, np.expand_dims(img_norm01, axis=0), np.expand_dims(img_vgg, axis=0)

def _softmax(x):
    x = np.asarray(x, dtype=np.float64)
    x = x - np.max(x)
    exp = np.exp(x)
    s = exp / (np.sum(exp) + 1e-12)
    return s

def _prob_from_logits_or_probs(raw):
    """
    Given a numeric vector-like raw output from model, return a normalized probability vector.
    """
    raw = np.asarray(raw).astype(np.float64).squeeze()
    # scalar -> treat as sigmoid prob (binary)
    if raw.shape == () or raw.shape == ():
        val = float(raw)
        # clamp (if it's a reconstruction error rather than prob we won't reach here in many cases)
        if 0.0 <= val <= 1.0:
            return np.array([1.0 - val, val], dtype=np.float32)
        else:
            # if scalar >1 it may be reconstruction loss; caller should handle as "score"
            return None

    # vector: if elements sum to ~1 -> treat as probs
    s = raw
    s_sum = float(np.sum(s))
    if np.all(np.isfinite(s)) and (0.999 <= s_sum <= 1.001) and np.all(s >= 0):
        return s.astype(np.float32)
    # otherwise apply softmax
    return _softmax(s).astype(np.float32)

def _map_reconstruction_error_to_prob(error_value, sensitivity=RECON_SENSITIVITY):
    """
    Map a positive reconstruction error (MSE or similar) to 0..1 probability.
    We use: prob = 1 - exp(-error * sensitivity)
    - error_value should be >=0
    - sensitivity controls steepness
    """
    try:
        e = float(error_value)
        if e <= 0:
            return 0.0
        prob = 1.0 - np.exp(-e * sensitivity)
        # clamp
        return float(max(0.0, min(1.0, prob)))
    except Exception:
        return 0.0

def predict_frame(model, frame, class_names, target_size=(224,224), debug=False):
    """
    Returns a probability vector of length len(class_names).
    Handles:
      - classifier outputs (probabilities or logits) -> normalized to probs
      - model returns reconstructed image -> compute MSE vs input and map to anomaly prob
      - model returns scalar (reconstruction error) -> map to anomaly prob
    Notes:
      - For the reconstruction case we compare against img_norm01 (0..1).
      - RECON_SENSITIVITY may require tuning for your trained AE.
    """
    # Prepare images
    img_uint8, img_norm01, img_vgg = prepare_raw_image_for_reconstruction(frame, target_size=target_size)

    # Try classifier-style input first (VGG preprocessing) because many classification models expect it
    try:
        raw = model.predict(img_vgg, verbose=0)
    except Exception:
        # Fallback: try using normalized 0..1 input (autoencoder common)
        try:
            raw = model.predict(img_norm01, verbose=0)
        except Exception:
            # one more fallback: try raw uint8 scaled to 0..1
            raw = model.predict(np.expand_dims(img_uint8.astype(np.float32)/255.0, axis=0), verbose=0)

    # raw may be batch shaped, squeeze it
    raw = np.squeeze(raw)

    # 1) If raw is numeric vector/logits/probabilities -> try to convert
    probs = _prob_from_logits_or_probs(raw)
    if probs is not None:
        if debug:
            print("predict_frame: classifier-like raw -> probs:", probs)
        # If probs size differs from class_names, try to expand/rescale (best-effort)
        if probs.shape[0] != len(class_names):
            # common scenario: model outputs single value (handled above) or binary and class order mismatch.
            # We'll create a new vector with anomaly probability placed in index 1 if binary else map to uniform.
            if probs.shape[0] == 2 and len(class_names) == 2:
                return probs.astype(np.float32)
            else:
                # expand or shrink conservatively: put first N into slots and fill rest uniformly
                new = np.ones(len(class_names), dtype=np.float32) * (1.0 / len(class_names))
                limit = min(len(probs), len(new))
                new[:limit] = probs[:limit]
                new = new / (np.sum(new) + 1e-12)
                return new.astype(np.float32)
        return probs.astype(np.float32)

    # 2) If raw is an image-like reconstruction (same H,W,3), compute MSE vs img_norm01
    if isinstance(raw, np.ndarray) and raw.ndim >= 3:
        # raw shape may be (H,W,3) or (1,H,W,3)
        if raw.ndim == 4 and raw.shape[0] == 1:
            rec = raw[0]
        else:
            rec = raw
        # Attempt to bring rec into 0..1 range if needed
        rec = rec.astype(np.float32)
        # detect range: if max <= 1.1, assume 0..1; if max > 1.1 and <=255, scale to 0..1
        rmax = float(np.max(np.abs(rec)))
        if rmax > 1.1 and rmax <= 255.0:
            rec = rec / 255.0
        elif rmax > 1.1:
            # unknown range; try to normalize by max
            rec = rec / (rmax + 1e-12)
        # compute per-pixel MSE between rec and img_norm01[0]
        try:
            mse = float(np.mean((rec - img_norm01[0]) ** 2))
        except Exception:
            mse = float(np.mean((rec - (img_norm01[0].astype(np.float32))) ** 2))
        anomaly_prob = _map_reconstruction_error_to_prob(mse)
        if debug:
            print("predict_frame: reconstruction MSE=", mse, " -> prob=", anomaly_prob)
        # build probability vector with anomaly at index inferred below by caller (we return anomaly prob and vector)
        probs_vec = np.zeros(len(class_names), dtype=np.float32)
        # place probability into index that matches 'anomaly' if present, else into last index
        lower_names = [c.lower() for c in class_names]
        if 'anomaly' in lower_names:
            idx = lower_names.index('anomaly')
        else:
            # fall back to second index if binary else last
            idx = 1 if len(class_names) >= 2 else 0
        probs_vec[idx] = anomaly_prob
        # distribute remaining mass to other classes proportionally (uniform)
        remaining = 1.0 - anomaly_prob
        if len(class_names) > 1:
            for i in range(len(class_names)):
                if i != idx:
                    probs_vec[i] = remaining / (len(class_names) - 1)
        else:
            # single class
            probs_vec[0] = 1.0 - anomaly_prob
        return probs_vec.astype(np.float32)

    # 3) If raw is scalar but wasn't 0..1 (likely it's a reconstruction error), map it
    try:
        scalar = float(np.squeeze(raw))
        # map with sensitivity
        anomaly_prob = _map_reconstruction_error_to_prob(scalar)
        if debug:
            print("predict_frame: scalar raw -> mapped anomaly_prob=", anomaly_prob)
        probs_vec = np.zeros(len(class_names), dtype=np.float32)
        lower_names = [c.lower() for c in class_names]
        if 'anomaly' in lower_names:
            idx = lower_names.index('anomaly')
        else:
            idx = 1 if len(class_names) >= 2 else 0
        probs_vec[idx] = anomaly_prob
        remaining = 1.0 - anomaly_prob
        if len(class_names) > 1:
            for i in range(len(class_names)):
                if i != idx:
                    probs_vec[i] = remaining / (len(class_names) - 1)
        else:
            probs_vec[0] = 1.0 - anomaly_prob
        return probs_vec.astype(np.float32)
    except Exception:
        pass

    # last resort: return uniform
    return (np.ones(len(class_names), dtype=np.float32) / float(len(class_names)))