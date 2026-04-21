import os
import tempfile
import numpy as np
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS

app = Flask(__name__, static_folder='static')
CORS(app)

# Key names mapping
KEY_NAMES = ['C', 'C#', 'D', 'Eb', 'E', 'F', 'F#', 'G', 'Ab', 'A', 'Bb', 'B']

# Camelot wheel mapping
CAMELOT = {
    'C Major': '8B', 'G Major': '9B', 'D Major': '10B', 'A Major': '11B',
    'E Major': '12B', 'B Major': '1B', 'F# Major': '2B', 'C# Major': '3B',
    'Ab Major': '4B', 'Eb Major': '5B', 'Bb Major': '6B', 'F Major': '7B',
    'A Minor': '8A', 'E Minor': '9A', 'B Minor': '10A', 'F# Minor': '11A',
    'C# Minor': '12A', 'Ab Minor': '1A', 'Eb Minor': '2A', 'Bb Minor': '3A',
    'F Minor': '4A', 'C Minor': '5A', 'G Minor': '6A', 'D Minor': '7A'
}

def detect_key(y, sr):
    import librosa
    # Compute chromagram using CQT (more musically accurate)
    chroma = librosa.feature.chroma_cqt(y=y, sr=sr, bins_per_octave=36)
    # Use median across time for robustness
    chroma_mean = np.median(chroma, axis=1)
    # Normalize
    if chroma_mean.max() > 0:
        chroma_mean = chroma_mean / chroma_mean.max()

    # Krumhansl-Schmuckler key profiles
    maj_profile = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
    min_profile = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])

    # Normalize profiles
    maj_profile = (maj_profile - maj_profile.mean()) / maj_profile.std()
    min_profile = (min_profile - min_profile.mean()) / min_profile.std()
    chroma_norm = (chroma_mean - chroma_mean.mean()) / (chroma_mean.std() + 1e-8)

    best_score = -np.inf
    best_key = 'C Major'

    for k in range(12):
        maj_corr = np.dot(chroma_norm, np.roll(maj_profile, k))
        min_corr = np.dot(chroma_norm, np.roll(min_profile, k))
        if maj_corr > best_score:
            best_score = maj_corr
            best_key = KEY_NAMES[k] + ' Major'
        if min_corr > best_score:
            best_score = min_corr
            best_key = KEY_NAMES[k] + ' Minor'

    return best_key

def detect_bpm(y, sr):
    import librosa
    # Use librosa's beat tracker — industry standard
    tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
    # Handle both scalar and array returns across librosa versions
    if hasattr(tempo, '__len__'):
        bpm = float(np.asarray(tempo).flat[0])
    else:
        bpm = float(tempo)
    # Normalize to 60-200 range
    while bpm < 60:
        bpm *= 2
    while bpm > 200:
        bpm /= 2
    return round(bpm)

@app.route('/')
def index():
    return send_from_directory('static', 'index.html')

@app.route('/analyze', methods=['POST'])
def analyze():
    import librosa
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400

    f = request.files['file']
    suffix = os.path.splitext(f.filename)[1] or '.mp3'

    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        f.save(tmp.name)
        tmp_path = tmp.name

    try:
        # Load audio — mono, standard sample rate
        y, sr = librosa.load(tmp_path, sr=22050, mono=True, duration=300)

        bpm = detect_bpm(y, sr)
        key = detect_key(y, sr)
        duration = librosa.get_duration(y=y, sr=sr)
        camelot = CAMELOT.get(key, '--')

        return jsonify({
            'bpm': bpm,
            'key': key,
            'camelot': camelot,
            'duration': round(duration, 1)
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500
    finally:
        try:
            os.unlink(tmp_path)
        except:
            pass

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=8080, debug=False)
