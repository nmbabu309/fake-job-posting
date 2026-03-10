"""
Fake Internship Poster Detector — Flask REST API
"""

import os
import uuid
import tempfile
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS

from model.analyzer import analyze
from model.image_analyzer import analyze_image

# Path to the React build output
REACT_BUILD = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    '..', 'react  creathon', 'dist'
)

app = Flask(__name__, static_folder=REACT_BUILD, static_url_path='/')
CORS(app)

UPLOAD_FOLDER = tempfile.gettempdir()
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'webp', 'bmp', 'gif'}

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

# ─────────────────────────────────────────────────────────────────────────────
# ROUTES
# ─────────────────────────────────────────────────────────────────────────────

@app.route('/api/health')
def health():
    return jsonify({"status": "ok", "service": "Fake Internship Poster Detector API", "version": "1.0"})

# Serve React app — catch-all for frontend routes
@app.route('/', defaults={'path': ''})
@app.route('/<path:path>')
def serve_react(path):
    dist = REACT_BUILD
    if path and os.path.exists(os.path.join(dist, path)):
        return send_from_directory(dist, path)
    return send_from_directory(dist, 'index.html')

@app.route('/api/analyze', methods=['POST'])
def analyze_text():
    data = request.get_json(force=True, silent=True)
    if not data or 'text' not in data:
        return jsonify({"error": "Missing 'text' field in request body"}), 400

    text = data['text']
    if not text or not text.strip():
        return jsonify({"error": "Text cannot be empty"}), 400

    if len(text) > 15000:
        return jsonify({"error": "Text too long (max 15,000 characters)"}), 400

    result = analyze(text)
    return jsonify(result)

@app.route('/api/analyze-image', methods=['POST'])
def analyze_image_route():
    if 'image' not in request.files:
        return jsonify({"error": "No image file provided. Use multipart field name 'image'"}), 400

    file = request.files['image']
    if file.filename == '':
        return jsonify({"error": "No file selected"}), 400

    if not allowed_file(file.filename):
        return jsonify({"error": f"File type not allowed. Supported: {', '.join(ALLOWED_EXTENSIONS)}"}), 400

    # Save to temp file
    ext = file.filename.rsplit('.', 1)[1].lower()
    tmp_path = os.path.join(UPLOAD_FOLDER, f"poster_{uuid.uuid4().hex}.{ext}")

    try:
        file.save(tmp_path)
        img_result = analyze_image(tmp_path)

        # If OCR succeeded and extracted enough text, analyze it
        extracted = img_result.get("extracted_text", "").strip()
        analysis = None

        if img_result["ocr_available"] and extracted and len(extracted.split()) >= 5:
            analysis = analyze(extracted)
        elif not img_result["ocr_available"]:
            analysis = None  # Frontend will show OCR not available message

        return jsonify({
            "image_info": img_result.get("image_info", {}),
            "image_quality": img_result.get("image_quality", {}),
            "ocr_available": img_result["ocr_available"],
            "ocr_error": img_result.get("ocr_error"),
            "extracted_text": extracted,
            "analysis": analysis
        })
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

@app.route('/api/sample', methods=['GET'])
def get_samples():
    """Return sample fake and real internship texts for demo."""
    return jsonify({
        "fake": (
            "🔥 URGENT HIRING! Earn ₹50,000/month working from home! NO EXPERIENCE NEEDED!! "
            "Limited seats available — only 5 left! Pay ₹499 registration fee to confirm your slot. "
            "WhatsApp NOW: +91-9876543210. Guaranteed job after internship! "
            "100% job placement assured. Any graduate can apply. No interview needed. APPLY TODAY!!!"
        ),
        "real": (
            "Infosys Limited is hiring Software Development Interns for Summer 2024. "
            "Location: Bangalore, Karnataka (On-site). Duration: 3 months (May–July 2024). "
            "Stipend: ₹15,000/month. Requirements: Pursuing B.Tech/BE in Computer Science or IT, "
            "minimum CGPA of 7.0, knowledge of Java or Python programming. "
            "Responsibilities include assisting senior developers, writing unit tests, and participating in code reviews. "
            "Apply via careers.infosys.com by April 15, 2024. No fees required. "
            "Shortlisted candidates will be contacted for a technical interview."
        )
    })

# ─────────────────────────────────────────────────────────────────────────────
# RUN
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    print("\n" + "=" * 55)
    print("  Fake Internship Poster Detector — API Server")
    print("=" * 55)
    print("  Backend + Frontend at: http://127.0.0.1:5000")
    print("  (Run 'npm run build' in react  creathon first)")
    print("=" * 55 + "\n")
    app.run(debug=True, host='0.0.0.0', port=5000)
