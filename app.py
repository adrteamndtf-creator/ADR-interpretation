import os
import json
import uuid
import datetime
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from werkzeug.utils import secure_filename
import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from ultralytics import YOLO
from PIL import Image
import concurrent.futures
import torch

app = Flask(__name__)
CORS(app)

# Configuration
BASE_DIR = os.path.dirname(os.path.abspath(__name__))
UPLOAD_MODELS_FOLDER = os.path.join(BASE_DIR, 'uploads', 'models')
OUTPUTS_FOLDER = os.path.join(BASE_DIR, 'outputs')
DATA_FOLDER = os.path.join(BASE_DIR, 'data')
FM_MODEL_PASSWORD = "vssc@2024"

# Create necessary directories
os.makedirs(UPLOAD_MODELS_FOLDER, exist_ok=True)
os.makedirs(OUTPUTS_FOLDER, exist_ok=True)
os.makedirs(DATA_FOLDER, exist_ok=True)

# Initialize JSON files
FM_REQUESTS_FILE = os.path.join(DATA_FOLDER, 'fm_requests.json')
GM_REQUESTS_FILE = os.path.join(DATA_FOLDER, 'gm_requests.json')
DGM_REQUESTS_FILE = os.path.join(DATA_FOLDER, 'dgm_requests.json')
FM_NOTIFICATIONS_FILE = os.path.join(DATA_FOLDER, 'fm_notifications.json')
DGM_NOTIFICATIONS_FILE = os.path.join(DATA_FOLDER, 'dgm_notifications.json')
INTERPRETER_NOTIFICATIONS_FILE = os.path.join(DATA_FOLDER, 'interpreter_notifications.json')

for file_path in [FM_REQUESTS_FILE, GM_REQUESTS_FILE, DGM_REQUESTS_FILE, FM_NOTIFICATIONS_FILE, DGM_NOTIFICATIONS_FILE, INTERPRETER_NOTIFICATIONS_FILE]:
    if not os.path.exists(file_path):
        with open(file_path, 'w') as f:
            json.dump([], f)

def read_json(file_path):
    with open(file_path, 'r') as f:
        return json.load(f)

def write_json(file_path, data):
    with open(file_path, 'w') as f:
        json.dump(data, f, indent=4)

# YOLO Colors
COLORS = [(0,1,0),(1,1,0),(1,0,0),(1,0,1),(0,1,1),(0.5,0.6,0),(0,0.5,0.5),(0,0,1),(0,0.8,0.3)]

# Model Cache
model_cache = {}

def annotate_image(image_path, model, output_id):
    image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    
    # Requirement 2C & 2D: Resize for inference, half precision if GPU
    use_half = torch.cuda.is_available()
    
    # We pass imgsz=640 so YOLO internally resizes longest side to 640 for inference
    # and automatically scales bounding boxes back to original image size
    results = model(image_path, imgsz=640, half=use_half)
    
    class_names = model.names
    
    fig, ax = plt.subplots(figsize=(10,10), dpi=100)
    ax.imshow(image, cmap='gray')
    ax.axis('off')
    
    g = []
    legend_patches = []
    detections = []
    
    if results and results[0].boxes:
        for box, cls, score in zip(results[0].boxes.xyxy, results[0].boxes.cls, results[0].boxes.conf):
            box = box.cpu().numpy()
            labelx = int(cls.cpu().numpy())
            probability = float(score.cpu().numpy())
            g.append(labelx)
            x1, y1, x2, y2 = box[:4]
            color = COLORS[labelx % len(COLORS)]
            
            # Store detection info
            detections.append({
                "class": class_names[labelx],
                "confidence": probability,
                "box": [float(x1), float(y1), float(x2), float(y2)],
                "color": f"rgb({int(color[0]*255)},{int(color[1]*255)},{int(color[2]*255)})"
            })

            rect = Rectangle((x1,y1), x2-x1, y2-y1, linewidth=0.5, edgecolor=color, facecolor='none')
            ax.add_patch(rect)
            ax.text(x1, y1-10, f'{probability*100:.0f}%', color=color, fontsize=10, bbox=dict(facecolor=color,alpha=0))
    
    # Legend drawing removed as requested by user
    
    plt.title(os.path.basename(image_path))
    
    # Save annotated image to file
    annotated_filename = f"{output_id}_annotated.png"
    annotated_path = os.path.join(OUTPUTS_FOLDER, annotated_filename)
    plt.savefig(annotated_path, bbox_inches='tight', pad_inches=0)
    plt.close()
    
    return annotated_filename, detections

def create_combined_image(original_path, annotated_path, output_id):
    img1 = Image.open(original_path).convert("RGB").resize((550, 500))
    img2 = Image.open(annotated_path).convert("RGB").resize((550, 500))
    
    combined = Image.new("RGB", (550*2 + 20, 500), "black")
    combined.paste(img1, (0, 0))
    combined.paste(img2, (570, 0))
    
    # Draw white separator
    from PIL import ImageDraw
    draw = ImageDraw.Draw(combined)
    draw.line([(560, 0), (560, 500)], fill="white", width=2)
    
    combined_filename = f"{output_id}_combined.png"
    combined_path = os.path.join(OUTPUTS_FOLDER, combined_filename)
    combined.save(combined_path)
    
    return combined_filename

def process_single_image(file_data, file_name, model):
    try:
        output_id = str(uuid.uuid4())
        original_filename = f"{output_id}_original.png"
        original_path = os.path.join(OUTPUTS_FOLDER, original_filename)
        
        with open(original_path, 'wb') as f:
            f.write(file_data)
        
        annotated_filename, detections = annotate_image(original_path, model, output_id)
        annotated_path = os.path.join(OUTPUTS_FOLDER, annotated_filename)
        
        combined_filename = create_combined_image(original_path, annotated_path, output_id)
        
        return {
            "filename": file_name,
            "original_url": f"/outputs/{original_filename}",
            "annotated_url": f"/outputs/{annotated_filename}",
            "combined_url": f"/outputs/{combined_filename}",
            "detections": detections
        }
    except Exception as e:
        return {
            "filename": file_name,
            "error": str(e)
        }

@app.route('/api/upload-model', methods=['POST'])
def upload_model():
    if 'file' not in request.files:
        return jsonify({"success": False, "error": "No file part"}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({"success": False, "error": "No selected file"}), 400
    
    if file and file.filename.endswith('.pt'):
        filename = secure_filename(file.filename)
        file.save(os.path.join(UPLOAD_MODELS_FOLDER, filename))
        return jsonify({"success": True, "model_id": filename})
    
    return jsonify({"success": False, "error": "Invalid file type. Only .pt allowed."}), 400

@app.route('/api/fm/models/upload', methods=['POST'])
def fm_upload_model():
    password = request.form.get("password")
    if password != FM_MODEL_PASSWORD:
        return jsonify({"success": False, "error": "Incorrect password. Upload not allowed."}), 403

    if 'file' not in request.files:
        return jsonify({"success": False, "error": "No file part"}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({"success": False, "error": "No selected file"}), 400
    
    if file and file.filename.endswith('.pt'):
        filename = secure_filename(file.filename)
        file.save(os.path.join(UPLOAD_MODELS_FOLDER, filename))
        return jsonify({"success": True, "model_id": filename})
    
    return jsonify({"success": False, "error": "Invalid file type. Only .pt allowed."}), 400

@app.route('/api/fm/models/list', methods=['GET'])
def fm_list_models():
    models = []
    for f in os.listdir(UPLOAD_MODELS_FOLDER):
        if f.endswith('.pt'):
            models.append({"model_id": f, "filename": f})
    return jsonify({"success": True, "models": models})

@app.route('/api/fm/models/delete', methods=['POST'])
def fm_delete_model():
    data = request.json
    password = data.get("password")
    if password != FM_MODEL_PASSWORD:
        return jsonify({"success": False, "error": "Incorrect password. Deletion not allowed."}), 403

    model_id = data.get("model_id")
    if not model_id:
        return jsonify({"success": False, "error": "No model_id provided"}), 400
        
    model_path = os.path.join(UPLOAD_MODELS_FOLDER, model_id)
    if os.path.exists(model_path):
        os.remove(model_path)
        # Clear cache if deleted
        if model_id in model_cache:
            del model_cache[model_id]
        return jsonify({"success": True})
        
    return jsonify({"success": False, "error": "Model not found"}), 404

@app.route('/api/interpret', methods=['POST'])
def interpret():
    model_id = request.form.get('model_id')
    if not model_id:
        return jsonify({"success": False, "error": "model_id is required"}), 400
        
    model_path = os.path.join(UPLOAD_MODELS_FOLDER, model_id)
    if not os.path.exists(model_path):
        return jsonify({"success": False, "error": "Model not found"}), 404

    # Requirement 2A: Model Caching and Requirement 2D: CUDA
    if model_id not in model_cache:
        try:
            model = YOLO(model_path)
            if torch.cuda.is_available():
                model.to('cuda')
            model_cache[model_id] = model
        except Exception as e:
            return jsonify({"success": False, "error": f"Failed to load YOLO model: {str(e)}"}), 500

    model = model_cache[model_id]

    if 'images' not in request.files:
        return jsonify({"success": False, "error": "No images provided"}), 400
        
    files = request.files.getlist('images')
    results = []

    # Prepare files in memory so threads can process them without flask file stream issues
    file_data_list = []
    for file in files:
        if file.filename != '':
            file_data_list.append((file.read(), file.filename))

    # Requirement 2B: Parallel image processing
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
        futures = [
            executor.submit(process_single_image, file_data, file_name, model)
            for file_data, file_name in file_data_list
        ]
        for future in concurrent.futures.as_completed(futures):
            results.append(future.result())

    return jsonify({"results": results})

@app.route('/api/request-verification', methods=['POST'])
def request_verification():
    data = request.json
    
    recheck_id = data.get("recheck_id")
    image_filename = data.get("image_filename")
    
    fm_requests = read_json(FM_REQUESTS_FILE)
    
    if recheck_id:
        # Mark old request as recheck_resolved
        for req in fm_requests:
            if req.get("request_id") == recheck_id:
                req["status"] = "recheck_resolved"
                # Ensure the new filename ends with _reshot
                base_name, ext = os.path.splitext(image_filename)
                if not base_name.endswith("_reshot"):
                    image_filename = f"{base_name}_reshot{ext}"
                break
                
    req_id = str(uuid.uuid4())
    new_request = {
        "request_id": req_id,
        "interpreter_name": data.get("interpreter_name", "Unknown Interpreter"),
        "image_filename": image_filename,
        "combined_url": data.get("combined_url"),
        "original_url": data.get("original_url"),
        "annotated_url": data.get("annotated_url"),
        "status": "pending",
        "timestamp": datetime.datetime.now().isoformat(),
        "notes": data.get("notes", "")
    }
    fm_requests.append(new_request)
    write_json(FM_REQUESTS_FILE, fm_requests)
    
    fm_notifications = read_json(FM_NOTIFICATIONS_FILE)
    fm_notifications.append({
        "title": "New Verification Request",
        "desc": f"Request from {new_request['interpreter_name']} for {new_request['image_filename']}",
        "timestamp": new_request["timestamp"],
        "status": "unread"
    })
    write_json(FM_NOTIFICATIONS_FILE, fm_notifications)
    
    return jsonify({"success": True, "request_id": req_id})

@app.route('/api/fm/requests', methods=['GET'])
def get_fm_requests():
    fm_requests = read_json(FM_REQUESTS_FILE)
    return jsonify(fm_requests)

@app.route('/api/fm/action', methods=['POST'])
def fm_action():
    data = request.json
    request_id = data.get("request_id")
    action = data.get("action")  # 'approved', 'rejected', or 'recheck'
    comment = data.get("comment", "")
    
    if action in ['rejected', 'recheck'] and not comment.strip():
        return jsonify({"success": False, "error": "Comment is required for rejection and recheck."}), 400
        
    fm_requests = read_json(FM_REQUESTS_FILE)
    
    target_req = None
    for req in fm_requests:
        if req.get("request_id") == request_id:
            req["status"] = action
            req["fm_comment"] = comment
            target_req = req
            break
            
    if not target_req:
        return jsonify({"success": False, "error": "Request not found"}), 404
        
    write_json(FM_REQUESTS_FILE, fm_requests)
    
    timestamp_now = datetime.datetime.now().isoformat()
    
    if action == "approved":
        dgm_requests = read_json(DGM_REQUESTS_FILE)
        gm_req = target_req.copy()
        gm_req["approval_timestamp"] = timestamp_now
        dgm_requests.append(gm_req)
        write_json(DGM_REQUESTS_FILE, dgm_requests)
        
    elif action == "rejected":
        dgm_notifs = read_json(DGM_NOTIFICATIONS_FILE)
        dgm_notifs.append({
            "title": "Image Rejected by Facility Manager",
            "desc": f"{target_req.get('image_filename')} was rejected by Facility Manager. Reason: {comment}",
            "time": timestamp_now,
            "status": "unread"
        })
        write_json(DGM_NOTIFICATIONS_FILE, dgm_notifs)
        
        interpreter_notifs = read_json(INTERPRETER_NOTIFICATIONS_FILE)
        interpreter_notifs.append({
            "title": "Your request was Rejected",
            "desc": f"{target_req.get('image_filename')} rejected by FM. Reason: {comment}",
            "time": timestamp_now,
            "status": "unread"
        })
        write_json(INTERPRETER_NOTIFICATIONS_FILE, interpreter_notifs)
        
    elif action == "recheck":
        interpreter_notifs = read_json(INTERPRETER_NOTIFICATIONS_FILE)
        interpreter_notifs.append({
            "title": "Recheck Required",
            "desc": f"Please retake image: {target_req.get('image_filename')}. FM Comment: {comment}",
            "time": timestamp_now,
            "request_id": request_id,
            "image_filename": target_req.get('image_filename'),
            "status": "unread"
        })
        write_json(INTERPRETER_NOTIFICATIONS_FILE, interpreter_notifs)
    
    return jsonify({"success": True})

@app.route('/api/dgm/requests', methods=['GET'])
def get_dgm_requests():
    return jsonify(read_json(DGM_REQUESTS_FILE))

@app.route('/api/dgm/notifications', methods=['GET'])
def get_dgm_notifications():
    return jsonify(read_json(DGM_NOTIFICATIONS_FILE))

@app.route('/api/interpreter/notifications', methods=['GET'])
def get_interpreter_notifications():
    return jsonify(read_json(INTERPRETER_NOTIFICATIONS_FILE))

@app.route('/api/interpreter/requests', methods=['GET'])
def get_interpreter_requests():
    return jsonify(read_json(FM_REQUESTS_FILE))

@app.route('/api/resubmit-recheck', methods=['POST'])
def resubmit_recheck():
    request_id = request.form.get('request_id')
    model_id = request.form.get('model_id')
    
    if not request_id or not model_id:
        return jsonify({"success": False, "error": "Missing parameters"}), 400
        
    model_path = os.path.join(UPLOAD_MODELS_FOLDER, model_id)
    if not os.path.exists(model_path):
        return jsonify({"success": False, "error": "Model not found"}), 404

    # Load Model
    if model_id not in model_cache:
        try:
            model = YOLO(model_path)
            if torch.cuda.is_available():
                model.to('cuda')
            model_cache[model_id] = model
        except Exception as e:
            return jsonify({"success": False, "error": f"Failed to load YOLO model: {str(e)}"}), 500

    model = model_cache[model_id]

    if 'image' not in request.files:
        return jsonify({"success": False, "error": "No image provided"}), 400
        
    file = request.files['image']
    if file.filename == '':
        return jsonify({"success": False, "error": "Empty filename"}), 400

    try:
        file_data = file.read()
        res = process_single_image(file_data, file.filename, model)
        if "error" in res:
            return jsonify({"success": False, "error": res["error"]}), 500
            
        fm_requests = read_json(FM_REQUESTS_FILE)
        
        interpreter_name = "Unknown Interpreter"
        for req in fm_requests:
            if req.get("request_id") == request_id:
                req["status"] = "resubmitted"
                interpreter_name = req.get("interpreter_name", "Unknown Interpreter")
                break
                
        new_req_id = str(uuid.uuid4())
        new_request = {
            "request_id": new_req_id,
            "interpreter_name": interpreter_name,
            "image_filename": res["filename"],
            "combined_url": res["combined_url"],
            "original_url": res["original_url"],
            "annotated_url": res["annotated_url"],
            "status": "pending",
            "timestamp": datetime.datetime.now().isoformat(),
            "notes": "Resubmitted after recheck"
        }
        fm_requests.append(new_request)
        write_json(FM_REQUESTS_FILE, fm_requests)
        
        fm_notifications = read_json(FM_NOTIFICATIONS_FILE)
        fm_notifications.append({
            "title": "Recheck Image Resubmitted",
            "desc": f"Interpreter resubmitted image as {res['filename']}",
            "time": datetime.datetime.now().isoformat(),
            "status": "unread"
        })
        write_json(FM_NOTIFICATIONS_FILE, fm_notifications)
        
        return jsonify({
            "success": True, 
            "new_filename": res["filename"], 
            "combined_url": res["combined_url"], 
            "annotated_url": res["annotated_url"], 
            "original_url": res["original_url"]
        })
        
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500

@app.route('/outputs/<path:filename>')
def serve_output(filename):
    return send_from_directory(OUTPUTS_FOLDER, filename)

@app.route('/')
def index():
    return send_from_directory(BASE_DIR, 'index.html')

@app.route('/<path:filename>')
def serve_static(filename):
    return send_from_directory(BASE_DIR, filename)

if __name__ == '__main__':
    app.run(debug=True, port=5000)
