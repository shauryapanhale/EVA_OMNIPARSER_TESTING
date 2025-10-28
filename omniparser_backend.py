from flask import Flask, request, jsonify
from flask_cors import CORS
from PIL import Image
import io
import base64
import sys
import os

# Add OmniParser to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'OmniParser'))

# Only import YOLO model (skip Florence to avoid dependency hell)
from OmniParser.util.utils import get_yolo_model
from paddleocr import PaddleOCR

app = Flask(__name__)
CORS(app)

print("Loading models...")
# Load YOLO for icon detection
yolo_model = get_yolo_model(model_path='OmniParser/weights/icon_detect/model.pt')

# Load PaddleOCR for text detection
ocr = PaddleOCR(lang='en', use_angle_cls=False, use_gpu=False, show_log=False)

print("✓ Models loaded successfully!")

@app.route('/api/parse-screen', methods=['POST'])
def parse_screen():
    try:
        data = request.json
        
        # Decode image
        image_data = data['image'].split(',')[1] if ',' in data['image'] else data['image']
        image_bytes = base64.b64decode(image_data)
        image = Image.open(io.BytesIO(image_bytes))
        
        width = int(data['width'])
        height = int(data['height'])
        
        elements = []
        element_id = 1
        
        # 1. Detect icons/buttons with YOLO
        results = yolo_model.predict(image, conf=0.05, verbose=False)
        
        for box in results[0].boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            center_x = int((x1 + x2) / 2)
            center_y = int((y1 + y2) / 2)
            conf = float(box.conf[0])
            
            elements.append({
                'id': element_id,
                'label': f'Clickable Element {element_id}',
                'x': center_x,
                'y': center_y,
                'type': 'button',
                'confidence': conf,
                'bbox': [int(x1), int(y1), int(x2), int(y2)]
            })
            element_id += 1
        
        # 2. Detect text with OCR
        ocr_result = ocr.ocr(image_bytes, cls=False)
        
        if ocr_result and ocr_result[0]:
            for line in ocr_result[0]:
                bbox, (text, conf) = line
                
                # Calculate center
                x_coords = [point[0] for point in bbox]
                y_coords = [point[1] for point in bbox]
                center_x = int(sum(x_coords) / len(x_coords))
                center_y = int(sum(y_coords) / len(y_coords))
                
                if conf > 0.5:  # Only high confidence text
                    elements.append({
                        'id': element_id,
                        'label': f'Text: {text}',
                        'x': center_x,
                        'y': center_y,
                        'type': 'text',
                        'confidence': conf,
                        'bbox': [[int(p[0]), int(p[1])] for p in bbox]
                    })
                    element_id += 1
        
        return jsonify({
            'success': True,
            'elements': elements,
            'total_elements': len(elements),
            'resolution': f'{width}x{height}'
        })
        
    except Exception as e:
        print(f"Error: {str(e)}")
        import traceback
        traceback.print_exc()
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/api/health', methods=['GET'])
def health():
    return jsonify({'status': 'running', 'model': 'OmniParser (YOLO + PaddleOCR)'})

if __name__ == '__main__':
    print("\n" + "="*60)
    print("EVA OmniParser Backend Server Running!")
    print("Open http://localhost:5000 to check status")
    print("="*60 + "\n")
    app.run(host='0.0.0.0', port=5000, debug=True, use_reloader=False)
