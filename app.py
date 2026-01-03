from flask import Flask, request, jsonify
from ultralytics import YOLO
from PIL import Image
import io

app = Flask(__name__)

# Load the model
try:
    model = YOLO('best.pt')
    print("Model loaded successfully.")
except Exception as e:
    print(f"Error loading model: {e}")
    model = None

# Class configurations
CLASS_CONFIG = {
    'T': {
        'recommendation': "Torx Head detected. Recommendation: Use T-Series Bit (T10-T30).",
        'color_hex': "#3498db"
    },
    'PH': {
        'recommendation': "Phillips Head detected. Recommendation: Use PH1 or PH2 Bit. Do NOT use PZ.",
        'color_hex': "#9b59b6"
    },
    'PZ': {
        'recommendation': "Pozidriv Head detected. Recommendation: Use PZ1 or PZ2 Bit. Look for the tick marks.",
        'color_hex': "#2ecc71"
    },
    'SL': {
        'recommendation': "Slotted Head detected. Recommendation: Use a Flathead screwdriver.",
        'color_hex': "#e67e22"
    },
    'H': {
        'recommendation': "Hex/Allen Head detected. Recommendation: Use a Hex Key/Allen Wrench.",
        'color_hex': "#e74c3c"
    },
    'Reference': {
        'recommendation': "Coin detected (Reference Object).",
        'color_hex': "#95a5a6"
    }
}

@app.route('/predict', methods=['POST'])
def predict():
    if not model:
        return jsonify({'error': 'Model not loaded'}), 500

    if 'image' not in request.files:
        return jsonify({'error': 'No image provided'}), 400

    image_file = request.files['image']
    
    try:
        # Convert the file stream to a PIL Image
        img = Image.open(image_file.stream)
        
        # Run inference
        results = model(img, conf=0.25)  # Pas the PIL Image directly
        
        # Process results
        if not results or len(results) == 0:
             return jsonify({
                'detected': False,
                'class_name': None,
                'confidence': 0.0,
                'recommendation': "No screw detected.",
                'color_hex': "#000000"
            })
            
        result = results[0]
        
        if len(result.boxes) == 0:
             return jsonify({
                'detected': False,
                'class_name': None,
                'confidence': 0.0,
                'recommendation': "No screw detected.",
                'color_hex': "#000000"
            })

        # Get the box with highest confidence
        best_box = max(result.boxes, key=lambda x: x.conf[0])
        
        class_id = int(best_box.cls[0])
        class_name = result.names[class_id]
        confidence = float(best_box.conf[0])
        
        # Match class name (handle potential casing differences if necessary, 
        # though YOLO usually returns exact training names)
        # Using simple partial matching or direct lookup
        
        config = CLASS_CONFIG.get(class_name, CLASS_CONFIG.get(class_name.upper(), None))
        
        if config:
             recommendation = config['recommendation']
             color_hex = config['color_hex']
        else:
            # Fallback for unknown classes
            recommendation = f"{class_name} detected. No specific recommendation."
            color_hex = "#7f8c8d"

        response = {
            'detected': True,
            'class_name': class_name,
            'confidence': round(confidence, 4),
            'recommendation': recommendation,
            'color_hex': color_hex
        }
        
        return jsonify(response)

    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5001)
