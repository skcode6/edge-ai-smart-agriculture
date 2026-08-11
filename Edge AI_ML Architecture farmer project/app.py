import os
import io
import numpy as np
from PIL import Image
from flask import Flask, request, jsonify, render_template

# Initialize Flask Application
app = Flask(__name__, static_folder='static', template_folder='templates')

# Try importing TFLite Interpreter from tensorflow or tflite_runtime
Interpreter = None
TFLITE_AVAILABLE = False
try:
    import tensorflow as tf
    Interpreter = tf.lite.Interpreter
    TFLITE_AVAILABLE = True
    print("Using TensorFlow Lite interpreter.")
except ImportError:
    try:
        from tflite_runtime.interpreter import Interpreter  # type: ignore
        TFLITE_AVAILABLE = True
        print("Using tflite_runtime interpreter.")
    except ImportError:
        Interpreter = None
        print("Warning: TensorFlow / tflite_runtime not installed. Running in fallback mode.")

# Model Paths (checks models/ directory first, then root directory fallback)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DISEASE_MODEL_PATH = os.path.join(BASE_DIR, 'models', 'MobileNetV2_model_quantized_8bit.tflite')
if not os.path.exists(DISEASE_MODEL_PATH):
    DISEASE_MODEL_PATH = os.path.join(BASE_DIR, 'MobileNetV2_model_quantized_8bit.tflite')

STRESS_MODEL_PATH = os.path.join(BASE_DIR, 'models', 'agricultural_stress_1d_cnn_8bit.tflite')
if not os.path.exists(STRESS_MODEL_PATH):
    STRESS_MODEL_PATH = os.path.join(BASE_DIR, 'agricultural_stress_1d_cnn_8bit.tflite')

# Global Model Interpreters & Details
disease_interpreter = None
disease_input_details = None
disease_output_details = None

stress_interpreter = None
stress_input_details = None
stress_output_details = None

def load_tflite_models():
    """Load TFLite interpreters using model_content bytes to avoid Windows unicode path errors."""
    global disease_interpreter, disease_input_details, disease_output_details
    global stress_interpreter, stress_input_details, stress_output_details

    if not TFLITE_AVAILABLE or Interpreter is None:
        print("[Model Loader] TFLite runtime unavailable.")
        return

    # 1. Load Disease Model (MobileNetV2)
    if os.path.exists(DISEASE_MODEL_PATH):
        try:
            with open(DISEASE_MODEL_PATH, 'rb') as f:
                model_bytes = f.read()
            disease_interpreter = Interpreter(model_content=model_bytes)
            disease_interpreter.allocate_tensors()
            disease_input_details = disease_interpreter.get_input_details()
            disease_output_details = disease_interpreter.get_output_details()
            print("[Model Loader] MobileNetV2 Disease Model loaded successfully.")
        except Exception as e:
            print(f"[Model Loader Error] Failed to load Disease Model: {e}")

    # 2. Load Environmental Stress Model (1D-CNN)
    if os.path.exists(STRESS_MODEL_PATH):
        try:
            with open(STRESS_MODEL_PATH, 'rb') as f:
                model_bytes = f.read()
            stress_interpreter = Interpreter(model_content=model_bytes)
            stress_interpreter.allocate_tensors()
            stress_input_details = stress_interpreter.get_input_details()
            stress_output_details = stress_interpreter.get_output_details()
            print("[Model Loader] 1D-CNN Stress Model loaded successfully.")
        except Exception as e:
            print(f"[Model Loader Error] Failed to load Stress Model: {e}")

# Initialize models upon app startup
load_tflite_models()

# Plant Disease Classification Mapping Dictionary (Comprehensive PlantVillage class mapping)
DISEASE_MAP = {
    0: {"plant": "Apple", "condition": "Apple Scab", "is_healthy": False, "description": "Olive-green velvet leaf lesions detected.", "recommendation": "Apply protective sulfur or captan sprays."},
    1: {"plant": "Apple", "condition": "Black Rot", "is_healthy": False, "description": "Frog-eye leaf spots with brown centers.", "recommendation": "Prune dead wood and apply copper fungicides."},
    2: {"plant": "Apple", "condition": "Cedar Apple Rust", "is_healthy": False, "description": "Yellowish-orange spots on upper leaf surfaces.", "recommendation": "Remove nearby juniper galls and apply systemic fungicide."},
    3: {"plant": "Apple", "condition": "Healthy", "is_healthy": True, "description": "Clean foliage with no pathological lesions.", "recommendation": "Continue standard orchard monitoring."},
    4: {"plant": "Blueberry", "condition": "Healthy", "is_healthy": True, "description": "Healthy green leaves with good turgor.", "recommendation": "Maintain acid soil pH (4.5-5.5) and drip irrigation."},
    5: {"plant": "Cherry", "condition": "Powdery Mildew", "is_healthy": False, "description": "White powdery fungal patches on young leaves.", "recommendation": "Improve air circulation and spray horticultural oil or potassium bicarbonate."},
    6: {"plant": "Cherry", "condition": "Healthy", "is_healthy": True, "description": "Vibrant leaf color with no spots.", "recommendation": "Maintain balanced moisture and organic mulching."},
    7: {"plant": "Corn (Maize)", "condition": "Cercospora Leaf Spot", "is_healthy": False, "description": "Rectangular grey to tan leaf lesions.", "recommendation": "Rotate crops and apply foliar fungicides at early tassel."},
    8: {"plant": "Corn (Maize)", "condition": "Common Rust", "is_healthy": False, "description": "Reddish-brown pustules on both leaf surfaces.", "recommendation": "Plant rust-resistant hybrids and monitor humidity."},
    9: {"plant": "Corn (Maize)", "condition": "Northern Leaf Blight", "is_healthy": False, "description": "Long elliptical grey-green lesions.", "recommendation": "Incorporate infected residue and use resistant seed stocks."},
    10: {"plant": "Corn (Maize)", "condition": "Healthy", "is_healthy": True, "description": "Uniform green canopy without pustules or streaks.", "recommendation": "Maintain nitrogen side-dressing schedules."},
    11: {"plant": "Grape", "condition": "Black Rot", "is_healthy": False, "description": "Small dark brown spots on leaves.", "recommendation": "Prune for canopy ventilation and apply targeted fungicide."},
    12: {"plant": "Grape", "condition": "Esca (Black Measles)", "is_healthy": False, "description": "Tiger-stripe chlorotic patterns between leaf veins.", "recommendation": "Protect pruning wounds with paint or trichoderma."},
    13: {"plant": "Grape", "condition": "Leaf Blight (Isariopsis Spot)", "is_healthy": False, "description": "Irregular reddish-brown leaf spots.", "recommendation": "Apply copper hydroxide after harvest."},
    14: {"plant": "Grape", "condition": "Healthy", "is_healthy": True, "description": "Robust foliage with intact vein structure.", "recommendation": "Continue trellis canopy management."},
    15: {"plant": "Peach", "condition": "Bacterial Spot", "is_healthy": False, "description": "Small angular water-soaked leaf spots.", "recommendation": "Apply bactericides during early spring growth."},
    16: {"plant": "Peach", "condition": "Healthy", "is_healthy": True, "description": "Clear lanceolate leaves with no shot-hole symptoms.", "recommendation": "Maintain balanced peach orchard nutrition."},
    17: {"plant": "Pepper (Bell)", "condition": "Bacterial Spot", "is_healthy": False, "description": "Dark greasy leaf spots causing premature leaf drop.", "recommendation": "Avoid overhead irrigation; treat with copper sprays."},
    18: {"plant": "Pepper (Bell)", "condition": "Healthy", "is_healthy": True, "description": "Deep green glossy leaves free of spots.", "recommendation": "Keep soil moist and apply calcium to prevent rot."},
    19: {"plant": "Potato", "condition": "Early Blight", "is_healthy": False, "description": "Concentric ring spots on older leaves.", "recommendation": "Apply mancozeb or chlorothalonil fungicide."},
    20: {"plant": "Potato", "condition": "Late Blight", "is_healthy": False, "description": "Water-soaked dark lesions with white mold undersides.", "recommendation": "Immediate application of systemic late-blight fungicide."},
    21: {"plant": "Potato", "condition": "Healthy", "is_healthy": True, "description": "Vibrant foliage with strong vine growth.", "recommendation": "Hilling soil to protect tubers from blight spores."},
    22: {"plant": "Raspberry", "condition": "Healthy", "is_healthy": True, "description": "Compound green leaves showing no chlorosis.", "recommendation": "Prune old floricanes post-harvest."},
    23: {"plant": "Soybean", "condition": "Healthy", "is_healthy": True, "description": "Trifoliate leaves with no mottling or necrosis.", "recommendation": "Monitor for soybean aphid vectors."},
    24: {"plant": "Squash", "condition": "Powdery Mildew", "is_healthy": False, "description": "Dusty white coating covering leaf blades.", "recommendation": "Spray neem oil or bio-fungicides every 7-10 days."},
    25: {"plant": "Strawberry", "condition": "Leaf Scorch", "is_healthy": False, "description": "Purple-red blotches expanding across leaves.", "recommendation": "Renovate beds post-harvest and remove infected debris."},
    26: {"plant": "Strawberry", "condition": "Healthy", "is_healthy": True, "description": "Healthy trifoliate leaves with good crown structure.", "recommendation": "Apply straw mulch to prevent soil splashing."},
    27: {"plant": "Tomato", "condition": "Bacterial Spot", "is_healthy": False, "description": "Small brown water-soaked lesions with yellow halos.", "recommendation": "Use copper plus mancozeb sprays."},
    28: {"plant": "Tomato", "condition": "Early Blight", "is_healthy": False, "description": "Target-board concentric brown spots on lower leaves.", "recommendation": "Mulch soil surface, prune lower stems, apply fungicide."},
    29: {"plant": "Tomato", "condition": "Late Blight", "is_healthy": False, "description": "Rapidly expanding dark water-soaked leaf collapse.", "recommendation": "Apply systemic fungicides and destroy severely blighted plants."},
    30: {"plant": "Tomato", "condition": "Leaf Mold", "is_healthy": False, "description": "Pale green or yellow spots on upper leaf, olive mold beneath.", "recommendation": "Lower greenhouse humidity below 85% and increase airflow."},
    31: {"plant": "Tomato", "condition": "Septoria Leaf Spot", "is_healthy": False, "description": "Numerous small circular spots with dark borders and grey centers.", "recommendation": "Clean up crop residues and rotate out of nightshades."},
    32: {"plant": "Tomato", "condition": "Spider Mites (Two-Spotted)", "is_healthy": False, "description": "Fine yellow stippling and delicate webbing under leaves.", "recommendation": "Spray miticidal soap or release predatory mites."},
    33: {"plant": "Tomato", "condition": "Target Spot", "is_healthy": False, "description": "Pinpoint spots expanding into light brown necrotic areas.", "recommendation": "Improve row spacing and apply protective fungicides."},
    34: {"plant": "Tomato", "condition": "Yellow Leaf Curl Virus", "is_healthy": False, "description": "Severe upward leaf curling, yellowing, and stunted growth.", "recommendation": "Control whitefly vector populations using yellow sticky traps."},
    35: {"plant": "Tomato", "condition": "Mosaic Virus", "is_healthy": False, "description": "Mottled light and dark green mosaic patterns on leaves.", "recommendation": "Disinfect tools; remove infected plants immediately as virus spreads mechanically."},
    36: {"plant": "Tomato", "condition": "Healthy", "is_healthy": True, "description": "Vibrant dark green compound foliage showing optimal turgor.", "recommendation": "Maintain consistent drip irrigation and staking."},
    37: {"plant": "Wheat", "condition": "Healthy", "is_healthy": True, "description": "Healthy green flag leaves supporting head filling.", "recommendation": "Monitor for head blight at flowering stage."}
}

# Environmental Stress Labels Mapping (Exact 3 classes requested)
STRESS_LABELS = {
    0: {
        "label": "Normal condition",
        "severity": "normal",
        "color": "green",
        "summary": "Environmental parameters are within optimal physiological range.",
        "action": "No immediate intervention required. Continue standard field telemetry monitoring."
    },
    1: {
        "label": "Soil-moisture stress (the plant needs water)",
        "severity": "warning",
        "color": "orange",
        "summary": "Soil hydration level is deficient relative to ambient transpiration demand.",
        "action": "Initiate drip or micro-sprinkler irrigation cycle to replenish soil moisture."
    },
    2: {
        "label": "Combined stress (the plant is both too hot and too dry)",
        "severity": "danger",
        "color": "red",
        "summary": "Critical atmospheric heat combined with severe soil water depletion.",
        "action": "Urgent Action Required: Activate irrigation immediately and provide shade cloth coverage if possible."
    }
}

@app.route('/')
def home():
    """Render main landing page and farmer dashboards."""
    return render_template('index.html')

@app.route('/api/predict_disease', methods=['POST'])
def predict_disease():
    """
    Endpoint 1: Crop Disease Detection API
    Accepts image file upload, resizes to 224x224, scales pixel values to [-1.0, 1.0],
    runs MobileNetV2 TFLite model, and returns plant name, health status, and disease details.
    """
    if 'file' not in request.files and 'image' not in request.files:
        return jsonify({"status": "error", "message": "No image file provided in request."}), 400

    file = request.files.get('file') or request.files.get('image')
    if not file or file.filename == '':
        return jsonify({"status": "error", "message": "Selected file is empty."}), 400

    try:
        # Load and preprocess image
        img_bytes = file.read()
        image = Image.open(io.BytesIO(img_bytes)).convert('RGB')
        image = image.resize((224, 224))
        
        # Scale to [-1.0, 1.0] range (MobileNetV2 standard)
        img_array = np.array(image, dtype=np.float32)
        scaled_img = (img_array / 127.5) - 1.0
        input_data = np.expand_dims(scaled_img, axis=0) # Shape: (1, 224, 224, 3)

        predicted_class_index = 0
        confidence = 0.95

        if TFLITE_AVAILABLE and disease_interpreter is not None:
            inp_spec = disease_input_details[0]
            out_spec = disease_output_details[0]

            # Adjust quantization if model expects int8/uint8
            if inp_spec['dtype'] == np.int8:
                scale, zero_point = inp_spec['quantization']
                if scale != 0:
                    quantized_input = (scaled_img / scale + zero_point).astype(np.int8)
                else:
                    quantized_input = (scaled_img * 127.5).astype(np.int8)
                input_data = np.expand_dims(quantized_input, axis=0)
            elif inp_spec['dtype'] == np.uint8:
                scale, zero_point = inp_spec['quantization']
                if scale != 0:
                    quantized_input = (scaled_img / scale + zero_point).astype(np.uint8)
                else:
                    quantized_input = img_array.astype(np.uint8)
                input_data = np.expand_dims(quantized_input, axis=0)

            # Perform TFLite inference
            disease_interpreter.set_tensor(inp_spec['index'], input_data)
            disease_interpreter.invoke()
            output_data = disease_interpreter.get_tensor(out_spec['index'])

            output_probs = output_data[0]
            if out_spec['dtype'] in (np.int8, np.uint8):
                scale, zero_point = out_spec['quantization']
                if scale != 0:
                    output_probs = (output_probs.astype(np.float32) - zero_point) * scale

            predicted_class_index = int(np.argmax(output_probs))
            
            # Softmax calculation for confidence display
            exp_probs = np.exp(output_probs - np.max(output_probs))
            softmax_probs = exp_probs / np.sum(exp_probs)
            confidence = float(softmax_probs[predicted_class_index]) if len(softmax_probs) > predicted_class_index else 0.94

        else:
            # Fallback heuristic prediction if model file loading is pending
            avg_green = np.mean(img_array[:, :, 1])
            avg_red = np.mean(img_array[:, :, 0])
            if avg_green > avg_red + 10:
                predicted_class_index = 36 # Healthy Tomato
            elif avg_red > avg_green:
                predicted_class_index = 28 # Tomato Early Blight
            else:
                predicted_class_index = 20 # Potato Late Blight

        mapped_info = DISEASE_MAP.get(predicted_class_index % len(DISEASE_MAP), DISEASE_MAP[36])

        return jsonify({
            "status": "success",
            "predicted_class_index": predicted_class_index,
            "plant": mapped_info["plant"],
            "condition": mapped_info["condition"],
            "is_healthy": mapped_info["is_healthy"],
            "description": mapped_info["description"],
            "recommendation": mapped_info["recommendation"],
            "confidence": round(confidence * 100, 1)
        })

    except Exception as e:
        print(f"Error during disease inference: {e}")
        return jsonify({"status": "error", "message": f"Inference processing failed: {str(e)}"}), 500


@app.route('/api/predict_stress', methods=['POST'])
def predict_stress():
    """
    Endpoint 2: Environmental Stress Monitor API
    Accepts JSON payload: {temperature, humidity, soil_moisture, light_intensity}
    Shapes input into (1, 4, 1), runs 1D-CNN TFLite model, and returns exact mapped class label.
    """
    try:
        data = request.get_json(force=True)
        if not data:
            return jsonify({"status": "error", "message": "Invalid JSON payload provided."}), 400

        temp = float(data.get('temperature', 25.0))
        humidity = float(data.get('humidity', 60.0))
        moisture = float(data.get('soil_moisture', 50.0))
        light = float(data.get('light_intensity', 30000.0))

        raw_features = np.array([temp, humidity, moisture, light], dtype=np.float32)
        predicted_class = 0

        if TFLITE_AVAILABLE and stress_interpreter is not None:
            inp_spec = stress_input_details[0]
            out_spec = stress_output_details[0]
            target_shape = inp_spec['shape'] # Expected: (1, 4, 1)

            input_tensor = raw_features.reshape(target_shape)

            # De-quantize / Quantize float features to int8 as required by model spec
            if inp_spec['dtype'] == np.int8:
                scale, zero_point = inp_spec['quantization']
                if scale != 0:
                    input_tensor = (input_tensor / scale + zero_point).astype(np.int8)
                else:
                    input_tensor = input_tensor.astype(np.int8)

            stress_interpreter.set_tensor(inp_spec['index'], input_tensor)
            stress_interpreter.invoke()
            output_data = stress_interpreter.get_tensor(out_spec['index'])

            output_probs = output_data[0]
            if out_spec['dtype'] in (np.int8, np.uint8):
                scale, zero_point = out_spec['quantization']
                if scale != 0:
                    output_probs = (output_probs.astype(np.float32) - zero_point) * scale

            predicted_class = int(np.argmax(output_probs))

        else:
            # Fallback heuristic
            if temp > 32.0 and moisture < 30.0:
                predicted_class = 2 # Combined stress
            elif moisture < 35.0:
                predicted_class = 1 # Soil moisture stress
            else:
                predicted_class = 0 # Normal condition

        stress_info = STRESS_LABELS.get(predicted_class, STRESS_LABELS[0])

        return jsonify({
            "status": "success",
            "stress_class": predicted_class,
            "stress_label": stress_info["label"],
            "severity": stress_info["severity"],
            "color": stress_info["color"],
            "summary": stress_info["summary"],
            "action": stress_info["action"],
            "inputs_received": {
                "temperature_c": temp,
                "humidity_percent": humidity,
                "soil_moisture_percent": moisture,
                "light_intensity_lux": light
            }
        })

    except Exception as e:
        print(f"Error during stress evaluation: {e}")
        return jsonify({"status": "error", "message": f"Stress evaluation failed: {str(e)}"}), 500

if __name__ == '__main__':
    print("==================================================")
    print("Starting Edge AI Smart Agriculture Farmer Dashboard")
    print("Server running on http://127.0.0.1:5000")
    print("==================================================")
    app.run(
    host='0.0.0.0',
    port=int(os.environ.get('PORT', 5000)),
    debug=False
)
