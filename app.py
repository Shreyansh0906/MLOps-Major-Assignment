import numpy as np
import joblib
from flask import Flask, request, render_template_string
from PIL import Image

app = Flask(__name__)

# Load the trained model
model = joblib.load('savedmodel.pth')

# HTML Template for the upload page
HTML = """
<!doctype html>
<title>Face Recognition</title>
<style>
    body { font-family: Arial, sans-serif; text-align: center; margin-top: 50px; }
    form { margin: 20px auto; padding: 20px; border: 1px solid #ccc; width: 300px; }
</style>
<h1>Upload an Olivetti Face Image</h1>
<form method=post enctype=multipart/form-data>
  <input type=file name=file required>
  <br><br>
  <input type=submit value=Predict>
</form>
"""

@app.route('/', methods=['GET', 'POST'])
def upload_file():
    if request.method == 'POST':
        file = request.files['file']
        if file:
            try:
                # 1. Open image and convert to Grayscale (L)
                img = Image.open(file).convert('L')
                
                # 2. Resize to 64x64 (Olivetti standard)
                img = img.resize((64, 64))
                
                # 3. Convert to numpy array and normalize (0-1 range)
                img_arr = np.array(img).astype(float) / 255.0
                
                # 4. Flatten the image (1 row, 4096 columns)
                img_flat = img_arr.reshape(1, -1)
                
                # 5. Predict
                prediction = model.predict(img_flat)[0]
                return f"<h1>Predicted Class: Person {prediction}</h1><br><a href='/'>Try again</a>"
            except Exception as e:
                return f"<h1>Error processing image: {e}</h1><br><a href='/'>Try again</a>"
    return HTML

if __name__ == '__main__':
    # Run on all available IPs
    app.run(host='0.0.0.0', port=5000)