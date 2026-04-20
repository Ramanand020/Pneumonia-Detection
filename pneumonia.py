from keras.preprocessing import image
from keras.models import load_model
import numpy as np
from PIL import Image, ImageOps

model=load_model('our_model.h5') #Loading our model

# Paths for testing
img_path = r'C:\Users\RJ\OneDrive\Desktop\RSNA Pneumonia\Pneumonia-Detection\Pneumonia Detection Dataset\chest_xray\test\NORMAL\IM-0007-0001.jpeg'

# Load image and pad to preserve aspect ratio (prevents distortion)
img = Image.open(img_path)
img = ImageOps.pad(img, (224, 224), method=Image.Resampling.LANCZOS, color='black')
img = img.convert('RGB') # Ensure 3 channels

imagee=image.img_to_array(img) #Converting the X-Ray into pixels
imagee=np.expand_dims(imagee, axis=0)
img_data=imagee/255.0
prediction=model.predict(img_data)

normal_conf = prediction[0][0] * 100
pneumonia_conf = prediction[0][1] * 100

if prediction[0][0]>prediction[0][1]: #Printing the prediction of model.
	print(f'Result: Person is SAFE. (Confidence: {normal_conf:.2f}%)')
else:
	print(f'Result: Person is affected with PNEUMONIA. (Confidence: {pneumonia_conf:.2f}%)')

print(f'Raw Predictions: Normal: {normal_conf:.4f}%, Pneumonia: {pneumonia_conf:.4f}%')
print(f'Predictions: {prediction}')