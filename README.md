# License-Plate-Detection-using-OpenCV-and-Haar-Cascade-Classifier-
import cv2
import matplotlib.pyplot as plt

# 1. Load the Haar Cascade XML directly from OpenCV's built-in data folder (100% offline)
xml_path = cv2.data.haarcascades + "haarcascade_russian_plate_number.xml"
plate_cascade = cv2.CascadeClassifier(xml_path)

# 2. Load your local car image
img = cv2.imread("carp.jpg")

print("Image loaded:", img is not None)
print("Cascade loaded:", not plate_cascade.empty())

# 3. Detect and blur the license plate
if img is not None and not plate_cascade.empty():
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    plates = plate_cascade.detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=4
    ) 
    
    result = img.copy()
    for (x, y, w, h) in plates:
        roi = result[y:y+h, x:x+w]
        result[y:y+h, x:x+w] = cv2.GaussianBlur(roi, (51, 51), 0)
        
    print("Total number plates detected:", len(plates))
    
    plt.figure(figsize=(10, 6))
    plt.imshow(cv2.cvtColor(result, cv2.COLOR_BGR2RGB))
    plt.title("Number Plate Detection and Blurring")
    plt.axis("off")
    plt.show()
else:
    print("Error: Make sure 'car_plate.jpg' is saved inside C:\\Users\\kanag\\dipt")

Image loaded: True
Cascade loaded: True
Total number plates detected: 1

<img width="714" height="503" alt="0a79aa5c-9150-4fb5-97f0-0ef33c134ada" src="https://github.com/user-attachments/assets/9a736732-d53d-4609-8818-2a028fde4ca6" />


    
