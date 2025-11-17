import cv2
import numpy as np
import matplotlib.pyplot as plt

# ---------- Step 1: Load Image ----------
image_path =  r"C:\Users\Shreya Tekli\OneDrive\Desktop\FruitsRipenesProject\dataset\dataset\test\rottenapples\rotated_by_15_Screen Shot 2018-06-07 at 2.38.49 PM.png"
img = cv2.imread(image_path)
img = cv2.resize(img, (400, 400))
cv2.imshow("Original Image", img)
image_path="banana.jpg"
cv2.waitKey(0)

# ---------- Step 2: Convert to HSV ----------
hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

# ---------- Step 3: Define color ranges ----------
lower_green = np.array([25, 40, 40])
upper_green = np.array([85, 255, 255])

lower_yellow = np.array([20, 100, 100])
upper_yellow = np.array([35, 255, 255])

lower_brown = np.array([5, 50, 50])
upper_brown = np.array([20, 255, 200])

# ---------- Step 4: Create masks ----------
mask_green = cv2.inRange(hsv, lower_green, upper_green)
mask_yellow = cv2.inRange(hsv, lower_yellow, upper_yellow)
mask_brown = cv2.inRange(hsv, lower_brown, upper_brown)

# ---------- Step 5: Calculate color ratios ----------
green_ratio = (np.sum(mask_green > 0) / (img.shape[0]*img.shape[1])) * 100
yellow_ratio = (np.sum(mask_yellow > 0) / (img.shape[0]*img.shape[1])) * 100
brown_ratio = (np.sum(mask_brown > 0) / (img.shape[0]*img.shape[1])) * 100

print("\n--- Fruit Ripeness Analysis ---")
print(f"Green Area: {green_ratio:.2f}%")
print(f"Yellow Area: {yellow_ratio:.2f}%")
print(f"Brown Area: {brown_ratio:.2f}%")

if green_ratio > 40:
    status = "Unripe 🍏"
elif yellow_ratio > 40:
    status = "Ripe 🍌"
elif brown_ratio > 20:
    status = "Overripe 🍂"
else:
    status = "Partially Ripe 🥭"

print(f"\nFruit Status: {status}")

# ---------- Step 6: Show masks ----------
mask_combined = cv2.merge([mask_green, mask_yellow, mask_brown])
cv2.imshow("Color Segmentation", mask_combined)
cv2.waitKey(0)
cv2.destroyAllWindows()