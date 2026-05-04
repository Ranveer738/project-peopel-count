import cv2
import numpy as np

img = cv2.imread('example (1).jpg')

if img is None:
    exit()

bright_img = cv2.convertScaleAbs(img, alpha=1.2, beta=30)

height, width = bright_img.shape[:2]
center = (width // 2, height // 2)
rotation_matrix = cv2.getRotationMatrix2D(center, 0, 1.0)
aligned_img = cv2.warpAffine(bright_img, rotation_matrix, (width, height))

face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
gray = cv2.cvtColor(aligned_img, cv2.COLOR_BGR2GRAY)
faces = face_cascade.detectMultiScale(gray, 1.1, 6)

if len(faces) > 0:
    x, y, w, h = faces[0]
    padding = 60
    y1 = max(0, y - padding)
    x1 = max(0, x - padding)
    y2 = min(height, y + h + padding)
    x2 = min(width, x + w + padding)
    final_output = aligned_img[y1:y2, x1:x2]
else:
    final_output = aligned_img

cv2.imshow('Gallery ', final_output)
cv2.imwrite('gallery_output.jpg', final_output)
cv2.waitKey(0)
cv2.destroyAllWindows()