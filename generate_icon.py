import numpy as np
import cv2
import os

def create_app_icon():
    icon_path = "icon.png"
    if os.path.exists(icon_path):
        return
        
    # Create a 128x128 image with transparent background (4 channels)
    img = np.zeros((128, 128, 4), dtype=np.uint8)
    
    # Color for lines: Slate-800 (#1E293B) -> BGRA
    line_color = (59, 41, 30, 255)
    
    # Draw isometric box
    # Top face
    pts_top = np.array([[64, 20], [104, 40], [64, 60], [24, 40]], np.int32)
    cv2.fillPoly(img, [pts_top], (180, 150, 120, 255)) # light brown card
    cv2.polylines(img, [pts_top], True, line_color, 4, cv2.LINE_AA)
    
    # Left face
    pts_left = np.array([[24, 40], [64, 60], [64, 108], [24, 88]], np.int32)
    cv2.fillPoly(img, [pts_left], (150, 120, 95, 255)) # medium brown card
    cv2.polylines(img, [pts_left], True, line_color, 4, cv2.LINE_AA)
    
    # Right face
    pts_right = np.array([[64, 60], [104, 40], [104, 88], [64, 108]], np.int32)
    cv2.fillPoly(img, [pts_right], (120, 95, 75, 255)) # dark brown card
    cv2.polylines(img, [pts_right], True, line_color, 4, cv2.LINE_AA)

    # Add a clean minimal tape across the top
    pts_tape = np.array([[64, 30], [74, 35], [64, 40], [54, 35]], np.int32)
    cv2.fillPoly(img, [pts_tape], (100, 100, 100, 255)) # grey tape
    
    cv2.imwrite(icon_path, img)

if __name__ == "__main__":
    create_app_icon()
