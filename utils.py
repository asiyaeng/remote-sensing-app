import cv2

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in {"png","jpg","jpeg","tif","tiff"}

def preprocess_image(image, apply_smoothing=True, kernel_size=3):
    if apply_smoothing:
        return cv2.GaussianBlur(image, (kernel_size, kernel_size), 0)
    return image