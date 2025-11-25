import cv2

def detect_blur_img(image, threshold=100.0):
    """
    Detects blur in an image using the Laplacian variance method.

    Args:
        image (numpy.ndarray): The input image (OpenCV format).
        threshold (float): The threshold below which an image is considered blurry.

    Returns:
        bool: True if the image is blurry, False otherwise.
    """
    if image is None:
        return True  # Consider a non-existent image as blurry or invalid

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    fm = cv2.Laplacian(gray, cv2.CV_64F).var()
    return fm < threshold
