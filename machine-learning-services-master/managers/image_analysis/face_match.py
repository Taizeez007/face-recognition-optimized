import os
import cv2
import dlib
import numpy as np
from mtcnn import MTCNN

def detect_blur_img(img, threshold=100):
    if img.ndim == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        gray = img
    fm = cv2.Laplacian(gray, cv2.CV_64F).var()
    return (fm < threshold, fm)

class DlibFaceDetectionModel:

    def __init__(self):
        model_path = os.path.join(os.path.dirname(__file__), "..", "..", "models")
        self.detector = dlib.get_frontal_face_detector()
        self.predictor = dlib.shape_predictor(os.path.join(model_path, "shape_predictor_68_face_landmarks.dat"))
        self.model = cv2.dnn.readNetFromCaffe(
            os.path.join(model_path, "deploy.prototxt.txt"),
            os.path.join(model_path, "res10_300x300_ssd_iter_140000.caffemodel")
        )

    def detect_face(self, face_image):
        is_blur, focus_measure = detect_blur_img(face_image, threshold=100)
        if is_blur:
            return {
                "error": "Your image is not clear enough",
                "blur": True,
                "focus_measure": focus_measure,
                "face_detected": False,
                "no_of_faces": 0,
                "liveness": False
            }
        gray = cv2.cvtColor(face_image, cv2.COLOR_BGR2GRAY)
        faces = self.detector(gray)
        no_of_faces = len(faces)
        face_detected = (no_of_faces == 1)
        live_image = False
        if face_detected:
            landmarks = self.predictor(gray, faces[0])
            left_eye = np.array([(landmarks.part(i).x, landmarks.part(i).y) for i in range(36, 42)], dtype=np.int32)
            right_eye = np.array([(landmarks.part(i).x, landmarks.part(i).y) for i in range(42, 48)], dtype=np.int32)
            try:
                left_eye_roi = gray[landmarks.part(36).y:landmarks.part(41).y, landmarks.part(36).x:landmarks.part(39).x]
                right_eye_roi = gray[landmarks.part(42).y:landmarks.part(47).y, landmarks.part(42).x:landmarks.part(45).x]
                left_eye_roi = cv2.resize(left_eye_roi, (32, 32))
                right_eye_roi = cv2.resize(right_eye_roi, (32, 32))
                left_eye_roi = left_eye_roi.astype("float") / 255.0
                right_eye_roi = right_eye_roi.astype("float") / 255.0
                left_eye_roi = np.expand_dims(left_eye_roi, axis=0)
                right_eye_roi = np.expand_dims(right_eye_roi, axis=0)
                blob = cv2.dnn.blobFromImage(face_image, 1.0, (300, 300), (104.0, 177.0, 123.0))
                self.model.setInput(blob)
                detections = self.model.forward()
                for i in range(0, detections.shape[2]):
                    confidence = detections[0, 0, i, 2]
                    if confidence > 0.5:
                        box = detections[0, 0, i, 3:7] * np.array([
                            face_image.shape[1], face_image.shape[0],
                            face_image.shape[1], face_image.shape[0]
                        ])
                        (startX, startY, endX, endY) = box.astype("int")
                        if any(startX <= x <= endX and startY <= y <= endY for x, y in left_eye) or \
                           any(startX <= x <= endX and startY <= y <= endY for x, y in right_eye):
                            live_image = True
                            break
            except cv2.error:
                live_image = False
        else:
            live_image = False
        return {
            "liveness": live_image,
            "face_detected": face_detected,
            "no_of_faces": no_of_faces
        }

class MTCNNFaceDetectionModel:

    def __init__(self):
        self.threshold = 0.9
        self.detector = MTCNN()

    def detect_face(self, face_image):
        results = self.detector.detect_faces(face_image)
        no_of_faces = len(results)
        if no_of_faces < 1:
            return {
                "face_detected": False,
                "no_of_faces": 0
            }
        result = results[0]
        face_detection = result.get("confidence", 0)
        face_detected = (face_detection >= self.threshold)
        return {
            "face_detected": face_detected,
            "no_of_faces": no_of_faces
        }
