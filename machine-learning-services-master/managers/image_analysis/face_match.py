import cv2
import dlib
import numpy as np
from mtcnn import MTCNN

#function to detect blur image
def detect_blur_img(img, threshold=100):
    #using laplacian variance method for img estimation
    if img.ndim==3:
        gray=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
    else:
        gray=img
    fm=cv2.Laplacian(gray, cv2.CV_64F).var()

    return [fm<threshold,fm]

class DlibFaceDetectionModel:
    
    def __init__(self):
        # Load the pre-trained face detector from dlib
        self.detector = dlib.get_frontal_face_detector()

        # Load the pre-trained face landmark predictor from dlib
        self.predictor = dlib.shape_predictor("models/shape_predictor_68_face_landmarks.dat")

        # Load the pre-trained deep learning model for liveness detection
        self.model = cv2.dnn.readNetFromCaffe("models/deploy.prototxt.txt", "models/res10_300x300_ssd_iter_140000.caffemodel")
    
    def detect_face(self, face_image):
        #check if blurry
        is_blur, focus_measure=detect_blur_img(face_image,threshold=100)
        if is_blur:
            return f"Your image is not clear enough"
        else:
            # Convert the image to grayscale
            gray = cv2.cvtColor(face_image, cv2.COLOR_BGR2GRAY)

            # Detect faces in the image using the face detector
            faces = self.detector(gray)
        
            live_image = False
            no_of_faces = len(faces)
            face_detected = True if no_of_faces ==1 else False
            if face_detected ==True:
                #return dict(message="A face is detected")
                face=faces
                # Iterate over the detected faces
                # Detect face landmarks
                landmarks = self.predictor(gray, face)

                # Extract the coordinates of the left and right eye landmarks
                left_eye = np.array([(landmarks.part(36).x, landmarks.part(36).y),
                                    (landmarks.part(37).x, landmarks.part(37).y),
                                    (landmarks.part(38).x, landmarks.part(38).y),
                                    (landmarks.part(39).x, landmarks.part(39).y),
                                    (landmarks.part(40).x, landmarks.part(40).y),
                                    (landmarks.part(41).x, landmarks.part(41).y)], dtype=np.int32)
                right_eye = np.array([(landmarks.part(42).x, landmarks.part(42).y),
                                    (landmarks.part(43).x, landmarks.part(43).y),
                                    (landmarks.part(44).x, landmarks.part(44).y),
                                    (landmarks.part(45).x, landmarks.part(45).y),
                                    (landmarks.part(46).x, landmarks.part(46).y),
                                    (landmarks.part(47).x, landmarks.part(47).y)], dtype=np.int32)

                try:
                    # Extract the region of interest (ROI) for the left and right eyes
                    left_eye_roi = gray[landmarks.part(36).y:landmarks.part(41).y, landmarks.part(36).x:landmarks.part(39).x]
                    right_eye_roi = gray[landmarks.part(42).y:landmarks.part(47).y, landmarks.part(42).x:landmarks.part(45).x]

                    # Preprocess the ROI for liveness detection
                    left_eye_roi = cv2.resize(left_eye_roi, (32, 32))
                    right_eye_roi = cv2.resize(right_eye_roi, (32, 32))
                    left_eye_roi = left_eye_roi.astype("float") / 255.0
                    right_eye_roi = right_eye_roi.astype("float") / 255.0
                    left_eye_roi = np.expand_dims(left_eye_roi, axis=0)
                    right_eye_roi = np.expand_dims(right_eye_roi, axis=0)

                    # Construct an input blob for the deep learning model
                    blob = cv2.dnn.blobFromImage(face_image, 1.0, (300, 300), (104.0, 177.0, 123.0))

                    # Pass the blob through the deep learning model to get the face detections
                    self.model.setInput(blob)
                    detections = self.model.forward()

                    # Iterate over the face detections
                    for i in range(0, detections.shape[2]):
                        # Extract the confidence (probability) associated with the detection
                        confidence = detections[0, 0, i, 2]

                        # Filter out weak detections by setting a threshold
                        if confidence > 0.5:
                            # Extract the coordinates of the bounding box for the detection
                            box = detections[0, 0, i, 3:7] * np.array([face_image.shape[1], face_image.shape[0], face_image.shape[1], face_image.shape[0]])
                            (startX, startY, endX, endY) = box.astype("int")

                            # Check if the bounding box overlaps with the face landmarks
                            if any(startX <= x <= endX and startY <= y <= endY for x, y in left_eye) or \
                                    any(startX <= x <= endX and startY <= y <= endY for x, y in right_eye):
                                # Display a message indicating that the image is live
                                live_image = True
                                break
                except cv2.error as e:
                    live_image = False
            return dict(liveness=live_image, face_detected=face_detected, no_of_faces=no_of_faces)
        
        
    
class MTCNNFaceDetectionModel():
    def __init__(self):
        self.threshold = 0.9
        self.detector = MTCNN()
    
    def detect_face(self, face_image):
        results = self.detector.detect_faces(face_image)
        if len(results) < 1:
            return False
        result = results[0]
        face_detection = result.get("confidence", 0)
        
        if face_detection >= self.threshold:
            face_detected = True
        else:
            face_detected = False
        return face_detected
