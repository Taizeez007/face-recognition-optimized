
from deepface.models.facial_recognition  import VGGFace
import numpy as np
from keras.models import Model, Sequential
from keras.layers import Convolution2D, Flatten, Activation
from keras.preprocessing import image
import cv2
import os


class DeepFaceGenderModel():
    def __init__(self):
        self.model = self.loadModel()

    def predict_gender(self, face_image):
        image_preprocessing = self.transform_face_array2gender_face(face_image)
        gender_predictions = self.model.predict(image_preprocessing)[0,:]
        if np.argmax(gender_predictions) == 0:
            result_gender = "Female"
        elif np.argmax(gender_predictions) == 1:
            result_gender = "Male"
        return result_gender

    def loadModel(self):
        model = VGGFace.base_model()
        #--------------------------
        classes = 2
        base_model_output = Sequential()
        base_model_output = Convolution2D(classes, (1, 1), name='predictions')(model.layers[-4].output)
        base_model_output = Flatten()(base_model_output)
        base_model_output = Activation('softmax')(base_model_output)
        #--------------------------
        gender_model = Model(inputs=model.input, outputs=base_model_output)
        #--------------------------
        # load weights
        weights_path = os.path.join(os.path.dirname(__file__), "..", "..", "models", "gender_model_weights.h5")
        gender_model.load_weights(weights_path)
        return gender_model
        #--------------------------

    def transform_face_array2gender_face(self,face_array,grayscale=False,target_size = (224, 224)):
        detected_face = face_array
        if grayscale == True:
            detected_face = cv2.cvtColor(detected_face, cv2.COLOR_BGR2GRAY)
        detected_face = cv2.resize(detected_face, target_size)
        img_pixels = image.img_to_array(detected_face)
        img_pixels = np.expand_dims(img_pixels, axis = 0)
        #normalize input in [0, 1]
        img_pixels /= 255
        return img_pixels
    
    
    
    

    
class HaarCascadeGenderModel():
    
    def __init__(self):
        # Load the pre-trained Haar Cascade face detection model
        self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        
        self.model = cv2.dnn.readNetFromCaffe(
            os.path.join(os.path.dirname(__file__), "..", "..", "models", "deploy_gender.prototxt"),  # Gender classification model architecture
            os.path.join(os.path.dirname(__file__), "..", "..", "models", "gender_net.caffemodel")   # Gender classification model weights
        )
        self.MODEL_MEAN_VALUES = (78.4263377603, 87.7689143744, 114.895847746)
        
    
    def predict_gender(self, face_image):
        # Convert the image to grayscale for face detection
        gray = cv2.cvtColor(face_image, cv2.COLOR_BGR2GRAY)

        # Detect faces in the image
        faces = self.face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))

        gender_list = ['Male', 'Female']
        gender = None
        
        for (x, y, w, h) in faces:
            # Extract the face ROI
            face_roi = face_image[y:y + h, x:x + w]

            # Preprocess the face for gender prediction
            blob = cv2.dnn.blobFromImage(face_roi, scalefactor=1.0, size=(227, 227), mean=self.MODEL_MEAN_VALUES, swapRB=False)

            # Make predictions for gender
            self.model.setInput(blob)
            gender_preds = self.model.forward()
            try:
                gender = gender_list[gender_preds[0].argmax()]
                break
            except Exception as e:
                # Log or handle specific exception if desired
                continue
        return gender
