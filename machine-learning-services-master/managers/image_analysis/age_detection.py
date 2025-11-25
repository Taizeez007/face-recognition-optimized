from deepface.models.facial_recognition  import VGGFace
import numpy as np
from keras.models import Model, Sequential
from keras.layers import Convolution2D, Flatten, Activation
from keras.preprocessing import image
import cv2


import os

class DeepFaceAgeModel():
    def __init__(self):
        self.model = self.loadModel()
        self.output_indexes = np.array([i for i in range(0, 101)])
    
    def predict_age(self,face_image):
        image_preprocessing = self.transform_face_array2age_face(face_image)
        age_predictions = self.model.predict(image_preprocessing )[0,:]
        result_age = self.findApparentAge(age_predictions)
        return result_age

    def loadModel(self):
        model = VGGFace.base_model()
        #--------------------------
        classes = 101
        base_model_output = Sequential()
        base_model_output = Convolution2D(classes, (1, 1), name='predictions')(model.layers[-4].output)
        base_model_output = Flatten()(base_model_output)
        base_model_output = Activation('softmax')(base_model_output)
        #--------------------------
        age_model = Model(inputs=model.input, outputs=base_model_output)
        #--------------------------
        # load weights
        weights_path = os.path.join(os.path.dirname(__file__), "..", "..", "models", "age_model_weights.h5")
        age_model.load_weights(weights_path)
        return age_model

    def findApparentAge(self,age_predictions):
        apparent_age = np.sum(age_predictions * self.output_indexes)
        return apparent_age

    def transform_face_array2age_face(self,face_array,grayscale=False,target_size = (224, 224)):
        detected_face = face_array
        if grayscale == True:
            detected_face = cv2.cvtColor(detected_face, cv2.COLOR_BGR2GRAY)
        detected_face = cv2.resize(detected_face, target_size)
        img_pixels = image.img_to_array(detected_face)
        img_pixels = np.expand_dims(img_pixels, axis = 0)
        #normalize input in [0, 1]
        img_pixels /= 255
        return img_pixels
