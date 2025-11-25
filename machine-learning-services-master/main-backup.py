from fastapi import FastAPI, UploadFile, HTTPException, Request, Depends
import face_recognition
from PIL import Image
import io
import numpy as np
import cv2
import dlib
from mtcnn import MTCNN
from pydantic import BaseModel, constr
from utils.files import FilesHelper
import os
from utils.hash_method import hmac_sha512
from decouple import config
from managers.image_analysis.age_detection import DeepFaceAgeModel


async def validate_app_client(request: Request):
    if config("ENVIRONMENT").lower() in ["testing", "dev"]:
        return True
    sunfi_signature = request.headers.get("x-sunfi-ai-signature", "")
    sunfi_timestamp = request.headers.get("x-sunfi-ai-timestamp", "")
    data = request.url._url.replace("http://", "https://") + sunfi_timestamp
    hashed_data = hmac_sha512(data, config("SUNFI_AI_APP_TOKEN"))
    
    status = hashed_data == sunfi_signature
    if not status:
        raise HTTPException(
            status_code=403,
            detail='Invalid client'
        )
    return status


class CompareFacesSchema(BaseModel):
    # Note: If we need to allow only SunFi S3 Bucket images
    # regex=r'^https://sunfi-web-assets.s3.amazonaws.com(\/.*?\/)(.*)$')
    image_url_1: constr(strip_whitespace=True, regex=r'^https?://(?:[-\w.]|(?:%[\da-fA-F]{2}))+/(?:(?:[-\w./])|(?:%[\da-fA-F]{2}))+$')
    image_url_2: constr(strip_whitespace=True, regex=r'^https?://(?:[-\w.]|(?:%[\da-fA-F]{2}))+/(?:(?:[-\w./])|(?:%[\da-fA-F]{2}))+$')
    

class DetectLivenessSchema(BaseModel):
    image_url: constr(strip_whitespace=True, regex=r'^https?://(?:[-\w.]|(?:%[\da-fA-F]{2}))+/(?:(?:[-\w./])|(?:%[\da-fA-F]{2}))+$')

async def compare_faces(payload: CompareFacesSchema):
    try:
        image_file_name_1 = FilesHelper.download_file(payload.image_url_1)
        image_file_name_2 = FilesHelper.download_file(payload.image_url_2)
        # Load the images of the faces you want to compare
        image_of_person_1 = face_recognition.load_image_file(image_file_name_1)
        image_of_person_2 = face_recognition.load_image_file(image_file_name_2)

        # Extract the face encodings from the images
        person_1_face_encoding = face_recognition.face_encodings(image_of_person_1)[0]
        person_2_face_encoding = face_recognition.face_encodings(image_of_person_2)[0]

        # Compare the face encodings to check if they match
        results = face_recognition.compare_faces([person_1_face_encoding], person_2_face_encoding)
        
        os.remove(image_file_name_1)
        os.remove(image_file_name_2)
        
        match = results[0]
    except IndexError:
        raise HTTPException(status_code=400, detail="No faces found in the uploaded images")
    except Exception as exception:
        raise HTTPException(status_code=500, detail=str(exception))
    
    return {"result": bool(match)}


async def compare_faces_v1(file1: UploadFile, file2: UploadFile):
    try:
        # Fastest 137ms
        data_1 = await file1.read()
        data_2 = await file2.read()

        # Load an image
        image_1 = Image.open(io.BytesIO(data_1))
        image_2 = Image.open(io.BytesIO(data_2))

        encoding1 = face_recognition.face_encodings(np.array(image_1))[0]
        encoding2 = face_recognition.face_encodings(np.array(image_2))[0]
        
        # Compare the face encodings
        results = face_recognition.compare_faces([encoding1], encoding2)
        
        match = results[0]
        print(bool(match) == True)
    except IndexError:
        raise HTTPException(status_code=400, detail="No faces found in the uploaded images")
    except Exception as exception:
        raise HTTPException(status_code=500, detail=str(exception))
    
    return {"result": bool(match)}

async def compare_faces_v2(file1: UploadFile, file2: UploadFile):
    try:
        content1 = await file1.read()
        content2 = await file2.read()

        nparr1 = np.frombuffer(content1, np.uint8)
        image1 = cv2.imdecode(nparr1, cv2.IMREAD_COLOR)

        nparr2 = np.frombuffer(content2, np.uint8)
        image2 = cv2.imdecode(nparr2, cv2.IMREAD_COLOR)

        encoding1 = face_recognition.face_encodings(image1)[0]
        encoding2 = face_recognition.face_encodings(image2)[0]

        # Compare the face encodings
        results = face_recognition.compare_faces([encoding1], encoding2)
        
        match = results[0]
        print(bool(match) == True)
    except IndexError:
        raise HTTPException(status_code=400, detail="No faces found in the uploaded images")
    except Exception as exception:
        raise HTTPException(status_code=500, detail=str(exception))
    
    return {"result": bool(match)}


async def compare_faces_v3(file1: UploadFile, file2: UploadFile):
    try:
        data = await file1.read()

        # Load an image
        image = Image.open(io.BytesIO(data))

        # Detect face(s) and encode them
        face_locations = face_recognition.face_locations(np.array(image))
        face_encoding = face_recognition.face_encodings(np.array(image), face_locations)[0]
        
        
        data2 = await file2.read()

        # Load an image
        image2 = Image.open(io.BytesIO(data2))

        # Detect face(s) and encode them
        face_locations2 = face_recognition.face_locations(np.array(image2))
        face_encoding2 = face_recognition.face_encodings(np.array(image2), face_locations2)[0]
        
        results = face_recognition.compare_faces([face_encoding], face_encoding2)
        match = results[0]
        print(bool(match) == True)
    except IndexError:
        raise HTTPException(status_code=400, detail="No faces found in the uploaded images")
    except Exception as exception:
        raise HTTPException(status_code=500, detail=str(exception))
    
    return {"result": bool(match)}


async def detect_liveness(payload: DetectLivenessSchema):
    image_file_name = FilesHelper.download_file(payload.image_url)
    # Load the images of the faces you want to compare
    image = face_recognition.load_image_file(image_file_name)

    # Convert the image to grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # Load the pre-trained face detector from dlib
    detector = dlib.get_frontal_face_detector()

    # Load the pre-trained face landmark predictor from dlib
    predictor = dlib.shape_predictor("models/shape_predictor_68_face_landmarks.dat")

    # Load the pre-trained deep learning model for liveness detection
    model = cv2.dnn.readNetFromCaffe("models/deploy.prototxt.txt", "models/res10_300x300_ssd_iter_140000.caffemodel")

    # Detect faces in the image using the face detector
    faces = detector(gray)
    
    live_image = False

    # Iterate over the detected faces
    for face in faces:
        # Detect face landmarks
        landmarks = predictor(gray, face)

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
            blob = cv2.dnn.blobFromImage(image, 1.0, (300, 300), (104.0, 177.0, 123.0))

            # Pass the blob through the deep learning model to get the face detections
            model.setInput(blob)
            detections = model.forward()

            # Iterate over the face detections
            for i in range(0, detections.shape[2]):
                # Extract the confidence (probability) associated with the detection
                confidence = detections[0, 0, i, 2]

                # Filter out weak detections by setting a threshold
                if confidence > 0.5:
                    # Extract the coordinates of the bounding box for the detection
                    box = detections[0, 0, i, 3:7] * np.array([image.shape[1], image.shape[0], image.shape[1], image.shape[0]])
                    (startX, startY, endX, endY) = box.astype("int")

                    # Check if the bounding box overlaps with the face landmarks
                    if any(startX <= x <= endX and startY <= y <= endY for x, y in left_eye) or \
                            any(startX <= x <= endX and startY <= y <= endY for x, y in right_eye):
                        # Display a message indicating that the image is live
                        live_image = True
                        break
        except cv2.error as e:
            live_image = False
    os.remove(image_file_name)
    return {"result": live_image}

async def detect_liveness_v1(file: UploadFile):
    # Load the pre-trained face detector from dlib
    detector = dlib.get_frontal_face_detector()

    # Load the pre-trained face landmark predictor from dlib
    predictor = dlib.shape_predictor("models/shape_predictor_68_face_landmarks.dat")

    # Load the pre-trained deep learning model for liveness detection
    model = cv2.dnn.readNetFromCaffe("models/deploy.prototxt.txt", "models/res10_300x300_ssd_iter_140000.caffemodel")

    # Load the image
    data_1 = await file.read()

    # Load an image
    image = Image.open(io.BytesIO(data_1))
    image = np.array(image)

    # Convert the image to grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Detect faces in the image using the face detector
    faces = detector(gray)
    
    live_image = False

    # Iterate over the detected faces
    for face in faces:
        # Detect face landmarks
        landmarks = predictor(gray, face)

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
            blob = cv2.dnn.blobFromImage(image, 1.0, (300, 300), (104.0, 177.0, 123.0))

            # Pass the blob through the deep learning model to get the face detections
            model.setInput(blob)
            detections = model.forward()

            # Iterate over the face detections
            for i in range(0, detections.shape[2]):
                # Extract the confidence (probability) associated with the detection
                confidence = detections[0, 0, i, 2]

                # Filter out weak detections by setting a threshold
                if confidence > 0.5:
                    # Extract the coordinates of the bounding box for the detection
                    box = detections[0, 0, i, 3:7] * np.array([image.shape[1], image.shape[0], image.shape[1], image.shape[0]])
                    (startX, startY, endX, endY) = box.astype("int")

                    # Check if the bounding box overlaps with the face landmarks
                    if any(startX <= x <= endX and startY <= y <= endY for x, y in left_eye) or \
                            any(startX <= x <= endX and startY <= y <= endY for x, y in right_eye):
                        # Display a message indicating that the image is live
                        live_image = True
                        break
        except cv2.error as e:
            print(str(e))
            live_image = False
    return {"result": live_image}


async def detect_liveness_v2(file: UploadFile):
    try:
        threshold = 0.9
        # Load the image
        data_1 = await file.read()

        # Load an image
        image = Image.open(io.BytesIO(data_1))
        image = np.array(image)

        # Convert the image to grayscale
        img = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        detector = MTCNN()
        
        results = detector.detect_faces(img)
        
        result = results[0]
        liveness = result.get("confidence", 0)
        if liveness >= threshold:
            live_image = True
        else:
            live_image = False
        print(results)
    except IndexError:
        raise HTTPException(status_code=400, detail="No faces found in the uploaded image")
    except Exception as exception:
        raise HTTPException(status_code=500, detail=str(exception))
    
    return {"result": live_image}

def age_and_gender():
    # Load the pre-trained Haar Cascade face detection model
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

    # Load the pre-trained age and gender classification model
    age_model = cv2.dnn.readNetFromCaffe(
        'models/deploy_age.prototxt',  # Age classification model architecture
        'models/age_net.caffemodel',    # Age classification model weights
    )
    
    gender_model = cv2.dnn.readNetFromCaffe(
        'models/deploy_gender.prototxt',  # Gender classification model architecture
        'models/gender_net.caffemodel'    # Gender classification model weights
    )
    
    
    # Load an image or capture it from a camera
    image = cv2.imread('10.jpg')  # Replace with your image path or capture from a camera
    
    # Convert the image to grayscale for face detection
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Detect faces in the image
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
    
    print(len(faces))
    
    age_list = ['(0, 2)', '(4, 6)', '(8, 12)', '(15, 20)', '(25, 32)', '(38, 43)', '(48, 53)', '(60, 100)']
    gender_list = ['Male', 'Female']
    
    for (x, y, w, h) in faces:
        # Extract the face ROI
        face_roi = image[y:y + h, x:x + w]
        
        MODEL_MEAN_VALUES = (78.4263377603, 87.7689143744, 114.895847746)

        # Preprocess the face for age and gender prediction
        blob = cv2.dnn.blobFromImage(face_roi, scalefactor=1.0, size=(227, 227), mean=MODEL_MEAN_VALUES, swapRB=False)

        # Make predictions for age and gender
        age_model.setInput(blob)
        age_preds = age_model.forward()
        print("<<<<<<<<< Age Analysis >>>>>>>>>>>>")
        print((age_preds[0]))
        print((age_preds[0].argmax()))
        print(((age_preds[0].max())))
        age = age_list[age_preds[0].argmax()]
        print("Age Range: " + age)
        # Make predictions for gender
        gender_model.setInput(blob)
        gender_preds = gender_model.forward()
        print("<<<<<<<<< Gender Analysis >>>>>>>>>>>>")
        print(gender_preds[0])
        print((gender_preds[0].argmax()))
        print((gender_preds[0].max()))
        gender = gender_list[gender_preds[0].argmax()]
        print("Gender : " + gender)
       
        # gender = "Male" if gender_preds[0][0] > 0.5 else "Female"
        # text = f"Age: {age} years, Gender: {gender}"
        
        # print(text)
        
def get_gender():
    # Load the pre-trained Haar Cascade face detection model
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    
    gender_model = cv2.dnn.readNetFromCaffe(
        'models/deploy_gender.prototxt',  # Gender classification model architecture
        'models/gender_net.caffemodel'    # Gender classification model weights
    )
    
    
    # Load an image or capture it from a camera
    image = cv2.imread('obama1.jpg')  # Replace with your image path or capture from a camera
    
    # Convert the image to grayscale for face detection
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Detect faces in the image
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
    
    print(len(faces))
    gender_list = ['Male', 'Female']
    
    for (x, y, w, h) in faces:
        # Extract the face ROI
        face_roi = image[y:y + h, x:x + w]
        
        MODEL_MEAN_VALUES = (78.4263377603, 87.7689143744, 114.895847746)

        # Preprocess the face for gender prediction
        blob = cv2.dnn.blobFromImage(face_roi, scalefactor=1.0, size=(227, 227), mean=MODEL_MEAN_VALUES, swapRB=False)

        # Make predictions for gender
        gender_model.setInput(blob)
        gender_preds = gender_model.forward()
        print("<<<<<<<<< Gender Analysis >>>>>>>>>>>>")
        print(gender_preds[0])
        print((gender_preds[0].argmax()))
        print((gender_preds[0].max()))
        gender = gender_list[gender_preds[0].argmax()]
        print("Gender : " + gender)
        
    
def run_facial_recognition_analysis(payload: DetectLivenessSchema):
    
    
    image_file_name = FilesHelper.download_file(payload.image_url)
    # sleep(1)
    image1 = cv2.imread(image_file_name)
    
    age_model = DeepFaceAgeModel()
    age = age_model.predict_age(image1)
    result = {
        "age_analysis":
            {
                "age_detected": "",
                "value": age,
            }
    }
    print(result)
    os.remove(image_file_name)
    # print(gender)
        
# @app.post("/detect-liveness/", dependencies=[Depends(validate_app_client)])
# async def detect_liveness(payload: DetectLivenessSchema):
#     image_file_name = FilesHelper.download_file(payload.image_url)
#     # Load the images of the faces you want to compare
#     image = face_recognition.load_image_file(image_file_name)