import base64
import math
import os
import uuid
from datetime import datetime

import cv2
import face_recognition
from decouple import config
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi_pagination import Page, add_pagination, paginate
from sqlalchemy import JSON, Column, DateTime, String, create_engine
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import Session, sessionmaker

from managers.image_analysis.age_detection import DeepFaceAgeModel
from managers.image_analysis.face_match import DlibFaceDetectionModel
from managers.image_analysis.gender_analysis import HaarCascadeGenderModel
from schemas.image_analysis import (
    CompareFacesSchema,
    DetectLivenessSchema,
    ImageAnalysisSchema,
)
from schemas.summarization import SummarizationSchema
from services.summarization import SummarizationService
from utils.files import FilesHelper
from utils.hash_method import hmac_sha512
from utils.logger import logger

app = FastAPI()


SQLALCHEMY_DATABASE_URL = config("DATABASE_URL", "postgresql://postgres:postgres@postgres:5432/postgres")

engine = create_engine(SQLALCHEMY_DATABASE_URL)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

Base = declarative_base()


def generate_id():
    return uuid.uuid4().hex


class ImageAnalysisModel(Base):
    __tablename__ = "image_analysis"
    id = Column(String, primary_key=True, default=generate_id)
    image_meta_data = Column(JSON)
    analysis = Column(JSON)
    analysis_type = Column(String)
    created_at = Column(DateTime, default=datetime.utcnow)


Base.metadata.create_all(bind=engine)


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()





async def validate_app_client(request: Request):
    if config("ENVIRONMENT").lower() in ["testing", "dev"]:
        return True
    sunfi_signature = request.headers.get("x-sunfi-ai-signature", "")
    sunfi_timestamp = request.headers.get("x-sunfi-ai-timestamp", "")
    data = request.url._url.replace("http://", "https://") + sunfi_timestamp
    hashed_data = hmac_sha512(data, config("SUNFI_AI_APP_TOKEN"))

    status = hashed_data == sunfi_signature
    if not status:
        raise HTTPException(status_code=403, detail="Invalid client")
    return status


@app.post("/image-processing/facial-comparison/", dependencies=[Depends(validate_app_client)])
async def compare_faces(payload: CompareFacesSchema, db: Session = Depends(get_db)):
    image_file_name_1 = None
    image_file_name_2 = None
    try:
        image_file_name_1 = FilesHelper.download_file(payload.first_image_url)  
        logger.info(f"image file 1 downloaded: {image_file_name_1}")
        image_file_name_2 = FilesHelper.download_file(payload.second_image_url)
        logger.info(f"image file 2 downloaded: {image_file_name_2}")
        
        try:
        # Load the images of the faces you want to compare
           image_of_person_1 = face_recognition.load_image_file(image_file_name_1)
           image_of_person_2 = face_recognition.load_image_file(image_file_name_2)
        except FileNotFoundError:
            raise Exception("Image file not found")
        except Exception as e:
            raise Exception("Error loading image")
          
        logger.info("images loaded successfully")
   
    

        # Extract the face encodings from the images
        try:
            person_1_face_encoding = face_recognition.face_encodings(image_of_person_1)[0]
        except IndexError:
            message = f"No face found in the image url: {payload.first_image_url}"
            logger.error(message)
            raise Exception(message)

        try:
            person_2_face_encoding = face_recognition.face_encodings(image_of_person_2)[0]
        except IndexError:
            message = f"No face found in the image url: {payload.second_image_url}"
            logger.error(message)
            raise Exception(message)


        # Compare the face encodings to check if they match
        results = face_recognition.compare_faces([person_1_face_encoding], person_2_face_encoding)

        base64_string1 = ""
        with open(image_file_name_1, "rb") as image_file:
            # Encode the binary data as a Base64 string
            base64_string1 = base64.b64encode(image_file.read()).decode("utf-8")

        base64_string2 = ""
        with open(image_file_name_2, "rb") as image_file:
            # Encode the binary data as a Base64 string
            base64_string2 = base64.b64encode(image_file.read()).decode("utf-8")

        os.remove(image_file_name_1)
        os.remove(image_file_name_2)

        match = results[0]

        _analysis = ImageAnalysisModel(
            analysis={"result": bool(match)},
            analysis_type="FACIAL_COMPARISON",
            image_meta_data=dict(
                first_url=payload.first_image_url,
                second_url=payload.second_image_url,
                encoded_first_image=base64_string1,
                encoded_second_image=base64_string2,
            ),
        )
        db.add(_analysis)
        db.commit()
        db.refresh(_analysis)
    except Exception as err:
        try:
            if image_file_name_1 and os.path.exists(image_file_name_1):
                os.remove(image_file_name_1)
            if image_file_name_2 and os.path.exists(image_file_name_2):
                os.remove(image_file_name_2)
        except Exception as e:
            logger.error(message=f"Error removing files: {str(e)}")

        logger.error(message=str(err))
        raise HTTPException(status_code=500, detail=str(err))

    return {"result": bool(match)}


@app.post("/image-processing/facial-recognition/", dependencies=[Depends(validate_app_client)])
async def run_facial_recognition_analysis(payload: DetectLivenessSchema, db: Session = Depends(get_db)):
    image_file_name = None
    try:
        # We need to set a range as our model sends exact value. Using this threshold
        # helps us manage errors in the use of the definite value
        threshold = 2
        image_file_name = FilesHelper.download_file(payload.image_url)
        image = cv2.imread(image_file_name)
        logger.info("image read successfully")

        face_model = DlibFaceDetectionModel()
        face = face_model.detect_face(image)
        logger.info("face detection process done")
        detected_face = face["face_detected"]

        # face_model1 = MTCNNFaceDetectionModel()
        # detected_face = face_model1.detect_face(image)

        age = None
        gender = None

        if detected_face:
            age_model = DeepFaceAgeModel()
            age = age_model.predict_age(image)

            gender_model = HaarCascadeGenderModel()
            gender = gender_model.predict_gender(image)

            flat_age = math.floor(age)
        result = {
            "single_face_detected": detected_face and face["no_of_faces"] == 1,
            "age_analysis": {
                "age_detected": True if age else False,
                "value": [flat_age - threshold, flat_age + threshold] if age else None,
                "exact_value": math.floor(age) if age else None,
            },
            "gender_analysis": {"gender_detected": True if gender else False, "value": gender},
        }

        base64_string = ""
        with open(image_file_name, "rb") as image_file:
            # Encode the binary data as a Base64 string
            base64_string = base64.b64encode(image_file.read()).decode("utf-8")

        _analysis = ImageAnalysisModel(
            analysis=result,
            analysis_type="FACIAL_RECOGNITION",
            image_meta_data=dict(url=payload.image_url, encoded_image=base64_string),
        )
        db.add(_analysis)
        db.commit()
        db.refresh(_analysis)

        os.remove(image_file_name)
        return {"result": result}
    except Exception as err:
        if image_file_name:
            os.remove(image_file_name)
        logger.error(message=str(err))
        raise HTTPException(status_code=500, detail=str(err))


@app.get("/health-check/")
async def health_check():
    return {"result": "OK"}


@app.get(
    "/image-processing/results/",
    response_model=Page[ImageAnalysisSchema],
    dependencies=[Depends(validate_app_client)],
)
async def analysis(db: Session = Depends(get_db)):
    image_analysis_results = db.query(ImageAnalysisModel).all()
    return paginate(image_analysis_results)


@app.post(
    "/aftercare/summary/",
    dependencies=[Depends(validate_app_client)],
)
async def summerize(payload: SummarizationSchema):
    try:
        summarizer = SummarizationService.get_instance()
        logger.info("summarizer instantiated successfully")
        result = summarizer.summarize_notes(notes=payload.notes, use_t5=payload.use_t5)
        return {"summarized_text": result}
    except Exception as err:
        logger.error(str(err))
        raise HTTPException(status_code=500, detail=str(err))


add_pagination(app)
