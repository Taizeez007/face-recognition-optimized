from pydantic import BaseModel, constr
from typing_extensions import Annotated


class ImageAnalysisSchema(BaseModel):
    image_meta_data: dict

    class Config:
        orm_mode = True


class CompareFacesSchema(BaseModel):
    # Note: If we need to allow only SunFi S3 Bucket images
    # regex=r'^https://sunfi-web-assets.s3.amazonaws.com(\/.*?\/)(.*)$')
    first_image_url: Annotated[
        str,
        constr(
            strip_whitespace=True,
            regex=r"^https?://(?:[-\w.]|(?:%[\da-fA-F]{2}))+/(?:(?:[-\w./])|(?:%[\da-fA-F]{2}))+$",
        ),
    ]
    second_image_url: Annotated[
        str,
        constr(
            strip_whitespace=True,
            regex=r"^https?://(?:[-\w.]|(?:%[\da-fA-F]{2}))+/(?:(?:[-\w./])|(?:%[\da-fA-F]{2}))+$",
        ),
    ]


class DetectLivenessSchema(BaseModel):
    image_url: Annotated[
        str,
        constr(
            strip_whitespace=True,
            regex=r"^https?://(?:[-\w.]|(?:%[\da-fA-F]{2}))+/(?:(?:[-\w./])|(?:%[\da-fA-F]{2}))+$",
        ),
    ]
