import os
from urllib.parse import urlparse
import requests
import uuid
import base64


class FilesHelper:
    
    classmethod
    def get_file_url_properties(cls, file_url):
        # Extract the path from the file URL
        path = urlparse(file_url).path

        # Get the file extension from the path
        file_extension = os.path.splitext(path)[1]

        # Remove the leading dot from the extension
        file_extension = file_extension.lstrip(".")
        
        return dict(
            extension=file_extension
        )
        
    @classmethod
    def download_file(cls, file_url):
        response = requests.get(file_url)
        if response.status_code == 200:
            # Extract the file name from the URL
            file_name = str(uuid.uuid4().hex) + file_url.split("/")[-1]
            with open(file_name, "wb") as file:
                file.write(response.content)
        else:
            # File not found
            raise Exception(f"Image url: {file_url} not found")
        return file_name

    @classmethod
    def download_file_to_base64(cls, url):
        try:
            response = requests.get(url)
            if response.status_code == 200:
                # Convert the image content to a Base64 string
                base64_string = base64.b64encode(response.content).decode('utf-8')
                return base64_string
            else:
                # File not found
                raise Exception(f"Image url: {url} not found")
        except Exception as e:
            raise Exception(f"An error occured when processing the file: {url}")

