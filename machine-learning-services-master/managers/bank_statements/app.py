import json
import os
import requests
import uuid
from utils.files import FilesHelper
from typing import Optional
from .gtbank import GTBankStatementAnalysis
import tabula
import logging
import pandas as pd

class BankStatement:
    def __init__(self, file_url, bank_code):
        self.file_url = file_url
        file_properties = FilesHelper.get_file_url_properties(file_url)
        self.file_extension = file_properties.get("extension")
        
        file_info = self._download_file()
        self._file_response = file_info["response"]
        self.file_name = file_info["name"]
        self.file_size = file_info["size"]
        self._bank_code = bank_code
        
        # Fetch the Banks
        self._fetch_banks()
        self.bank = self._get_bank(bank_code)
    
    def _download_file(self):
        # Download the file from upstream
        try:
            response = requests.get(self.file_url)
            file_name = response.headers.get("Content-Disposition")
            if file_name:
                file_name = file_name.split("filename=")[-1].strip('";')

            # Get the file size from the response headers
            file_size = response.headers.get("Content-Length")
            return dict(response=response, name=file_name, size=file_size)
        except Exception:
            # Raise that we could not download the file
            pass
    
    def _write_file_response_to_local(self, local_file_path):
        # Download File from URL....
        with open(local_file_path, "wb") as file:
            file.write(self._file_response.content)
        return file
    
    def _prepare_pdf_document(self):
        # Is it a bank statement
        pass
    
    def _prepare_excel_document(self):
        # Is it a bank statement
        pass
    
    
    def _fetch_banks(self):
        with open("banks.json", "r") as file:
            json_data = json.load(file)
        self._banks = json_data
        
    def _get_bank(self, bank_code):
        return next((bank for bank in self._banks if bank["code"] == bank_code), {})
        
    
    def analyse(self):
        # Write file to a local path
        local_file_path = f"encrypted-{uuid.uuid4().hex}.{self.file_extension}"
        bank_file = self._write_file_response_to_local(local_file_path)

        
        
        if self.file_extension == "pdf":
            df = tabula.read_pdf(local_file_path, pages='all')
            excel_file = "output_excel.xlsx"
            
            with pd.ExcelWriter(excel_file) as writer:
                for i, table in enumerate(df):
                    table.to_excel(writer, sheet_name=f"Sheet{i+1}", index=False)
                    table.to_json()
        
        
        raw_data = []
        
        # prepare the document which should confirm it as a bank statement
        prepare_document_mapper = {
            "PDF": self._prepare_pdf_document(bank_file),
            "XLS": self._prepare_excel_document(bank_file)
        }
        if not prepare_document_mapper[self.file_extension.upper()]():
            # raise exception of something wrong with document
            pass
        
        # Attributes of method
        bank_processor_mapper = {
            "058": GTBankStatementAnalysis
        }
        
        bank_processor_mapper[self.bank["code"]](raw_data)
        transactions = []
        statement_period = ""
        account_name = ""
        account_no = ""
        summary = {
            
        }
        
        
        # Remove file from local path
        os.remove(local_file_path)
        pass





# Set the logging level for the PDFBox library
logging.getLogger("pdfbox").setLevel(logging.ERROR)

def get_excel():
    pdf_file = "bank_statement.pdf"
    excel_file = "output_excel.xlsx"

    import pdb ; pdb.set_trace()
    df = tabula.read_pdf(pdf_file, pages='all')

    with pd.ExcelWriter(excel_file) as writer:
        for i, table in enumerate(df):
            table.to_excel(writer, sheet_name=f"Sheet{i+1}", index=False)
    
    