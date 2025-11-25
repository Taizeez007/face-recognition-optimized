from typing import Optional

from pydantic import BaseModel


class NotesSchema(BaseModel):
    quality_score: int
    speed_score: int
    local_support_score: int
    remote_monitoring_score: int


class SummarizationSchema(BaseModel):
    notes: NotesSchema
    use_t5: Optional[bool] = False
