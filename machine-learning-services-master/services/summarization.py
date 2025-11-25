from dataclasses import dataclass
from enum import IntEnum
from typing import Dict, Optional

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from schemas.summarization import NotesSchema


class OEMRating(IntEnum):
    EXCELLENT = 5
    GOOD = 4
    AVERAGE = 3
    BELOW_AVERAGE = 2
    POOR = 1


@dataclass
class OEMNotes:
    quality_note: OEMRating
    speed_note: OEMRating
    local_support_note: OEMRating
    remote_monitoring_note: OEMRating


class SummarizationService:
    _instance = None

    @classmethod
    def get_instance(cls):
        """
        Get singleton instance of SummarizationService.
        """
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def __init__(self, model_name: str = "google/flan-t5-large"):
        """
        Initialize T5 summarization model.

        Args:
            model_name: Hugging Face T5 model identifier
        """
        self.model_name = model_name
        self.model = None
        self.tokenizer = None
        self.device = None

    def _initialize_model(self):
        """
        Lazy initialization of the T5 model
        """
        if not self.model:
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self.model = AutoModelForSeq2SeqLM.from_pretrained(self.model_name)
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            self.model.to(self.device)

    @staticmethod
    def _get_quality_summary(rating: OEMRating) -> str:
        summaries = {
            OEMRating.EXCELLENT: "The manufacturer demonstrates excellent quality control with proactive issue management",
            OEMRating.GOOD: "The manufacturer shows good quality control and anticipates potential issues",
            OEMRating.AVERAGE: "The manufacturer maintains adequate quality control",
            OEMRating.BELOW_AVERAGE: "The manufacturer's quality control is inconsistent",
            OEMRating.POOR: "The manufacturer lacks proper quality control procedures",
        }
        return summaries[rating]

    @staticmethod
    def _get_speed_summary(rating: OEMRating) -> str:
        summaries = {
            OEMRating.EXCELLENT: "with most issues resolved within one week",
            OEMRating.GOOD: "with typical resolution times of 1.5 weeks",
            OEMRating.AVERAGE: "though resolution times extend to about 2 weeks",
            OEMRating.BELOW_AVERAGE: "but resolution times often stretch to 3 weeks",
            OEMRating.POOR: "and resolution times frequently exceed 4 weeks",
        }
        return summaries[rating]

    @staticmethod
    def _get_support_summary(rating: OEMRating) -> str:
        summaries = {
            OEMRating.EXCELLENT: "The company is financially robust with strong long-term viability",
            OEMRating.GOOD: "The company is well-funded with good 5+ year prospects",
            OEMRating.AVERAGE: "The company's financial stability suggests moderate 5-year viability",
            OEMRating.BELOW_AVERAGE: "The company's financial position raises concerns about long-term viability",
            OEMRating.POOR: "The company's financial constraints limit viability beyond 2 years",
        }
        return summaries[rating]

    @staticmethod
    def _get_monitoring_summary(rating: OEMRating) -> str:
        summaries = {
            OEMRating.EXCELLENT: "Their monitoring system is comprehensive, featuring an excellent mobile app",
            OEMRating.GOOD: "They provide reliable monitoring through a functional mobile app",
            OEMRating.AVERAGE: "They offer basic monitoring capabilities without mobile access",
            OEMRating.BELOW_AVERAGE: "Their monitoring capabilities are limited with no mobile access",
            OEMRating.POOR: "They lack adequate monitoring capabilities",
        }
        return summaries[rating]

    @classmethod
    def humanise_notes(cls, notes: OEMNotes) -> str:
        """
        Create a humanized summary based on OEM ratings.

        Args:
            notes: OEMNotes dataclass containing ratings

        Returns:
            Formatted summary string
        """
        quality = cls._get_quality_summary(notes.quality_note)
        speed = cls._get_speed_summary(notes.speed_note)
        support = cls._get_support_summary(notes.local_support_note)
        monitoring = cls._get_monitoring_summary(notes.remote_monitoring_note)

        return f"{quality}, {speed}. {monitoring}. {support}."

    def summarize_notes(
        self,
        notes: NotesSchema,
        max_length: int = 150,
        min_length: int = 20,
        num_beams: int = 4,
        temperature: float = 1.2,
        use_t5: bool = True,
    ) -> Optional[str]:
        """
        Summarize dictionary of notes using T5.

        Args:
            notes: Dictionary of notes to summarize
            max_length: Maximum length of summary
            min_length: Minimum length of summary
            num_beams: Number of beams for beam search
            temperature: Temperature for sampling
            use_t5: Flag to use T5 model or not

        Returns:
            Paraphrased summary or None if error occurs
        """
        notes = OEMNotes(
            quality_note=OEMRating(notes.quality_score),
            speed_note=OEMRating(notes.speed_score),
            local_support_note=OEMRating(notes.local_support_score),
            remote_monitoring_note=OEMRating(notes.remote_monitoring_score),
        )

        humanised_notes = self.humanise_notes(notes)

        if not use_t5:
            return humanised_notes

        self._initialize_model()
        input_text = f"paraphrase: {humanised_notes}"

        inputs = self.tokenizer(input_text, return_tensors="pt", max_length=100, truncation=True).to(self.device)

        outputs = self.model.generate(
            inputs.input_ids,
            max_length=max_length,
            min_length=min_length,
            num_beams=num_beams,
            temperature=temperature,
            do_sample=True,
            no_repeat_ngram_size=2,
        )

        return self.tokenizer.decode(outputs[0], skip_special_tokens=True)
