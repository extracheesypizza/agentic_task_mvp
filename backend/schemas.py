"""Accept only fields used to explain the document. Discard arbitrary metadata."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class DocumentFields(BaseModel):
    model_config = ConfigDict(
        strict=True, extra="ignore", allow_inf_nan=False, str_max_length=256,
    )


class Finding(DocumentFields):
    parameter: str = Field(min_length=1, pattern=r"\S")
    value: str | int | float | None = None
    unit: str | None = None
    reference_range: str | None = None
    status: Literal[
        "below_normal", "normal", "above_normal", "unknown", "critical", "unreadable"
    ] | None = "unknown"


class Medication(DocumentFields):
    name: str = Field(min_length=1, pattern=r"\S")
    dosage: str | None = None
    frequency: str | None = None


class Extraction(DocumentFields):
    document_type: Literal["lab_result", "prescription", "discharge_summary", "unreadable", "other"]
    findings: list[Finding] = Field(default_factory=list, max_length=50)
    medications: list[Medication] = Field(default_factory=list, max_length=25)

    @field_validator("findings", "medications", mode="before")
    @classmethod
    def normalize_absent_lists(cls, value):
        return [] if value is None else value

    @model_validator(mode="after")
    def require_usable_result(self):
        if self.document_type == "unreadable":
            if self.findings or self.medications:
                raise ValueError("Unreadable documents must not contain extracted results")
        elif not (self.findings or self.medications):
            raise ValueError("Extraction contains no findings or medications")
        return self
