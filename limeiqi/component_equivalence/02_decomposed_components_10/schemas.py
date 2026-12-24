"""4 阶段 11 维度拆解 harness 的 pydantic schema。

与 prompts/ 下的三个提示词一一对应；数值等价验证所需的字段
（weight_mapping / input_spec / output_spec / forward_mappings）全部结构化。
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

# ---------------- explore ----------------

STAGES = Literal["preprocessing", "encoding", "architecture", "optimization"]


class Mechanism(BaseModel):
    name: str
    source_location: str = ""
    description: str
    stage: str = ""
    dimension: str = ""
    input_spec: str = ""
    output_spec: str = ""
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)


class ExploreOutput(BaseModel):
    mechanisms: list[Mechanism] = Field(default_factory=list)
    forward_walkthrough: str = ""
    summary: str = ""


# ---------------- planner ----------------

class PlannedComponent(BaseModel):
    name: str
    dimension: str = ""
    source_location: str = ""
    input_spec: str = ""
    output_spec: str = ""
    weight_source: list[str] = Field(default_factory=list)
    rationale: str = ""


class Disposition(BaseModel):
    name: str
    disposition: Literal["implement_new", "merge_into", "reject_glue"]
    target: str = ""
    reason: str = ""


class PlanStep(BaseModel):
    order: int
    component: str
    input_from: str = ""
    output_to: str = ""
    note: str = ""


class RejectedItem(BaseModel):
    name: str
    reason: str = ""


class PlannerOutput(BaseModel):
    components: list[PlannedComponent] = Field(default_factory=list)
    dispositions: list[Disposition] = Field(default_factory=list)
    forward_plan: list[PlanStep] = Field(default_factory=list)
    rejected: list[RejectedItem] = Field(default_factory=list)
    summary: str = ""


# ---------------- decomposer ----------------

class FileSpec(BaseModel):
    path: str
    content: str


class ComponentArtifact(BaseModel):
    name: str
    class_name: str = ""
    dimension: str = ""
    files: list[str] = Field(default_factory=list)
    source_location: str = ""
    input_spec: str = ""
    output_spec: str = ""
    weight_mapping: dict[str, str] = Field(default_factory=dict)
    adapter_notes: list[str] = Field(default_factory=list)
    rationale: str = ""


class AssemblyStep(BaseModel):
    order: int
    component: str
    input: str = ""
    output: str = ""
    adapter_note: str = ""


class DecomposerOutput(BaseModel):
    files: list[FileSpec] = Field(default_factory=list)
    components: list[ComponentArtifact] = Field(default_factory=list)
    forward_mappings: list[AssemblyStep] = Field(default_factory=list)
    notes: str = ""
