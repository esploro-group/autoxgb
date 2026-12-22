"""
Pipeline data models.

Defines the structure for pipelines, steps, and execution runs.
"""

from collections import Counter
from enum import Enum
from typing import Any, Dict, List, Optional
from dataclasses import dataclass, field
from datetime import datetime
import uuid


class StepType(str, Enum):
    """Types of pipeline steps."""

    LOAD_DATA = "load_data"
    PREPROCESS = "preprocess"
    FEATURE_ENGINEERING = "feature_engineering"
    SPLIT_DATA = "split_data"
    TRAIN_MODEL = "train_model"
    EVALUATE = "evaluate"
    EXPLAIN = "explain"
    SAVE_MODEL = "save_model"
    PREDICT = "predict"
    CUSTOM = "custom"


class StepStatus(str, Enum):
    """Status of a pipeline step."""

    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    SKIPPED = "skipped"


class PipelineStatus(str, Enum):
    """Status of a pipeline."""

    DRAFT = "draft"
    READY = "ready"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


@dataclass
class StepResult:
    """Result of a step execution."""

    status: StepStatus
    output: Any = None
    error: Optional[str] = None
    duration_seconds: float = 0.0
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    metrics: Dict[str, Any] = field(default_factory=dict)


@dataclass
class PipelineStep:
    """A single step in a pipeline."""

    id: str
    name: str
    step_type: StepType
    config: Dict[str, Any] = field(default_factory=dict)
    depends_on: List[str] = field(default_factory=list)
    description: str = ""
    optional: bool = False

    # Runtime state
    status: StepStatus = StepStatus.PENDING
    result: Optional[StepResult] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "id": self.id,
            "name": self.name,
            "step_type": self.step_type.value,
            "config": self.config,
            "depends_on": self.depends_on,
            "description": self.description,
            "optional": self.optional,
            "status": self.status.value,
            "result": (
                {
                    "status": self.result.status.value,
                    "output": (
                        str(self.result.output)[:500]
                        if self.result and self.result.output
                        else None
                    ),
                    "error": self.result.error,
                    "duration_seconds": self.result.duration_seconds,
                    "metrics": self.result.metrics,
                }
                if self.result
                else None
            ),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "PipelineStep":
        """Create from dictionary."""
        return cls(
            id=data["id"],
            name=data["name"],
            step_type=StepType(data["step_type"]),
            config=data.get("config", {}),
            depends_on=data.get("depends_on", []),
            description=data.get("description", ""),
            optional=data.get("optional", False),
        )


@dataclass
class Pipeline:
    """A complete pipeline definition."""

    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    name: str = ""
    description: str = ""
    steps: List[PipelineStep] = field(default_factory=list)
    config: Dict[str, Any] = field(default_factory=dict)
    created_at: datetime = field(default_factory=datetime.now)
    updated_at: datetime = field(default_factory=datetime.now)
    status: PipelineStatus = PipelineStatus.DRAFT
    tags: List[str] = field(default_factory=list)

    def add_step(self, step: PipelineStep) -> "Pipeline":
        """Add a step to the pipeline."""
        self.steps.append(step)
        self.updated_at = datetime.now()
        return self

    def remove_step(self, step_id: str) -> "Pipeline":
        """Remove a step from the pipeline."""
        self.steps = [s for s in self.steps if s.id != step_id]
        # Remove from dependencies
        for step in self.steps:
            step.depends_on = [d for d in step.depends_on if d != step_id]
        self.updated_at = datetime.now()
        return self

    def get_step(self, step_id: str) -> Optional[PipelineStep]:
        """Get a step by ID."""
        for step in self.steps:
            if step.id == step_id:
                return step
        return None

    def validate(self) -> List[str]:
        """Validate the pipeline. Returns list of errors."""
        errors = []

        if not self.name:
            errors.append("Pipeline name is required")

        if not self.steps:
            errors.append("Pipeline must have at least one step")

        step_ids = Counter(step.id for step in self.steps)
        for step_id, count in step_ids.items():
            if count > 1:
                errors.append(f"Step id '{step_id}' is used by more than one step")

        for step in self.steps:
            # Check dependencies exist
            for dep_id in step.depends_on:
                if dep_id not in step_ids:
                    errors.append(f"Step '{step.name}' depends on unknown step '{dep_id}'")

            # Check for circular dependencies
            if self._has_circular_dependency(step.id, set()):
                errors.append(f"Circular dependency detected involving step '{step.name}'")

        return errors

    def _has_circular_dependency(self, step_id: str, visited: set) -> bool:
        """Check for circular dependencies."""
        if step_id in visited:
            return True

        step = self.get_step(step_id)
        if not step:
            return False

        visited.add(step_id)
        for dep_id in step.depends_on:
            if self._has_circular_dependency(dep_id, visited.copy()):
                return True

        return False

    def get_execution_order(self) -> List[PipelineStep]:
        """Get steps in execution order (topological sort)."""
        # Build dependency graph
        in_degree = {s.id: len(s.depends_on) for s in self.steps}
        dependents: Dict[str, List[str]] = {s.id: [] for s in self.steps}

        for step in self.steps:
            for dep_id in step.depends_on:
                if dep_id in dependents:
                    dependents[dep_id].append(step.id)

        # Find steps with no dependencies
        queue = [s.id for s in self.steps if in_degree[s.id] == 0]
        order = []

        while queue:
            step_id = queue.pop(0)
            next_step = self.get_step(step_id)
            if next_step:
                order.append(next_step)

            for dependent_id in dependents.get(step_id, []):
                in_degree[dependent_id] -= 1
                if in_degree[dependent_id] == 0:
                    queue.append(dependent_id)

        return order

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "id": self.id,
            "name": self.name,
            "description": self.description,
            "steps": [s.to_dict() for s in self.steps],
            "config": self.config,
            "created_at": self.created_at.isoformat(),
            "updated_at": self.updated_at.isoformat(),
            "status": self.status.value,
            "tags": self.tags,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Pipeline":
        """Create from dictionary."""
        pipeline = cls(
            id=data.get("id", str(uuid.uuid4())),
            name=data["name"],
            description=data.get("description", ""),
            config=data.get("config", {}),
            status=PipelineStatus(data.get("status", "draft")),
            tags=data.get("tags", []),
        )

        if "created_at" in data:
            pipeline.created_at = datetime.fromisoformat(data["created_at"])
        if "updated_at" in data:
            pipeline.updated_at = datetime.fromisoformat(data["updated_at"])

        for step_data in data.get("steps", []):
            pipeline.steps.append(PipelineStep.from_dict(step_data))

        return pipeline


@dataclass
class PipelineRun:
    """A single execution of a pipeline."""

    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    pipeline_id: str = ""
    pipeline_name: str = ""
    status: PipelineStatus = PipelineStatus.RUNNING
    started_at: datetime = field(default_factory=datetime.now)
    completed_at: Optional[datetime] = None
    step_results: Dict[str, StepResult] = field(default_factory=dict)
    context: Dict[str, Any] = field(default_factory=dict)
    error: Optional[str] = None

    @property
    def duration_seconds(self) -> float:
        """Get total duration."""
        if self.completed_at:
            return (self.completed_at - self.started_at).total_seconds()
        return (datetime.now() - self.started_at).total_seconds()

    @property
    def progress(self) -> float:
        """Get progress percentage (0-100)."""
        if not self.step_results:
            return 0.0

        completed = sum(
            1
            for r in self.step_results.values()
            if r.status in (StepStatus.COMPLETED, StepStatus.SKIPPED)
        )
        return (completed / len(self.step_results)) * 100

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "id": self.id,
            "pipeline_id": self.pipeline_id,
            "pipeline_name": self.pipeline_name,
            "status": self.status.value,
            "started_at": self.started_at.isoformat(),
            "completed_at": self.completed_at.isoformat() if self.completed_at else None,
            "duration_seconds": self.duration_seconds,
            "progress": self.progress,
            "step_results": {
                k: {
                    "status": v.status.value,
                    "duration_seconds": v.duration_seconds,
                    "metrics": v.metrics,
                    "error": v.error,
                }
                for k, v in self.step_results.items()
            },
            "error": self.error,
        }
