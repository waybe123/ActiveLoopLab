"""Custom exception hierarchy for ActiveLoopLab."""


class ActiveLoopError(Exception):
    """Base exception for all ActiveLoopLab errors."""


class DatasetValidationError(ActiveLoopError):
    """Raised when input dataset validation, schema, or size constraints fail."""


class DataLeakageError(ActiveLoopError):
    """Raised when an operation attempts unauthorized access to hidden labels or test splits."""


class ModelCapabilityError(ActiveLoopError):
    """Raised when a model adapter lacks a capability required by an acquisition strategy."""


class BudgetExceededError(ActiveLoopError):
    """Raised when an annotation or acquisition operation exceeds the configured budget."""


class AnnotationError(ActiveLoopError):
    """Raised when annotation import, export, or validation fails."""


class SerializationError(ActiveLoopError):
    """Raised when model or experiment serialization/deserialization or checksum verification fails."""
