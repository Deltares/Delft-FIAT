"""Settings for the variables of the input datasets."""

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
)

from fiat.util import REDUCE, REDUCERS

__all__ = ["GridVariable", "Variable"]


class Variable(BaseModel):
    """Base settings for a variable of an input dataset."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(
        default=...,
        description="Name of the variable in the dataset.",
    )


class GridVariable(Variable):
    """Base settings for a grid variable (layer) of an input dataset."""

    nodata: float | None = Field(
        default=None, description="Nodata value of the variable, if not set in the file"
    )

    reduce: str | dict[str, str | int] | None = Field(
        default=None,
        description="How to reduce the non-spatial dimensions (e.g. time) of the \
variable: a reducer ('max', 'min', 'mean', 'sum' or 'median') for all of them, or \
a reducer or an index per dimension.",
    )

    # Validator(s)
    @field_validator(REDUCE, mode="after")
    @classmethod
    def validate_reduce(cls, value: str | dict[str, str | int] | None):
        """Validate the reducer name(s)."""
        if value is None:
            return value
        items = [value] if isinstance(value, str) else value.values()
        for item in items:
            if isinstance(item, str) and item not in REDUCERS:
                raise ValueError(
                    f"Reducer invalid: '{item}', chose from {REDUCERS} or an index",
                )
        return value
