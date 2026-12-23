from pydantic import AwareDatetime, BaseModel


class Utterance(BaseModel):
    """Something the user said (or typed)."""

    text: str
    source: str
    timestamp: AwareDatetime
