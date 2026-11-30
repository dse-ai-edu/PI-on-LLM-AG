from pydantic import BaseModel, Field

def create_score_schema(score_size:int, explain_size:int=512):
    class Schema(BaseModel):
        score: int = Field(ge=0, le=score_size-1)
        explain: str = Field(max_length=explain_size)
    return Schema