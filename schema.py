# from pydantic import BaseModel

# class QueryRequest(BaseModel):
#     question: str
#     top_k: int = 3

# class SourceChunk(BaseModel):
#     source: str
#     score: float
#     text: str

# class QueryResponse(BaseModel):
#     answer: str
#     sources: list[SourceChunk]

from pydantic import BaseModel, Field


class QueryRequest(BaseModel):
    question: str
    top_k: int = Field(default=3, ge=1, le=20)


class SourceChunk(BaseModel):
    source: str
    score: float
    text: str


class QueryResponse(BaseModel):
    answer: str
    sources: list[SourceChunk]
