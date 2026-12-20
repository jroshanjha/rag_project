from pydantic import BaseModel, Field
# class QueryRequest(BaseModel):
#     question: str
#     top_k: int = Field(default=3, ge=1, le=20)
#     fetch_k: int = Field(default=15, ge=1, le=100)

class SourceChunk(BaseModel):
    source: str
    faiss_score: float
    rerank_score: float
    text: str

class QueryResponse(BaseModel):
    answer: str
    sources: list[SourceChunk]

class ChatTurn(BaseModel):
    role: str
    content: str

class QueryRequest(BaseModel):
    question: str
    history: list[ChatTurn] = []
    top_k: int = 3
    fetch_k: int = 15