from typing import Literal
from pydantic import BaseModel,ConfigDict,Field

class Strict(BaseModel):
    model_config=ConfigDict(extra='forbid',allow_inf_nan=False,strict=True)

class Job(Strict):
    dataset_id: Literal['D01','D02','D03','D04','D05']
    model_version: str=Field(min_length=1,max_length=100)
    variant: Literal['baseline','control','pilot']='baseline'
    scope: Literal['candidate','formal','test','extended']='candidate'
    parameters: dict[str,float|int]=Field(default_factory=dict,strict=True)
    case_ids:list[str]|None=Field(default=None,min_length=1,max_length=5000)

class Review(Strict):
    reviewer:str=Field(min_length=1,max_length=80)
    notes:str=Field(min_length=1,max_length=1500)
    decision:Literal['approved','rejected']
    acknowledged:bool=Field(strict=True)

class ChecklistVote(Strict):
    reviewer:str=Field(min_length=1,max_length=80)
    decision:Literal['approved','returned']
    notes:str=Field(min_length=1,max_length=1500)
    evidence:str=Field(min_length=1,max_length=700)
    acknowledged:bool=Field(strict=True)
    modified:bool=Field(strict=True)
    prior:str=Field(default='',max_length=1500)
    updated:str=Field(default='',max_length=1500)

class Comment(Strict):
    reviewer:str=Field(min_length=1,max_length=80)
    conclusion:str=Field(min_length=1,max_length=3000)
