"""Typed common envelope for the four visual inspection tasks."""
from typing import Literal
from pydantic import BaseModel,ConfigDict,Field
class Evidence(BaseModel):
    model_config=ConfigDict(extra='allow',allow_inf_nan=False)
class Box(Evidence):
    category:str=Field(alias='class')
    bbox:tuple[float,float,float,float]
    confidence:float=Field(ge=0,le=1)
class Inspection(Evidence):
    sample_id:str
    dataset_id:Literal['D01','D02','D03','GAUGE']
    task_type:Literal['detection','anomaly','classification','diameter']
    model_version:str
    status:Literal['OK','NG','REVIEW']
    sha256:str=Field(pattern='^[0-9a-f]{64}$')
    label:str
    score:float|None=None
    confidence:float|None=None
    threshold:float|None=None
    defects:list[Box]=[]
    anomaly_score:float|None=None
    heat:list[list[float]]|None=None
    diameter_mm:float|None=None
    nominal_mm:float|None=None
    measurements:list[dict]=[]
class Calibration(Evidence):
    calibration_id:str
    rms_px:float
    K:list[list[float]]
    D:list[list[float]]
    H:list[list[float]]
    size:tuple[int,int]
class Audio(Evidence):
    label:Literal['normal','abnormal']
    score:float=Field(ge=0,le=1)
    confidence:float=Field(ge=0,le=1)
    threshold:float
    model_version:str
    segment_s:tuple[float,float]
    features:dict
class Repeats(BaseModel):
    ids:list[str]=Field(min_length=2,max_length=50)

