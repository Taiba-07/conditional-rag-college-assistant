#so now we ae vrating a grph
#first thing you create isa state

import os

#1)using typed DICT(coomon approach)

from typing import TypedDict

class state(TypedDict):
    topic:str
    summary:str
    score:int

#2)Pydantic approach
#it is good at data validation and type checking at runtime

from pydantic import BaseModel ,field_validator

class State(BaseModel):
    topic :str
    summary:str =""
    score: int

    @field_validator
    def score_positive(cls,v):
        if v<0:
            raise ValueError("score must be positive")
        return v

#pythn dataclasses
#std dataclass sued rarely

from dataclasses import dataclass

@dataclass
class State:



    topic:str
    summary:str=""
    score:int=0

        
