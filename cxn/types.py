from dataclasses import dataclass, field
from typing import List

import trimesh
from PIL import Image

MODEL_3D = "MODEL_3D"


@dataclass
class Model3D:
    scene: trimesh.Scene
    source_path: str
    textures: List[Image.Image] = field(default_factory=list)
