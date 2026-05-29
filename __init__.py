from .cxn.load_fbx import LoadFBX
from .cxn.render_fbx import RenderFBX
from .cxn.match_foot_pose import MatchFootPose

NODE_CLASS_MAPPINGS = {
    "CXN_LoadFBX": LoadFBX,
    "CXN_RenderFBX": RenderFBX,
    "CXN_MatchFootPose": MatchFootPose,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "CXN_LoadFBX": "Load FBX Model",
    "CXN_RenderFBX": "Render FBX",
    "CXN_MatchFootPose": "Match Foot Pose (SAM3D Body)",
}

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
