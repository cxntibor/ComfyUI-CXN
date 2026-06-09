try:
    from .cxn.load_fbx import LoadFBX
    from .cxn.render_fbx import RenderFBX
    from .cxn.match_foot_pose import MatchFootPose
    from .cxn.image_difference import ImageDifference

    NODE_CLASS_MAPPINGS = {
        "CXN_LoadFBX": LoadFBX,
        "CXN_RenderFBX": RenderFBX,
        "CXN_MatchFootPose": MatchFootPose,
        "CXN_ImageDifference": ImageDifference,
    }

    NODE_DISPLAY_NAME_MAPPINGS = {
        "CXN_LoadFBX": "Load FBX Model",
        "CXN_RenderFBX": "Render FBX",
        "CXN_MatchFootPose": "Match Foot Pose (SAM3D Body)",
        "CXN_ImageDifference": "CXN Image Difference",
    }
except ImportError:
    # Loaded outside ComfyUI (e.g. during pytest); relative imports won't work.
    NODE_CLASS_MAPPINGS = {}
    NODE_DISPLAY_NAME_MAPPINGS = {}

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
