#!/usr/bin/env python3
"""Build an annotator-only graph: LoadVideo -> depth -> SaveVideo.  No diffusion."""
import json, sys

src, prefix, out = sys.argv[1], sys.argv[2], sys.argv[3]
short = int(sys.argv[4]) if len(sys.argv) > 4 else 576
g = {
    "3":  {"class_type": "LoadVideo", "inputs": {"file": src}},
    "36": {"class_type": "GetVideoComponents", "inputs": {"video": ["3", 0]}},
    "37": {"class_type": "ResizeImageMaskNode", "inputs": {
        "input": ["36", 0], "resize_type": "scale shorter dimension",
        "resize_type.shorter_size": short, "scale_method": "lanczos"}},
    "32": {"class_type": "LoadVideoDepthAnythingModel",
           "inputs": {"model": "video_depth_anything_vits.pth"}},
    "29": {"class_type": "VideoDepthAnythingProcess", "inputs": {
        "vda_model": ["32", 0], "images": ["37", 0], "input_size": 518,
        "max_res": 960, "precision": "fp32"}},
    "33": {"class_type": "VideoDepthAnythingOutput",
           "inputs": {"depths": ["29", 0], "colormap": "gray"}},
    "40": {"class_type": "CreateVideo",
           "inputs": {"images": ["33", 0], "fps": ["36", 2], "bit_depth": 8}},
    "2":  {"class_type": "SaveVideo", "inputs": {
        "video": ["40", 0], "filename_prefix": prefix, "format": "auto", "codec": "auto"}},
}
json.dump(g, open(out, "w"), indent=1)
print("wrote", out)
