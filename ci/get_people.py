"""Fetches finders of people: small AIs that look for a person, not for "the main thing".

    python3 -I ci/get_people.py <folder>

The noise is practised on the first group; the second group only judges. Each comes from its
makers' own page (MODNet: the ready-to-run copy on Hugging Face) and must match its checksum.
torchvision writes the start of the checksum into the file name. Runs on GitHub's machines only.
"""
import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location("get_models", Path(__file__).with_name("get_models.py"))
get = importlib.util.module_from_spec(spec)
spec.loader.exec_module(get)

VISION = "https://download.pytorch.org/models"
get.INSIDE, get.CODE = [], {}
get.WEIGHTS = {
    "people/lraspp_mobilenet_v3_large-d234d4ea.pth": (f"{VISION}/lraspp_mobilenet_v3_large-d234d4ea.pth", "sha256:d234d4ea"),
    "people/deeplabv3_mobilenet_v3_large-fc3c493d.pth": (f"{VISION}/deeplabv3_mobilenet_v3_large-fc3c493d.pth", "sha256:fc3c493d"),
    "people/deeplabv3_resnet50_coco-cd0a2569.pth": (f"{VISION}/deeplabv3_resnet50_coco-cd0a2569.pth", "sha256:cd0a2569"),
    "people/ormbg.pth": (f"{get.HF}/schirrmacher/ormbg/resolve/6253b318240ef7a8670017b88d242f9f87f5abeb/models/ormbg.pth",
                         "sha256:a82310f5504d71b020efdf317c5df6ec40aabfba0caee39a8cfc8a9e07a46de8"),
    "people/magic_touch.tflite": ("https://storage.googleapis.com/mediapipe-models/interactive_segmenter/magic_touch/float32/1/magic_touch.tflite",
                                  "md5:3b1295f91561c13956cb422f714e2d07"),
    # these two only judge
    "people/modnet.onnx": (f"{get.HF}/Xenova/modnet/resolve/main/onnx/model.onnx",
                           "sha256:07c308cf0fc7e6e8b2065a12ed7fc07e1de8febb7dc7839d7b7f15dd66584df9"),
    "people/human_segmentation_pphumanseg_2023mar.onnx": (
        "https://github.com/opencv/opencv_zoo/raw/main/models/human_segmentation_pphumanseg/human_segmentation_pphumanseg_2023mar.onnx",
        "sha256:552d8a984054e59b5d773d24b9b12022b22046ceb2bbc4c9aaeaceb36a9ddf24"),
}
get.main()
