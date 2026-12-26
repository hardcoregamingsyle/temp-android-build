"""Fetches picture readers: AIs that read a photo instead of cutting something out of it (engine/cloak/real/readers.py).

    python3 -I ci/get_readers.py <folder>

Openly licensed (Apache 2.0): two of Meta's Perception Encoder family, Google's SigLIP 2, Meta's DINOv2, all in the
small size. Each must match its published checksum. Runs on GitHub's machines only.
"""
import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location("get_models", Path(__file__).with_name("get_models.py"))
get = importlib.util.module_from_spec(spec)
spec.loader.exec_module(get)

get.INSIDE, get.CODE = [], {}
get.WEIGHTS = {f"readers/{name}.safetensors": (f"{get.HF}/timm/{where}/resolve/{version}/model.safetensors", f"sha256:{numbers}") for name, where, version, numbers in (
    ("pe_spatial", "vit_pe_spatial_base_patch16_512.fb", "53267ce15082ad3e246bc5b70adc6da5f9819a70", "aa56bd9f500f5c5dc3ae1daf9c600c3cd1c347baaf92047ba5ed9db2d53778ab"),
    ("pe_core", "vit_pe_core_base_patch16_224.fb", "0f9fb1eea04d135faa1f15af05734fb996fcaf94", "802a8c86fed61c32573767f5b64c2476151fdb5c36f1ec0f2c9d0540c075530c"),
    ("siglip2", "vit_base_patch16_siglip_512.v2_webli", "3c4b2d3989d7cfae00a09fff172c0a6cf8cbb32a", "dc3df9f40f64583d3f037fd8f08bf55768f520f3ee7db954d965f55f8b2ac7a2"),
    ("dinov2", "vit_base_patch14_reg4_dinov2.lvd142m", "3b06466a5548c52b8b98822e1390987695fcbf82", "c24ecfb4a1d8ca79193f6b9efcffc461872a09ddac43a0931357e4802931a006"),
)}
get.main()
