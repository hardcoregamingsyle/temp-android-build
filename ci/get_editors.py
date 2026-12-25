"""Fetches the photo readers of openly licensed AI picture editors and animators (MIT and Apache-2.0).

    python3 -I ci/get_editors.py <folder> [wan]

Only the small part that reads a photo in and paints it back, not the tools themselves: nothing can be
edited or animated with these files. Makers' own pages, fixed versions, checksums. Runs on GitHub's
machines only; nothing fetched here is put in the repository. "wan" also fetches the reader of the Wan
animators, to see whether it is the same as Qwen's.
"""
import importlib.util
import sys
from pathlib import Path

spec = importlib.util.spec_from_file_location("get_models", Path(__file__).with_name("get_models.py"))
get = importlib.util.module_from_spec(spec)
spec.loader.exec_module(get)

# name: (where, checksum of the numbers, checksum of the building plan)
READERS = {
    "sd": ("stabilityai/sd-vae-ft-mse/resolve/31f26fdeee1355a5c34592e401dd41e45d25a493/",
        "sha256:a1d993488569e928462932c8c38a0760b874d166399b14414135bd9c42df5815", "sha256:92d3dfb746fca211a2c9e019e285f8597412211728dce3c5bcf4eda0f2d62e7e"),
    "sdxl": ("madebyollin/sdxl-vae-fp16-fix/resolve/207b116dae70ace3637169f1ddd2434b91b3a8cd/",
        "sha256:1b909373b28f2137098b0fd9dbc6f97f8410854f31f84ddc9fa04b077b0ace2c", "sha256:f18b16fa4381c90ab44a3d7abd2e90afd05a2c31b8ca69998bc93c6453aeb7b7"),
    "flux1": ("Tongyi-MAI/Z-Image-Turbo/resolve/f332072aa78be7aecdf3ee76d5c247082da564a6/vae/",
        "sha256:f5b59a26851551b67ae1fe58d32e76486e1e812def4696a4bea97f16604d40a3", "sha256:e80af1e64a71883a9d10c3159d2e493e5934508da57852f6a180ae6ae63b14bd"),
    "flux2": ("black-forest-labs/FLUX.2-klein-4B/resolve/e7b7dc27f91deacad38e78976d1f2b499d76a294/vae/",
        "sha256:ca70d2202afe6415bdbcb8793ba8cd99fd159cfe6192381504d6c4d3036e0f04", "sha256:0d6dfb69ae95a5e2ac9836284bbb63d8b38ce67b25ba2dff380752b2a10ab948"),
    "qwen": ("Qwen/Qwen-Image/resolve/75e0b4be04f60ec59a75f475837eced720f823b6/vae/",
        "sha256:0c8bc8b758c649abef9ea407b95408389a3b2f610d0d10fcb054fe171d0a8344", "sha256:e4e61b7553f930e9eabf8935f0a77e6d004cc3ee67a601a56ef03cc41ccada68"),
    "wan": ("Wan-AI/Wan2.1-I2V-14B-480P-Diffusers/resolve/b184e23a8a16b20f108f727c902e769e873ffc73/vae/",
        "sha256:d6e524b3fffede1787a74e81b30976dce5400c4439ba64222168e607ed19e793", "sha256:f0c1cc1d7decb5badc384f54691746a27a9aeff49f7ebca974e583389342d527"),
}
if "wan" not in sys.argv[2:]:
    del READERS["wan"]
get.INSIDE, get.CODE = [], {}
get.WEIGHTS = {}
for name, (where, numbers, plan) in READERS.items():
    get.WEIGHTS[f"editors/{name}/model.safetensors"] = (f"{get.HF}/{where}diffusion_pytorch_model.safetensors", numbers)
    get.WEIGHTS[f"editors/{name}/config.json"] = (f"{get.HF}/{where}config.json", plan)
get.main()
