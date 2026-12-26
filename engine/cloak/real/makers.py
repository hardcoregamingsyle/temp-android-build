"""Who made which finder, and what it grew out of: an AI never practised on may still be a near relative of one that was."""

# Which finders have something in common: their makers, or the ready-made reader they start from. "Never met" is only
# said of one that shares neither with a practised one: silueta is a shrunken copy of u2net and falls with it, which
# made an earlier "never met" number look too good.
MAKERS = {name: maker for maker, names in {
    "U-2-Net and its successors": ("u2netp", "u2net", "silueta", "u2net_human", "isnet", "ormbg"),
    "Google": ("g_selfie", "g_parts", "g_deeplab", "g_touch", "google tap"),
    "torchvision": ("lraspp", "deeplab_mobile", "deeplab_r50"),
    "start from Swin": ("inspyrenet", "ben2", "birefnet"),
    "start from DINOv2": ("eomt", "rfdetr"),
}.items() for name in names}
MARKS = {"met": "", "related": "~", "never met": "*"}


def standing(name, practised):
    """How a finder stands to those a picture was practised on: "met", "related" (see MAKERS) or "never met"."""
    if name in practised:
        return "met"
    return "related" if name in MAKERS and MAKERS[name] in {MAKERS.get(p) for p in practised} else "never met"
