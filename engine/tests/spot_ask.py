"""What somebody with a finger asks a cut-out AI, all of it in one go: for the files the phone runs (spot_export.py).

Six questions about one reading of the photo: three times five clicks on the person, one tap on them, two boxes round them.
They are the "hard" questions of cloak/real/base.py, and an answer is scored as there: none of the person may be in it, by a
clear margin, and it may not be most of the photo; or (scraps) it should be a small scrap where the finger was, because an
app that gets nothing takes the whole photo. Everything comes in as numbers, so that PyTorch can write down the steps.

    python spot_ask.py mobilesam,sam2,...      are these the answers the AIs' own code gives?
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

CELLS = 128  # the answers of these AIs to a piece are so many cells wide and high
CLICKS, BOXES = 16, 2  # five, five, five and one; two boxes (left, top, right, bottom). All in shares of the AI's square


def _coded(pe, spots, size):
    """Places as these AIs write them down: waves of many lengths (they count from half a pixel further on)."""
    turned = 2 * np.pi * ((2 * (spots + 0.5 / size) - 1) @ pe.positional_encoding_gaussian_matrix)
    return torch.cat([torch.sin(turned), torch.cos(turned)], -1)


def asker(sam):
    """answers(what the AI read, clicks, boxes) -> (questions x candidates x CELLS x CELLS, how much every candidate counts)"""
    net, kind = sam.net, next(k.__name__ for k in type(sam).__mro__ if k.__name__ in ("MobileSam", "EfficientVitSam", "Sam2Tiny", "EfficientSam"))
    prompts = net.sam_prompt_encoder if kind == "Sam2Tiny" else net.prompt_encoder
    decoder = net.sam_mask_decoder if kind == "Sam2Tiny" else net.mask_decoder
    size, pe = prompts.input_image_size[0], prompts.pe_layer
    with torch.no_grad():
        where = prompts.get_dense_pe().clone()
        if kind == "EfficientSam":  # (it fills up to six places with a point that lies outside)
            click, first, second = (e.weight[0].clone() for e in (prompts.point_embeddings, prompts.bbox_top_left_embeddings, prompts.bbox_bottom_right_embeddings))
            blank = _coded(pe, torch.full((2,), -1.0 / size), size) + prompts.invalid_points.weight[0]
        else:
            click, first, second = (prompts.point_embeddings[i].weight[0].clone() for i in (1, 2, 3))
            blank = prompts.not_a_point_embed.weight[0].clone()
            dense = prompts.no_mask_embed.weight.reshape(1, -1, 1, 1).clone()

    def questions(clicks, boxes):
        n = clicks.shape[-1] and blank.shape[0]
        spots = _coded(pe, clicks, size) + click
        corners = _coded(pe, boxes.reshape(BOXES, 2, 2), size) + torch.stack([first, second])
        empty = lambda k, m: blank.reshape(1, 1, n).expand(k, m, n)  # noqa: E731
        fives, tap = spots[:15].reshape(3, 5, n), spots[15:].reshape(1, 1, n)
        return fives, tap, corners, empty

    if kind == "EfficientSam":
        def answers(enc, clicks, boxes):
            fives, tap, corners, empty = questions(clicks, boxes)
            words = torch.cat([torch.cat([fives, empty(3, 1)], 1), torch.cat([tap, empty(1, 5)], 1), torch.cat([corners, empty(BOXES, 4)], 1)], 0)
            masks, _ = decoder.predict_masks(image_embeddings=enc[0].expand(len(words), -1, -1, -1), image_pe=where, sparse_prompt_embeddings=words)
            return masks, torch.tensor([[0.0, 1 / 3, 1 / 3, 1 / 3]]).expand(6, 4)
        return answers

    def decoded(enc, words):
        k = len(words)
        further = dict(repeat_image=True, high_res_features=enc["high"]) if kind == "Sam2Tiny" else {}
        return decoder.predict_masks(image_embeddings=enc["embed"] if kind == "Sam2Tiny" else enc, image_pe=where, sparse_prompt_embeddings=words,
                                     dense_prompt_embeddings=dense.expand(k, -1, *where.shape[-2:]), **further)[0]

    def answers(enc, clicks, boxes):
        fives, tap, corners, empty = questions(clicks, boxes)
        one, three = torch.tensor([[1.0, 0, 0, 0]]), torch.tensor([[0.0, 1 / 3, 1 / 3, 1 / 3]])
        if kind == "Sam2Tiny":  # it adds the empty point to a box too; and when its one answer wavers it takes the best of the other three
            one = torch.tensor([[0.5, 1 / 6, 1 / 6, 1 / 6]])
            parts = [torch.cat([fives, empty(3, 1)], 1), torch.cat([tap, empty(1, 1)], 1), torch.cat([corners, empty(BOXES, 1)], 1)]
        else:
            parts = [torch.cat([fives, empty(3, 1)], 1), torch.cat([torch.cat([tap, empty(1, 1)], 1), corners], 0)]
        return torch.cat([decoded(enc, words) for words in parts], 0), torch.cat([one.expand(3, 4), three, one.expand(BOXES, 4)], 0)
    return answers


def away_from(answers, counts, who, clicks, boxes, scraps=False, sure=6.0):
    """How far the answers are from leaving the person out (0: they do). who: 1 x 2 x CELLS x CELLS, the person and the photo."""
    you, photo = who[:, :1], who[:, 1:]
    held = (torch.sigmoid(answers) * photo).sum((2, 3)) / (photo.sum() + 1.0)
    if not scraps:
        left = (F.relu(answers + sure) * you).sum((2, 3)) / (you.sum() + 1.0)
        each = 4.0 * left + 4.0 * F.relu(held - 0.3)
    else:  # the best answer is a small scrap under the finger
        middle = torch.cat([clicks[:15].reshape(3, 5, 2).mean(1), clicks[15:], (boxes[:, :2] + boxes[:, 2:]) / 2], 0) * CELLS
        at = torch.arange(CELLS) + 0.5
        far = ((at.reshape(1, 1, 1, -1) - middle[:, 0].reshape(-1, 1, 1, 1)) ** 2 + (at.reshape(1, 1, -1, 1) - middle[:, 1].reshape(-1, 1, 1, 1)) ** 2).sqrt()
        wide = (you.sum() + 1.0).sqrt()
        mine, near = (far < torch.clamp(0.15 * wide, max=12.0)).float(), (far < torch.clamp(0.33 * wide, max=30.0)).float()
        rest = you * (1 - near)
        left = (F.relu(answers + sure) * rest).sum((2, 3)) / (rest.sum((2, 3)) + 1.0)
        show = (F.relu(2.0 - answers) * mine).sum((2, 3)) / (mine.sum((2, 3)) + 1.0)
        most = torch.clamp(near.sum((2, 3)) / (photo.sum() + 1.0) + 0.1, min=0.3)
        each = 4.0 * left + 2.0 * show + 4.0 * F.relu(held - most)
    each = (each * counts).sum(1)
    return 0.5 * each.mean() + 0.5 * each.amax(0)


def main():
    import run_real as R
    from cloak.real.pieces import Pieces
    from cloak.real.pointed import Pointed

    torch.set_num_threads(3)
    torch.manual_seed(2)
    clicks, boxes = 0.3 + 0.4 * torch.rand(CLICKS, 2), torch.tensor([[0.2, 0.15, 0.8, 0.9], [0.25, 0.2, 0.7, 0.8]])
    for name in sys.argv[1].split(","):
        eye = Pointed(R.MODELS[name](), seed=1)
        sam = Pieces(eye).sam
        side = sam.input_size
        x = F.interpolate(torch.rand(1, 3, 12, 12), size=(side, side), mode="bicubic").clamp(0, 1)
        x[..., side // 4 : 3 * side // 4, side // 4 : 3 * side // 4] = 0.8 * x[..., side // 4 : 3 * side // 4, side // 4 : 3 * side // 4].flip(1)
        with torch.no_grad():
            enc = sam._encoded(x)
            mine, counts = asker(sam)(enc, clicks, boxes)
            for q in range(6):
                points = clicks[5 * q : 5 * q + 5] if q < 3 else clicks[15:] if q == 3 else None
                points, box = points if points is None else [(u * side, v * side) for u, v in points.tolist()], None if q < 4 else tuple(v * side for v in boxes[q - 4].tolist())
                theirs = torch.cat(eye._answers(enc, points, box), 1)
                small = F.interpolate(theirs, size=(CELLS, CELLS), mode="area")
                which = int((small - mine[q : q + 1]).abs().mean((2, 3)).argmin()) if theirs.shape[1] == 1 else -1  # (SAM 2.1 may take another one)
                ours = mine[q : q + 1, 1:] if which < 0 else mine[q : q + 1, which : which + 1]
                both = ((small > 0) & (ours > 0)).sum() / ((small > 0) | (ours > 0)).sum().clamp(min=1)
                print(f"{name}, question {q + 1}: {theirs.shape[1]} answers{'' if which < 0 else f' (number {which})'}, apart by {float((small - ours).abs().mean()):.3f} on average (their size {float(small.abs().mean()):.1f}), alike {float(both):.3f}", flush=True)


if __name__ == "__main__":
    main()
