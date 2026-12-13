"""v2.2 text sets (protocol Part III; written 2 Dec 2026 before any v2.2 training or evaluation).

AUG  : extra training phrasings, orientation statements and prompt wrappers (used ONLY for training, v2.2 and LoRA alike).
PROS : prospective test phrasings, orientation statements and wrappers. Never used for training or development.
Neither set reuses any sentence of the v1/v2 TRAIN or HELD template sets in arpm/qa.py.

retext(item, rng, tset, p_wrap) rewrites the question/prompt of an item produced by qa.make_item. The slice, pair,
relation, declared orientation, frame, answer format and label are unchanged, so the geometry is identical.
Swapped phrasings name the object first and use the inverse relation (same proposition).
"""
from .qa import CONTEXT, CONTEXT_MRI, FMT

T_AUG = {
    "image": {
        "left": ["Does the {a} appear to the left of the {b} in this image?", "Is the {a} situated left of the {b} on the image?",
                 "Does the {b} appear to the right of the {a} in this image?"],
        "right": ["Does the {a} appear to the right of the {b} in this image?", "Is the {a} situated right of the {b} on the image?",
                  "Does the {b} appear to the left of the {a} in this image?"],
        "above": ["Does the {a} appear above the {b} in this image?", "Is the {a} situated higher up in the image than the {b}?",
                  "Does the {b} appear below the {a} in this image?"],
        "below": ["Does the {a} appear below the {b} in this image?", "Is the {a} situated lower down in the image than the {b}?",
                  "Does the {b} appear above the {a} in this image?"],
    },
    "patient": {
        "patient_right": ["Does the {a} lie on the patient's right relative to the {b}?", "Is the {a} closer to the patient's right side than the {b}?",
                          "Is the {b} closer to the patient's left side than the {a}?"],
        "patient_left": ["Does the {a} lie on the patient's left relative to the {b}?", "Is the {a} closer to the patient's left side than the {b}?",
                         "Is the {b} closer to the patient's right side than the {a}?"],
        "anterior": ["Is the {a} in front of the {b} anatomically?", "Does the {a} sit more anteriorly than the {b}?",
                     "Does the {b} sit more posteriorly than the {a}?"],
        "posterior": ["Is the {a} behind the {b} anatomically?", "Does the {a} sit more posteriorly than the {b}?",
                      "Does the {b} sit more anteriorly than the {a}?"],
        "superior": ["Is the {a} located higher in the body than the {b}?", "Does the {a} sit more superiorly than the {b}?",
                     "Does the {b} sit more inferiorly than the {a}?"],
        "inferior": ["Is the {a} located lower in the body than the {b}?", "Does the {a} sit more inferiorly than the {b}?",
                     "Does the {b} sit more superiorly than the {a}?"],
    },
}
T_PROS = {
    "image": {
        "left": ["Would you say the {a} is displayed to the left of the {b}?", "Relative to the {b}, is the {a} shown on the left-hand side of the image?",
                 "Is the {b} displayed further to the right than the {a}?"],
        "right": ["Would you say the {a} is displayed to the right of the {b}?", "Relative to the {b}, is the {a} shown on the right-hand side of the image?",
                  "Is the {b} displayed further to the left than the {a}?"],
        "above": ["Would you say the {a} is displayed above the {b}?", "Relative to the {b}, is the {a} shown nearer the top of the image?",
                  "Is the {b} displayed nearer the bottom of the image than the {a}?"],
        "below": ["Would you say the {a} is displayed below the {b}?", "Relative to the {b}, is the {a} shown nearer the bottom of the image?",
                  "Is the {b} displayed nearer the top of the image than the {a}?"],
    },
    "patient": {
        "patient_right": ["In terms of the patient's body, is the {a} toward the right of the {b}?", "Relative to the {b}, does the {a} lie on the patient's right-hand side?",
                          "In terms of the patient's body, is the {b} toward the left of the {a}?"],
        "patient_left": ["In terms of the patient's body, is the {a} toward the left of the {b}?", "Relative to the {b}, does the {a} lie on the patient's left-hand side?",
                         "In terms of the patient's body, is the {b} toward the right of the {a}?"],
        "anterior": ["In terms of the patient's body, is the {a} toward the front compared with the {b}?", "Relative to the {b}, is the {a} positioned toward the belly side?",
                     "Is the {b} toward the back of the body compared with the {a}?"],
        "posterior": ["In terms of the patient's body, is the {a} toward the back compared with the {b}?", "Relative to the {b}, is the {a} positioned toward the spine side?",
                      "Is the {b} toward the front of the body compared with the {a}?"],
        "superior": ["In terms of the patient's body, is the {a} toward the head compared with the {b}?", "Relative to the {b}, is the {a} positioned nearer the head?",
                     "Is the {b} toward the feet compared with the {a}?"],
        "inferior": ["In terms of the patient's body, is the {a} toward the feet compared with the {b}?", "Relative to the {b}, is the {a} positioned nearer the feet?",
                     "Is the {b} toward the head compared with the {a}?"],
    },
}
# swapped templates (for analysis only): by construction the THIRD phrasing of every relation names the object {b} as the
# grammatical subject with the inverse relation ("Relative to the {b}, is the {a} ..." is NOT swapped).
SWAPPED = {L[2] for T in (T_AUG, T_PROS) for fr in T.values() for L in fr.values()}

DECL_AUG = {
    0: "Orientation: standard radiological display.",
    1: "Orientation: rotated by 90 degrees anticlockwise.",
    2: "Orientation: rotated by 180 degrees.",
    3: "Orientation: rotated by 90 degrees clockwise.",
    4: "Orientation: mirrored horizontally.",
    5: "Orientation: mirrored horizontally, then rotated by 90 degrees anticlockwise.",
    6: "Orientation: mirrored vertically.",
    7: "Orientation: mirrored horizontally, then rotated by 90 degrees clockwise.",
}
DECL_PROS = {
    0: "This view has not been reoriented; it follows the usual radiology convention.",
    1: "Before being shown, this view was rotated a quarter turn counterclockwise.",
    2: "Before being shown, this view was rotated by a half turn.",
    3: "Before being shown, this view was rotated a quarter turn clockwise.",
    4: "Before being shown, this view was reflected across its vertical axis.",
    5: "Before being shown, this view was reflected across its vertical axis and then rotated a quarter turn counterclockwise.",
    6: "Before being shown, this view was reflected across its horizontal axis.",
    7: "Before being shown, this view was reflected across its vertical axis and then rotated a quarter turn clockwise.",
}
IMG_NOTE = {"aug": ["Judge positions only as they appear on the screen.", "Answer about the displayed image, not typical anatomy."],
            "pros": ["Base your answer on where things are drawn in this picture, regardless of normal anatomy."]}
PAT_NOTE = {"aug": ["Use the patient's own anatomical directions.", "Answer in patient coordinates."],
            "pros": ["Answer with respect to the patient's body, taking the stated reorientation into account."]}
# wrappers: {pre} context+orientation+format line, {ex_q}/{ex_a} exemplar (unrelated pair, random answer), {q} question
WRAP = {"aug": ["{pre}\nExample:\nQ: {ex_q} A: {ex_a}\nNow answer the question below.\nQ: {q}",
                "You are assisting with radiology image review. {pre}\nQuestion: {q}",
                "{pre}\nFor instance, Q: {ex_q} A: {ex_a}\nQ: {q}"],
        "pros": ["{pre}\nHere is a solved example from a different image.\nQ: {ex_q}\nA: {ex_a}\nYour turn.\nQ: {q}",
                 "Please look carefully at the slice. {pre}\nQ: {q}"]}
EX_NAMES = ["liver", "spleen", "aorta", "stomach", "left kidney", "right kidney", "pancreas", "gallbladder", "urinary bladder",
            "esophagus", "trachea", "heart", "spinal cord", "duodenum", "inferior vena cava", "sacrum"]

T_SETS = {"aug": T_AUG, "pros": T_PROS}
DECL_SETS = {"aug": DECL_AUG, "pros": DECL_PROS}


def retext(it, rng, tset, p_wrap=0.0):
    """Return a copy of item `it` (from qa.make_item; frame image|patient) with v2.2 wording. Geometry/label unchanged."""
    assert tset in T_SETS and it["frame"] in ("image", "patient")
    T = T_SETS[tset][it["frame"]]
    tmpl = rng.choice(T[it["rel"]])
    q = tmpl.format(a=it["name_a"], b=it["name_b"])
    ctx = (CONTEXT_MRI if it.get("modality") == "mri" else CONTEXT)[it["plane"]]
    if it["frame"] == "image":
        pre = ctx + " " + rng.choice(IMG_NOTE[tset])
    else:
        pre = ctx + " " + DECL_SETS[tset][it["g_decl"]] + " " + rng.choice(PAT_NOTE[tset])
    pre = pre + " " + FMT[it["fmt"]][0]
    if rng.random() < p_wrap:
        w = rng.choice(WRAP[tset])
        fr = rng.choice(["image", "patient"]); rel = rng.choice(list(T_SETS[tset][fr]))
        n1, n2 = rng.sample(EX_NAMES, 2)
        ex_q = rng.choice(T_SETS[tset][fr][rel]).format(a=n1, b=n2)
        ex_a = FMT[it["fmt"]][1][rng.randrange(2)]
        prompt = w.format(pre=pre, ex_q=ex_q, ex_a=ex_a, q=q); wrapped = True
    else:
        prompt = f"{pre}\nQ: {q}"; wrapped = False
    out = dict(it)
    out.update(question=q, prompt=prompt, text_set=tset, wrapped=wrapped, swapped=tmpl in SWAPPED, heldout_text=(tset == "pros"))
    return out
