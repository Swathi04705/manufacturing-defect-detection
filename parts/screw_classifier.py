"""MobileNetV2 on screw: the five-fold experiment and the unseen defect types (protocol B, supervised).

    python parts/screw_classifier.py five_fold check      show the sample counts; trains and saves nothing
    python parts/screw_classifier.py five_fold train      train the 5 models
    python parts/screw_classifier.py five_fold test       test each model once, after all of them are trained
    python parts/screw_classifier.py five_fold summary    combine the results and apply the rule set beforehand

'unseen' instead of 'five_fold' trains 25 models: each defect type is hidden in turn, in all five rounds.
It runs the metal nut code in classifier.py with the screw photos, split and rules. That file is not changed.
"""
import sys

import classifier
from products import PRODUCTS, PROJECT
from anomaly_detection import mcnemar

ADDED = "This experiment was added after the PatchCore result on screw was known. Its rules were set before training."
WORDS = {"on metal nut: MobileNetV2": "on screw: MobileNetV2", "never trained on: metal nut": "never trained on: screw",
         "good nuts only": "good screws only", "has only 4 or 5 good": "has only 8 or 9 good", "The four rows": "The five rows",
         "2 false alarm. ": "2 false alarms. "}

classifier.__doc__ = __doc__
classifier.PRODUCT = PRODUCTS["screw"]
classifier.CONFIG = PROJECT / "configs" / "mobilenet_v2_screw.toml"
classifier.PROTOCOL = "B: supervised cross-validation on screw. Not the official MVTec AD protocol."
classifier.LIMITS = {"five_fold": (5, 2), "unseen": (1, 2)}  # most defects missed and most false alarms for 'works well'
save_report = classifier.save_report


def finds_more(results):
    """Hidden types of which the classifier finds significantly more than PatchCore, with few false alarms."""
    return [name for name, s in results.items() if s["unseen_found"] > s["patchcore_found"]
            and s["mcnemar_p_holm"] < classifier.SIGNIFICANCE and s["false_alarms"] <= classifier.PATCHCORE_FALSE_ALARMS]


def compare_with_patchcore(rows):
    """The five-fold classifier and PatchCore on the same test photos."""
    patchcore = classifier.read_patchcore([{**r, "source": "test"} for r in classifier.load_split(fingerprint())
                                           if r["source"] == "test"])
    defects = [r for r in rows if r["label"] == "defective"]
    good = [r for r in rows if r["label"] == "good"]
    first, second = [patchcore[r["path"]] for r in defects], [r["prediction"] == "defective" for r in defects]
    alarms = sum(r["prediction"] == "defective" for r in good)
    p = mcnemar(first, second)
    helps = sum(second) > sum(first) and p < classifier.SIGNIFICANCE and alarms <= classifier.PATCHCORE_FALSE_ALARMS
    return {"patchcore_found": sum(first), "classifier_found": sum(second), "defects": len(defects),
            "patchcore_false_alarms": sum(patchcore[r["path"]] for r in good), "classifier_false_alarms": alarms,
            "good": len(good), "mcnemar_p": p, "classifier_finds_more": bool(helps)}


def fingerprint():
    return classifier.tomllib.loads(classifier.CONFIG.read_text())["split"]["fingerprint"]


def save_screw_report(folder, name, lines, results, rows, columns):
    """The metal nut report with the words for screw, the note above and the comparison in the other direction."""
    for old, new in WORDS.items():
        lines = [line.replace(old, new) for line in lines]
    lines[2:2] = [ADDED, ""]
    results["note"] = ADDED
    rule = (f"significantly more of the same photos (exact McNemar test, p below {classifier.SIGNIFICANCE}) "
            f"with at most {classifier.PATCHCORE_FALSE_ALARMS} false alarms.")
    if name == "five_fold_summary":
        c = results["next_to_patchcore"] = compare_with_patchcore(rows)
        lines += ["", "## Next to PatchCore, on the same photos", "", "| | Defects found | False alarms |", "|---|---|---|",
                  f"| PatchCore, good screws only | {c['patchcore_found']} of {c['defects']} | {c['patchcore_false_alarms']} of {c['good']} |",
                  f"| Classifier, all types learned | {c['classifier_found']} of {c['defects']} | {c['classifier_false_alarms']} of {c['good']} |",
                  "", f"p = {c['mcnemar_p']:.2g}. Rule set beforehand: the classifier helps if it finds {rule}",
                  f"**Result: {'it helps' if c['classifier_finds_more'] else 'not shown'}.**",
                  "The classifier learned from these defect types and PatchCore did not, so this is not a general ranking."]
    else:
        more = results["classifier_finds_more"] = finds_more(results["hidden_types"])
        lines += ["", "## Hidden types of which the classifier found more than PatchCore", "",
                  f"Rule set beforehand: it finds {rule}", "The p-values are Holm-corrected.",
                  f"**Result: {', '.join(more) if more else 'not shown for any type'}.**"]
    save_report(folder, name, lines, results, rows, columns)


classifier.save_report = save_screw_report

if __name__ == "__main__":
    sys.exit(classifier.main())
