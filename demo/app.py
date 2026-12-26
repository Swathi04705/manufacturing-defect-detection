"""Local demo page.

    .venv/bin/streamlit run demo/app.py
"""
import streamlit as st
import torch

from inspector import CATEGORY, Inspector, overlay, read_mask, read_photo, tested_results

st.set_page_config(page_title="Hazelnut inspection", layout="wide")


@st.cache_resource(show_spinner="Loading the models. This takes a few seconds.")
def load_inspector():
    try:
        return Inspector(torch.device("mps" if torch.backends.mps.is_available() else "cpu"))
    except (SystemExit, FileNotFoundError) as problem:  # the project's scripts stop with a clear message
        raise RuntimeError(str(problem)) from None


def example_photo(inspector):
    """Let the person pick an official test photo."""
    tests = [r for r in inspector.records if r["source"] == "test"]
    left, right = st.columns(2)
    kinds = ["good", *sorted({r["type"] for r in tests} - {"good"})]
    kind = left.selectbox("Type", kinds, index=kinds.index("print") if "print" in kinds else 0)
    record = right.selectbox("Photo", [r for r in tests if r["type"] == kind], format_func=lambda r: r["path"].rsplit("/", 1)[-1])
    return (CATEGORY / record["path"]).read_bytes()


def show_verdict(result):
    box = {"good": st.success, "defective": st.error, "check": st.warning}[result["kind"]]
    icon = {"good": ":material/check_circle:", "defective": ":material/cancel:", "check": ":material/visibility:"}[result["kind"]]
    box(f"**{result['title']}**  \n{result['text']}", icon=icon)


def show_known_answer(record):
    if record is None:
        return
    truth = "a good nut" if record["label"] == "good" else f"a defective nut, type '{record['type']}'"
    if record["source"] == "test":
        st.caption(f"This is official test photo {record['path']}. True answer: {truth}. "
                   "The classifier shown here never saw this photo in training.")
    else:
        st.caption(f"This is official training photo {record['path']}. True answer: {truth}. "
                   "The models may have learned from it, so a correct answer proves nothing.")


def show_methods(result, photo, mask):
    original, classifier, patchcore = st.columns(3)
    with original:
        st.subheader("Photo")
        st.image(overlay(photo, None, mask), width="stretch")
        if mask is not None:
            st.caption("White line: the true defect, marked by the makers of the dataset.")
    with classifier:
        st.subheader("Classifier")
        st.image(overlay(photo, result["heat"], mask), width="stretch")
        st.markdown(f"**{'Defective' if result['defective'] else 'Good'}**  \n"
                    f"Defect score {result['probability']:.3f}, limit {result['threshold']:.3f}")
        st.caption("Learned from good nuts and four defect types: crack, cut, hole and print. " + (
            "Blue: areas that raised the defect score. This is a rough hint, not an outline of the defect."
            if result["defective"] else "No heatmap, because it did not call this photo defective."))
    with patchcore:
        st.subheader("PatchCore")
        st.image(overlay(photo, result["map"], mask), width="stretch")
        st.markdown(f"**{'Unusual' if result['unusual'] else 'Looks like a good nut'}**  \n"
                    f"Anomaly score {result['score']:.2f}, limit {result['limit']:.2f}")
        st.caption("Learned from good nuts only. Blue: areas that differ most from good nuts.")


def show_trust():
    with st.expander("How far can I trust this?"):
        results = tested_results()
        st.markdown("\n".join([
            "**Results on the 110 official test photos**", "",
            "| | Defects found | False alarms on good nuts |", "|---|---|---|",
            f"| Classifier, defect types it learned | {results['classifier'][0]} | {results['classifier'][1]} |",
            f"| PatchCore, good nuts only | {results['patchcore'][0]} | {results['patchcore'][1]} |", "",
            "**When a defect type was hidden during training, the classifier found:** "
            + ", ".join(f"{name} {found}" for name, found in results["hidden"].items()) + ".", "",
            "- The two methods learned from different things, so the table is not a ranking.",
            "- The combined verdict on this page is a simple rule. It was not tested as a method of its own.",
            "- The models know one product, photographed with one camera setup. For your own photos, expect more "
            "'unusual' results, and do not rely on 'No defect found'.",
            "- The scores are not probabilities that a nut is defective.",
            "- This is a student project, not a certified inspection system."]))


st.title("Hazelnut inspection")
st.write("Two models look for defects in one photo. One knows four types of defect, and the other only knows good nuts.")
try:
    inspector = load_inspector()
except RuntimeError as problem:
    st.error(f"The demo could not start. {problem}")
    st.stop()

source = st.radio("Photo to inspect", ["Test photo from the dataset", "My own photo"], horizontal=True)
if source == "My own photo":
    upload = st.file_uploader("One hazelnut on a dark, plain background, seen from above", type=["png", "jpg", "jpeg"])
    st.caption("The photo is processed on this computer. It is not saved or sent anywhere.")
    content = upload.getvalue() if upload else None
else:
    content = example_photo(inspector)

if content:
    try:
        photo = read_photo(content)
    except Exception:  # damaged file, or not really a picture
        st.error("This file could not be read as a picture. Please try another PNG or JPEG.")
        st.stop()
    record = inspector.find_record(content)
    result = inspector.inspect(photo, record)
    if record is None and result["kind"] == "defective":  # an untested kind of photo gets no firm verdict
        result.update(kind="check", title="Both methods reacted: check by hand",
                      text="This could be a defect, a different camera setup, or a picture that shows no hazelnut. "
                           "The models cannot tell these apart.")
    show_verdict(result)
    if record is None:
        st.warning("This photo is not from the dataset, so the models were never tested on photos like it.")
        if max(photo.size) > 1.1 * min(photo.size):
            st.warning("The photo is not square, so it is squeezed before the models see it. Crop it to a square first.")
    show_known_answer(record)
    show_methods(result, photo, read_mask(record) if record and record["label"] == "defective" else None)
show_trust()
