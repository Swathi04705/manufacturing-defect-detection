"""Local demo page for metal nut and screw. The hazelnut page stays in app.py.

    .venv/bin/streamlit run demo/parts_app.py
"""
import streamlit as st
import torch

from inspector import overlay
from parts_inspector import PRODUCTS, PartsInspector, read_photo, tested_results
from products import read_mask

st.set_page_config(page_title="Metal part inspection", layout="wide")


@st.cache_resource(show_spinner="Loading the models. This takes a few seconds.")
def load_inspector():
    try:
        return PartsInspector(torch.device("mps" if torch.backends.mps.is_available() else "cpu"))
    except (SystemExit, FileNotFoundError) as problem:  # the project's scripts stop with a clear message
        raise RuntimeError(str(problem)) from None


def readable(name):
    return name.replace("_", " ")


def example_photo(name, tests):
    """Let the person pick an official test photo."""
    left, right = st.columns(2)
    kinds = list(PRODUCTS[name].test)
    kind = left.selectbox("Type", kinds, index=1, format_func=readable, key=f"type_{name}")
    record = right.selectbox("Photo", [r for r in tests if r["type"] == kind], key=f"photo_{name}_{kind}",
                             format_func=lambda r: r["path"].rsplit("/", 1)[-1])
    return (PRODUCTS[name].folder / record["path"]).read_bytes()


def show_verdict(result):
    box = {"good": st.success, "defective": st.error, "check": st.warning}[result["kind"]]
    icon = {"good": "check_circle", "defective": "cancel", "check": "visibility"}[result["kind"]]
    box(f"**{result['title']}**  \n{result['text']}", icon=f":material/{icon}:")


def show_known_answer(name, record):
    title = PRODUCTS[name].title
    truth = f"a good {title}" if record["label"] == "good" else f"a defective {title}, type '{readable(record['type'])}'"
    if record["path"].startswith("test/"):
        st.caption(f"This is official test photo {record['path']}. True answer: {truth}. "
                   "The models shown here never saw this photo in training.")
    else:
        st.caption(f"This is official training photo {record['path']}. True answer: {truth}. "
                   "The models may have learned from it, so a correct answer proves nothing.")


def show_methods(name, result, photo, mask):
    title, kinds = PRODUCTS[name].title, [readable(kind) for kind in PRODUCTS[name].test if kind != "good"]
    original, classifier, patchcore = st.columns(3)
    with original:
        st.subheader("Photo")
        st.image(overlay(photo, None, mask), width="stretch")
        if mask is not None:
            st.caption("White line: the true defect, marked by the makers of the dataset.")
    with classifier:
        st.subheader("Classifier")
        st.image(overlay(photo, result["heat"], mask), width="stretch")
        st.markdown(f"**{'Defective' if result['defective'] else 'Below the limit'}**  \n"
                    f"Defect score {result['probability']:.3f}, limit {result['threshold']:.3f}")
        st.caption(f"Learned from good parts and {len(kinds)} defect types: {', '.join(kinds[:-1])} and {kinds[-1]}. " + (
            "Blue: areas that raised the defect score. This is a rough hint, not an outline of the defect, "
            f"and it was not checked against the true defects for {title}s."
            if result["defective"] else "No heatmap, because it did not call this photo defective."))
    with patchcore:
        st.subheader("PatchCore")
        st.image(overlay(photo, result["map"], mask), width="stretch")
        st.markdown(f"**{'Unusual' if result['unusual'] else 'Below the limit'}**  \n"
                    f"Anomaly score {result['score']:.2f}, limit {result['limit']:.2f}")
        st.caption(f"Learned from good photos of a {title} only. Blue: areas that differ most from them.")


def show_trust(name, results):
    lines = [f"**Results on the {sum(PRODUCTS[name].test.values())} official test photos**", "",
             "| | Defects found | False alarms on good parts |", "|---|---|---|",
             f"| Classifier, defect types it learned | {results['classifier'][0]} | {results['classifier'][1]} |",
             f"| PatchCore, good parts only | {results['patchcore'][0]} | {results['patchcore'][1]} |", "",
             "**Defects found by type**", "",
             "| Type | Classifier, type learned | Classifier, type hidden in training | PatchCore |", "|---|---|---|---|",
             *[f"| {readable(kind)} | {results['known'][kind]} | {results['hidden'][kind]} | {found} |"
               for kind, found in results["types"].items()], "",
             "- The two methods learned from different things, so the tables are not a ranking.",
             "- The combined verdict on this page is a simple rule. It was not tested as a method of its own.",
             "- The models know one product each, photographed with one camera setup. For your own photos, expect more "
             "'unusual' results, and never rely on a photo passing.",
             "- The scores are not probabilities that a part is defective.",
             "- This is a student project, not a certified inspection system."]
    with st.expander("How far can I trust this?"):
        st.markdown("\n".join(lines))


st.title("Metal part inspection")
try:
    inspector = load_inspector()
except RuntimeError as problem:
    st.error(f"The demo could not start. {problem}")
    st.stop()

name = st.radio("Part", list(PRODUCTS), format_func=lambda n: PRODUCTS[n].title.capitalize(), horizontal=True)
results = tested_results()[name]
st.write(f"Two models look for defects in one photo. One knows {len(PRODUCTS[name].test) - 1} types of defect, "
         f"and the other only knows good {PRODUCTS[name].title}s.")
if name == "screw":
    st.write(f"In the test, the classifier found only {results['classifier'][0]} defective screws and PatchCore "
             f"{results['patchcore'][0]}, so a screw that passes may still be defective.")

source = st.radio("Photo to inspect", ["Test photo from the dataset", "My own photo"], horizontal=True)
if source == "My own photo":
    upload = st.file_uploader(f"One {PRODUCTS[name].title} on a plain background, seen from above, like the test photos",
                              type=["png", "jpg", "jpeg"], key=f"upload_{name}")
    st.caption("The photo is processed on this computer. It is not saved or sent anywhere.")
    content = upload.getvalue() if upload else None
else:
    content = example_photo(name, inspector.parts[name].tests)

if content:
    try:
        photo = read_photo(content)
    except Exception:  # damaged file, or not really a picture
        st.error("This file could not be read as a picture. Please try another PNG or JPEG.")
        st.stop()
    record = inspector.find_record(name, content)
    result = inspector.inspect(name, photo, record)
    if record is None and result["kind"] == "defective":  # an untested kind of photo gets no firm verdict
        result.update(kind="check", title="Unusual: check by hand",
                      text=f"This could be a defect, a different camera setup, or a picture that shows no {PRODUCTS[name].title}. "
                           "The models cannot tell these apart.")
    show_verdict(result)
    if record is None:
        st.warning("This photo is not from this part's dataset, so the models were never tested on photos like it.")
        if max(photo.size) > 1.1 * min(photo.size):
            st.warning("The photo is not square, so it is squeezed before the models see it. Crop it to a square first.")
    else:
        show_known_answer(name, record)
    show_methods(name, result, photo, read_mask(PRODUCTS[name], record) if record and record["label"] == "defective" else None)
show_trust(name, results)
