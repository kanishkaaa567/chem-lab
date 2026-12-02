import subprocess
import sys

# Safety net: install RDKit automatically if Streamlit did not install it
try:
    import rdkit  # noqa: F401
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "rdkit"])

from datetime import date

import pandas as pd
import streamlit as st
from rdkit import Chem, DataStructs
from rdkit.Chem import Draw, rdFingerprintGenerator

# =====================================================================
# EDIT THESE LINES TO CHANGE THE APP NAME AND TEXT
# =====================================================================
APP_NAME = "Molecular Similarity Lab"
TAGLINE = "Turn a molecule into a fingerprint, then find which molecules look alike."
INSTITUTE = "SRM Institute of Science and Technology, Tiruchirappalli"
DEPARTMENT = "Faculty of Engineering and Technology | School of Sciences | Division of Chemistry"
# =====================================================================

st.set_page_config(page_title=APP_NAME, page_icon="🧬", layout="wide")

DEFAULT_QUERY = "CC(=O)OC1=CC=CC=C1C(=O)O"  # aspirin
DEFAULT_LIBRARY = """Aspirin = CC(=O)OC1=CC=CC=C1C(=O)O
Salicylic acid = OC(=O)c1ccccc1O
Paracetamol = CC(=O)NC1=CC=C(O)C=C1
Ibuprofen = CC(C)CC1=CC=C(C=C1)C(C)C(=O)O
Naproxen = COc1ccc2cc(ccc2c1)C(C)C(=O)O
Diclofenac = OC(=O)Cc1ccccc1Nc1c(Cl)cccc1Cl
Caffeine = CN1C=NC2=C1C(=O)N(C(=O)N2C)C
Nicotine = CN1CCCC1c1cccnc1
Benzene = c1ccccc1
Ethanol = CCO"""

SMARTS_PRESETS = {
    "Carboxylic acid": "C(=O)[OH]",
    "Benzene ring": "c1ccccc1",
    "Amide": "C(=O)N",
    "Hydroxyl group": "[OX2H]",
    "Ester": "C(=O)O[#6]",
    "Custom SMARTS": "",
}

# =====================================================================
# STYLE
# =====================================================================
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Sora:wght@500;700&family=Source+Sans+3:wght@400;500;600&display=swap');

html, body, .stApp { font-family: 'Source Sans 3', sans-serif; color: #17302B; }
.stApp { background: #EDF2EE; }
h1, h2, h3, h4 { font-family: 'Sora', sans-serif !important; color: #17302B !important; letter-spacing: -0.02em; }
header[data-testid="stHeader"] { background: transparent; }
[data-testid="stSidebar"], [data-testid="collapsedControl"] { display: none; }
.block-container { padding-top: 1.5rem; max-width: 1150px; }

input, textarea, [data-baseweb="select"] > div { background: #FFFFFF !important; color: #17302B !important; }

.stTabs [data-baseweb="tab-list"] { gap: 4px; border-bottom: 2px solid #CBD8CF; }
.stTabs [data-baseweb="tab"] { padding: 10px 16px; font-weight: 600; color: #4C6660; }
.stTabs [aria-selected="true"] { color: #6A2C70 !important; }
.stTabs [data-baseweb="tab-highlight"] { background-color: #6A2C70 !important; }

.stButton > button, .stDownloadButton > button, .stFormSubmitButton > button {
  background: #6A2C70; border: 0; border-radius: 6px; font-weight: 600; padding: .55rem 1.2rem;
}
.stButton > button p, .stDownloadButton > button p, .stFormSubmitButton > button p { color: #FFFFFF !important; }
.stButton > button:hover, .stDownloadButton > button:hover, .stFormSubmitButton > button:hover { background: #4F1F54; }

[data-testid="stMetric"] { background: #FFFFFF; border: 1px solid #CBD8CF; border-radius: 6px; padding: 14px 16px; }
[data-testid="stMetricLabel"] p { color: #4C6660 !important; }

.masthead { padding: 8px 0 18px 0; }
.masthead h1 { font-size: 2.6rem; line-height: 1.05; margin: 0 0 .6rem 0; padding: 0; }
.masthead .tagline { font-size: 1.15rem; max-width: 640px; margin: 0 0 .9rem 0; }
.masthead .inst { color: #1B7F79; font-weight: 600; margin: 0; }
.masthead .dept { color: #4C6660; font-size: .92rem; margin: .1rem 0 0 0; }

.fpwrap { background: #FFFFFF; border: 1px solid #CBD8CF; border-radius: 6px; padding: 16px 18px; margin: 6px 0 22px 0; }
.fpwrap .cap { color: #4C6660; font-size: .9rem; margin-top: 10px; }
.fp { display: grid; grid-template-columns: repeat(32, 1fr); gap: 4px; }
.fp i { aspect-ratio: 1; border-radius: 3px; background: #DCE6DF; display: block; }
.fp i.on { background: #6A2C70; }

.pill { display: inline-block; padding: 3px 12px; border-radius: 999px; font-size: .85rem; font-weight: 600; background: #DCE6DF; color: #17302B; margin-right: 6px; }
@media (max-width: 700px) { .masthead h1 { font-size: 1.9rem; } }
</style>
""",
    unsafe_allow_html=True,
)


# =====================================================================
# HELPERS
# =====================================================================
def get_mol(smiles):
    return Chem.MolFromSmiles(smiles.strip()) if smiles and smiles.strip() else None


def make_gen(radius, nbits):
    return rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=nbits)


def parse_library(text):
    items, bad = [], []
    for line in text.splitlines():
        if not line.strip():
            continue
        name, smi = ([p.strip() for p in line.split("=", 1)] if "=" in line else (line.strip(), line.strip()))
        m = get_mol(smi)
        if m is None:
            bad.append(name)
        else:
            items.append((name, smi, m))
    return items, bad


# =====================================================================
# HEADER + STUDENT DETAILS
# =====================================================================
query_smiles = st.session_state.get("query", DEFAULT_QUERY)
radius = st.session_state.get("radius", 2)
nbits = st.session_state.get("nbits", 2048)
query_mol = get_mol(query_smiles)

cells = ""
if query_mol is not None:
    on_bits = set(make_gen(radius, nbits).GetFingerprint(query_mol).GetOnBits())
    folded = {b % 64 for b in on_bits}
    cells = "".join("<i class='on'></i>" if i in folded else "<i></i>" for i in range(64))
else:
    cells = "<i></i>" * 64

st.markdown(
    f"""
<div class="masthead">
  <h1>{APP_NAME}</h1>
  <p class="tagline">{TAGLINE}</p>
  <p class="inst">{INSTITUTE}</p>
  <p class="dept">{DEPARTMENT}</p>
</div>
<div class="fpwrap">
  <div class="fp">{cells}</div>
  <div class="cap">The fingerprint of the molecule you are working on, folded to 64 bits. Each purple square is a bit that is switched on.</div>
</div>
""",
    unsafe_allow_html=True,
)

sc1, sc2 = st.columns(2)
student_name = sc1.text_input("Student name")
reg_no = sc2.text_input("Registration number")

tabs = st.tabs(
    ["Overview", "Theory", "Fingerprints", "Similarity search", "Substructure search", "Assessment", "Report"]
)

# =====================================================================
# OVERVIEW
# =====================================================================
with tabs[0]:
    st.header("What you will do in this lab")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown(
            """
**Fingerprints**
- Enter any SMILES and generate its Morgan fingerprint
- Change the radius and the length of the bit string
- Click through the bits to see which part of the molecule set each one
"""
        )
        st.markdown(
            """
**Similarity search**
- Compare a query molecule with a library of drugs
- Rank the library by Tanimoto or Dice similarity
- Keep only the molecules above a similarity threshold
"""
        )
    with c2:
        st.markdown(
            """
**Substructure search**
- Find every molecule that contains a chosen group, such as a carboxylic acid
- See the matching atoms highlighted on each structure
"""
        )
        st.markdown(
            """
**Assessment and report**
- Answer five questions on fingerprints and similarity
- Download a report with your name, query molecule and top matches
"""
        )
    st.info("Start in the Fingerprints tab. The query molecule you enter there is used in every other tab.")

# =====================================================================
# THEORY
# =====================================================================
with tabs[1]:
    st.header("Theory")
    with st.expander("What is a molecular fingerprint?", expanded=True):
        st.write(
            "A fingerprint is a fixed-length string of 0s and 1s that describes a molecule. "
            "Each bit records whether a particular small piece of the structure is present. "
            "Because every molecule gets a string of the same length, fingerprints can be compared very quickly."
        )
    with st.expander("Morgan (circular) fingerprints"):
        st.write(
            "Morgan fingerprints start at each atom and look outward in circles. The radius sets how many bonds "
            "away the circle reaches. Radius 2 is the common default and is known as ECFP4. "
            "Each circular environment is converted to a number and folded into a position in the bit string."
        )
    with st.expander("Tanimoto and Dice similarity"):
        st.markdown(
            """
For two fingerprints A and B, let *c* be the number of bits on in both, and *a* and *b* the number of bits on in each.

- **Tanimoto** = c / (a + b − c)
- **Dice** = 2c / (a + b)

Both run from 0 (nothing in common) to 1 (identical fingerprints). Dice gives slightly higher values than Tanimoto for the same pair.
"""
        )
    with st.expander("Substructure search and SMARTS"):
        st.write(
            "A substructure search checks whether a smaller pattern appears inside a molecule. "
            "Patterns are written in SMARTS, which looks like SMILES but allows wildcards and conditions. "
            "For example, `C(=O)[OH]` matches a carboxylic acid."
        )

# =====================================================================
# FINGERPRINTS
# =====================================================================
with tabs[2]:
    st.header("Fingerprints")
    st.text_input("Query molecule (SMILES)", value=DEFAULT_QUERY, key="query")
    p1, p2 = st.columns(2)
    p1.slider("Radius", 1, 4, 2, key="radius")
    p2.selectbox("Bit string length", [512, 1024, 2048], index=2, key="nbits")

    qs, rd, nb = st.session_state["query"], st.session_state["radius"], st.session_state["nbits"]
    qmol = get_mol(qs)
    if not qs.strip():
        st.info("Enter a SMILES string to generate its fingerprint.")
    elif qmol is None:
        st.error("This SMILES is not valid. Check the brackets, ring numbers and atom symbols.")
    else:
        gen = make_gen(rd, nb)
        ao = rdFingerprintGenerator.AdditionalOutput()
        ao.AllocateBitInfoMap()
        fp = gen.GetFingerprint(qmol, additionalOutput=ao)
        bit_info = ao.GetBitInfoMap()
        on = sorted(fp.GetOnBits())

        m1, m2, m3 = st.columns(3)
        m1.metric("Bits switched on", len(on))
        m2.metric("Bit string length", nb)
        m3.metric("Density", f"{100 * len(on) / nb:.1f}%")

        left, right = st.columns(2)
        with left:
            st.subheader("Molecule")
            st.image(Draw.MolToImage(qmol, size=(400, 360)))
        with right:
            st.subheader("Bit explorer")
            bit = st.selectbox("Choose a bit that is on", on)
            try:
                st.image(Draw.DrawMorganBit(qmol, int(bit), bit_info))
                st.caption("The highlighted atoms are the circular environment that switched this bit on.")
            except Exception:
                st.warning("This bit could not be drawn.")
        with st.expander("Show the list of bits that are on"):
            st.write(", ".join(str(b) for b in on))

# =====================================================================
# SIMILARITY SEARCH
# =====================================================================
with tabs[3]:
    st.header("Similarity search")
    qmol = get_mol(st.session_state.get("query", DEFAULT_QUERY))
    st.write(f"Query molecule: `{st.session_state.get('query', DEFAULT_QUERY)}`. Change it in the Fingerprints tab.")
    lib_text = st.text_area("Library (one per line, as Name = SMILES)", DEFAULT_LIBRARY, height=220, key="lib")
    s1, s2 = st.columns(2)
    metric_name = s1.radio("Similarity measure", ["Tanimoto", "Dice"], horizontal=True)
    cutoff = s2.slider("Show molecules with similarity of at least", 0.0, 1.0, 0.0, 0.05)

    items, bad = parse_library(lib_text)
    if bad:
        st.warning("Skipped invalid SMILES for: " + ", ".join(bad))

    if qmol is None:
        st.error("The query molecule is not valid. Fix it in the Fingerprints tab.")
    elif not items:
        st.info("Add at least one valid molecule to the library.")
    else:
        gen = make_gen(st.session_state.get("radius", 2), st.session_state.get("nbits", 2048))
        qfp = gen.GetFingerprint(qmol)
        sim_fn = DataStructs.TanimotoSimilarity if metric_name == "Tanimoto" else DataStructs.DiceSimilarity
        rows = [
            {"Name": n, "SMILES": s, "Similarity": round(sim_fn(qfp, gen.GetFingerprint(m)), 3), "mol": m}
            for n, s, m in items
        ]
        rows.sort(key=lambda r: r["Similarity"], reverse=True)
        shown = [r for r in rows if r["Similarity"] >= cutoff]
        st.session_state["results"] = [(r["Name"], r["Similarity"]) for r in shown]
        st.session_state["metric"] = metric_name

        if not shown:
            st.warning("No molecule reaches that similarity. Lower the threshold.")
        else:
            df = pd.DataFrame([{k: v for k, v in r.items() if k != "mol"} for r in shown])
            st.dataframe(df, hide_index=True, use_container_width=True)
            st.bar_chart(df.set_index("Name")["Similarity"])
            st.subheader("Closest matches")
            top = shown[:4]
            cols = st.columns(len(top))
            for col, r in zip(cols, top):
                with col:
                    st.image(Draw.MolToImage(r["mol"], size=(240, 200)))
                    st.caption(f"{r['Name']}: {r['Similarity']}")

# =====================================================================
# SUBSTRUCTURE SEARCH
# =====================================================================
with tabs[4]:
    st.header("Substructure search")
    choice = st.selectbox("Pattern", list(SMARTS_PRESETS.keys()))
    if choice == "Custom SMARTS":
        smarts = st.text_input("SMARTS pattern", value="c1ccccc1")
    else:
        smarts = SMARTS_PRESETS[choice]
        st.markdown(f"SMARTS: `{smarts}`")

    patt = Chem.MolFromSmarts(smarts) if smarts.strip() else None
    items, _ = parse_library(st.session_state.get("lib", DEFAULT_LIBRARY))
    if patt is None:
        st.error("This SMARTS pattern is not valid.")
    else:
        hits = [(n, m, m.GetSubstructMatch(patt)) for n, s, m in items if m.HasSubstructMatch(patt)]
        st.markdown(
            f"<span class='pill'>{len(hits)} of {len(items)} molecules match</span>", unsafe_allow_html=True
        )
        if hits:
            for start in range(0, len(hits), 4):
                cols = st.columns(4)
                for col, (n, m, match) in zip(cols, hits[start:start + 4]):
                    with col:
                        st.image(Draw.MolToImage(m, size=(240, 200), highlightAtoms=list(match)))
                        st.caption(n)
        else:
            st.info("No molecule in the library contains this pattern.")

# =====================================================================
# ASSESSMENT
# =====================================================================
with tabs[5]:
    st.header("Assessment")
    questions = [
        ("What does a Tanimoto similarity of 1.0 mean?",
         ["The fingerprints are identical", "The molecules have the same weight", "The molecules share no bits"], 0),
        ("In a Morgan fingerprint, what does the radius control?",
         ["How far from each atom the circle reaches", "The number of rings", "The molecular weight"], 0),
        ("Which SMARTS matches a carboxylic acid?", ["C(=O)[OH]", "c1ccccc1", "[OX2H]"], 0),
        ("Why can fingerprints be compared so quickly?",
         ["Every molecule gets a bit string of the same length", "They contain 3D coordinates",
          "They store the whole structure drawing"], 0),
        ("Radius 2 Morgan fingerprints are also called:", ["ECFP4", "MACCS", "InChI"], 0),
    ]
    with st.form("quiz"):
        answers = [st.radio(f"{i + 1}. {q}", opts, index=None, key=f"q{i}") for i, (q, opts, _) in enumerate(questions)]
        done = st.form_submit_button("Submit answers")
    if done:
        if any(a is None for a in answers):
            st.warning("Answer all five questions before submitting.")
        else:
            st.session_state["score"] = sum(a == opts[c] for a, (_, opts, c) in zip(answers, questions))
    if "score" in st.session_state:
        st.success(f"Your score: {st.session_state['score']} out of {len(questions)}")

# =====================================================================
# REPORT
# =====================================================================
with tabs[6]:
    st.header("Report")
    if not student_name or not reg_no:
        st.info("Enter your name and registration number at the top of the page to complete the report.")

    q = st.session_state.get("query", DEFAULT_QUERY)
    results = st.session_state.get("results", [])
    lines = [
        f"{APP_NAME} - Report",
        INSTITUTE,
        "",
        f"Student: {student_name}",
        f"Registration number: {reg_no}",
        f"Date: {date.today()}",
        "",
        f"Query molecule: {q}",
        f"Fingerprint: Morgan, radius {st.session_state.get('radius', 2)}, {st.session_state.get('nbits', 2048)} bits",
        "",
        f"Top matches ({st.session_state.get('metric', 'Tanimoto')} similarity)",
    ]
    lines += [f"{i + 1}. {n}: {s}" for i, (n, s) in enumerate(results[:5])] or ["Run a search in the Similarity search tab."]
    if "score" in st.session_state:
        lines += ["", f"Assessment score: {st.session_state['score']} / 5"]

    st.text("\n".join(lines))
    st.download_button("Download report", "\n".join(lines), file_name="similarity_report.txt")
