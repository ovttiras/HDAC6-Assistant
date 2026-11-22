"""Build ``manual.pdf``, the user manual served by the HDAC6 Assistant sidebar.

Run from the project root::

    python scripts/build_manual.py

Requirements: ``fpdf2`` (page layout) and ``matplotlib`` (only for the DejaVu
fonts it bundles, so the PDF can use real typographic characters such as
pIC50 ± sigma, Klekota–Roth and ⟨D⟩).  The screenshots live in
``scripts/manual_figures`` and are captured from the running application.
"""
from pathlib import Path

from fpdf import FPDF
from fpdf.enums import XPos, YPos
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
FIGURES = Path(__file__).resolve().parent / "manual_figures"

# --- palette (mirrors ui_theme.py) ----------------------------------------
INK = (15, 23, 42)
MUTED = (100, 116, 139)
PRIMARY = (79, 70, 229)
PRIMARY_DARK = (55, 48, 163)
ACCENT = (6, 182, 212)
LINE = (214, 219, 232)
SOFT = (238, 240, 255)
PANEL = (247, 248, 252)

FONT = "DejaVu"
MONO = "DejaVuMono"

# --- metrics ---------------------------------------------------------------
MARGIN_L = 20.0
MARGIN_R = 20.0
MARGIN_T = 20.0
MARGIN_B = 18.0
LH = 5.3          # body line height
BODY = 10.0       # body font size


def _font_files():
    """Locate the DejaVu TTFs bundled with matplotlib."""
    import matplotlib

    d = Path(matplotlib.__file__).resolve().parent / "mpl-data" / "fonts" / "ttf"
    needed = {
        (FONT, ""): "DejaVuSans.ttf",
        (FONT, "B"): "DejaVuSans-Bold.ttf",
        (FONT, "I"): "DejaVuSans-Oblique.ttf",
        (FONT, "BI"): "DejaVuSans-BoldOblique.ttf",
        (MONO, ""): "DejaVuSansMono.ttf",
    }
    missing = [n for n in needed.values() if not (d / n).is_file()]
    if missing:
        raise FileNotFoundError(f"missing fonts in {d}: {missing}")
    return {key: d / name for key, name in needed.items()}


class Manual(FPDF):
    """A small typographic layer: headings, paragraphs, bullets, tables, figures."""

    def __init__(self):
        super().__init__(orientation="P", unit="mm", format="A4")
        self.set_margins(MARGIN_L, MARGIN_T, MARGIN_R)
        self.set_auto_page_break(True, margin=MARGIN_B)
        self.set_title("HDAC6 Assistant - user manual")
        self.set_author("HDAC6 Assistant")
        self.set_creator("scripts/build_manual.py")
        for (family, style), path in _font_files().items():
            self.add_font(family, style, str(path))
        self.plain_page = False      # suppress header/footer on the cover
        self.toc_entries = []

    # -- running head / foot ------------------------------------------------
    def header(self):
        if self.plain_page or self.page_no() == 1:
            return
        self.set_y(10)
        self.set_font(FONT, "", 7.5)
        self.set_text_color(*MUTED)
        self.cell(0, 4, "HDAC6 Assistant · user manual", align="R",
                  new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        self.set_draw_color(*LINE)
        self.set_line_width(0.2)
        self.line(MARGIN_L, 15.4, self.w - MARGIN_R, 15.4)
        self.set_y(MARGIN_T)

    def footer(self):
        if self.plain_page or self.page_no() == 1:
            return
        self.set_y(-14)
        self.set_font(FONT, "", 7.5)
        self.set_text_color(*MUTED)
        self.cell(0, 4, f"{self.page_no()} / {{nb}}", align="C")

    # -- vertical rhythm ----------------------------------------------------
    def space(self, mm=2.4):
        self.ln(mm)

    def keep(self, needed):
        """Start a new page unless ``needed`` mm are still free."""
        if self.get_y() + needed > self.h - MARGIN_B:
            self.add_page()

    # -- headings -----------------------------------------------------------
    def chapter(self, number, title, lead=""):
        # A chapter starts on a fresh page only when the rest of the current one
        # is too short to carry its heading and a first block of text; otherwise
        # it continues below a separator, so no page is left nearly empty.
        if self.get_y() > MARGIN_T + 0.5:          # not already at the top of a page
            if self.get_y() > self.h - MARGIN_B - 95:
                self.add_page()
            else:
                self.space(9)
                self.set_draw_color(*LINE)
                self.set_line_width(0.3)
                self.line(MARGIN_L, self.get_y(), self.w - MARGIN_R, self.get_y())
                self.space(8)
        y = self.get_y()
        self.set_fill_color(*PRIMARY)
        self.rect(MARGIN_L, y, 9.5, 9.5, style="F")
        self.set_xy(MARGIN_L, y)
        self.set_font(FONT, "B", 11)
        self.set_text_color(255, 255, 255)
        self.cell(9.5, 9.5, str(number), align="C")
        self.set_xy(MARGIN_L + 13.5, y)
        self.set_font(FONT, "B", 15)
        self.set_text_color(*INK)
        self.cell(self.epw - 13.5, 9.5, title,
                  new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        self.toc_entries.append((number, title, self.page_no()))
        self.space(3.4)
        if lead:
            self.set_font(FONT, "", 9.6)
            self.set_text_color(*MUTED)
            self.multi_cell(self.epw, 5.0, lead, align="J", markdown=True,
                            new_x=XPos.LMARGIN, new_y=YPos.NEXT)
            self.space(3.2)
        self.set_text_color(*INK)

    def h2(self, title):
        self.keep(24)
        self.space(3.0)
        y = self.get_y()
        self.set_fill_color(*PRIMARY)
        self.rect(MARGIN_L, y + 0.9, 1.4, 5.2, style="F")
        self.set_xy(MARGIN_L + 4.0, y)
        self.set_font(FONT, "B", 11)
        self.set_text_color(*INK)
        self.cell(self.epw - 4.0, 6.6, title, new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        self.space(1.6)

    # -- text ---------------------------------------------------------------
    def para(self, text, size=BODY, color=INK, space=2.6):
        self.keep(LH * 2)
        self.set_font(FONT, "", size)
        self.set_text_color(*color)
        self.multi_cell(self.epw, LH, text, align="J", markdown=True,
                        new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        self.space(space)

    def caption(self, text):
        self.set_font(FONT, "I", 8.2)
        self.set_text_color(*MUTED)
        self.multi_cell(self.epw, 4.2, text, align="C",
                        new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        self.set_text_color(*INK)

    def bullets(self, items, indent=0.0):
        """Bulleted list with a hanging indent, so wrapped lines stay aligned."""
        self.set_font(FONT, "", BODY)
        self.set_text_color(*INK)
        gutter = 4.6
        for item in items:
            self.keep(LH * 2)
            x0 = MARGIN_L + indent
            self.set_xy(x0, self.get_y())
            self.set_text_color(*PRIMARY)
            self.cell(gutter, LH, "•")
            self.set_text_color(*INK)
            self.set_x(x0 + gutter)
            self.multi_cell(self.epw - indent - gutter, LH, item, align="L",
                            markdown=True, new_x=XPos.LMARGIN, new_y=YPos.NEXT)
            self.ln(0.9)
        self.space(1.4)

    def steps(self, items):
        """Numbered list with the same hanging indent as :meth:`bullets`."""
        gutter = 6.4
        for i, item in enumerate(items, 1):
            self.keep(LH * 2)
            self.set_xy(MARGIN_L, self.get_y())
            self.set_font(FONT, "B", BODY)
            self.set_text_color(*PRIMARY_DARK)
            self.cell(gutter, LH, f"{i}.")
            self.set_font(FONT, "", BODY)
            self.set_text_color(*INK)
            self.set_x(MARGIN_L + gutter)
            self.multi_cell(self.epw - gutter, LH, item, align="L", markdown=True,
                            new_x=XPos.LMARGIN, new_y=YPos.NEXT)
            self.ln(0.9)
        self.space(1.4)

    # -- table --------------------------------------------------------------
    def table(self, headers, rows, widths, size=8.8):
        """Reference table with wrapped cells and a hard page-break guard."""
        lh = 4.5
        pad = 1.6
        total = sum(widths)
        widths = [w * self.epw / total for w in widths]

        def row_height(cells):
            h = 0.0
            self.set_font(FONT, "", size)
            for text, w in zip(cells, widths):
                lines = self.multi_cell(w - 2 * pad, lh, text, dry_run=True,
                                        output="LINES", markdown=True)
                h = max(h, len(lines) * lh)
            return h + 2 * pad

        def draw_row(cells, head=False):
            h = row_height(cells)
            self.keep(h + 2)
            y = self.get_y()
            if head:
                self.set_fill_color(*SOFT)
                self.rect(MARGIN_L, y, self.epw, h, style="F")
            x = MARGIN_L
            self.set_font(FONT, "B" if head else "", size)
            self.set_text_color(*(PRIMARY_DARK if head else INK))
            for text, w in zip(cells, widths):
                self.set_xy(x + pad, y + pad)
                self.multi_cell(w - 2 * pad, lh, text, align="L", markdown=True,
                                new_x=XPos.LMARGIN, new_y=YPos.TOP)
                x += w
            self.set_draw_color(*LINE)
            self.set_line_width(0.15)
            self.line(MARGIN_L, y + h, self.w - MARGIN_R, y + h)
            self.set_xy(MARGIN_L, y + h)

        self.keep(28)
        self.set_draw_color(*LINE)
        self.set_line_width(0.15)
        self.line(MARGIN_L, self.get_y(), self.w - MARGIN_R, self.get_y())
        draw_row(headers, head=True)
        for r in rows:
            draw_row(r)
        self.space(3.0)

    # -- callout ------------------------------------------------------------
    def callout(self, title, text):
        self.set_font(FONT, "", 9.2)
        lines = self.multi_cell(self.epw - 11, 4.8, text, dry_run=True, output="LINES",
                                markdown=True)
        h = len(lines) * 4.8 + 11.5
        self.keep(h + 2)
        y = self.get_y()
        self.set_fill_color(*PANEL)
        self.rect(MARGIN_L, y, self.epw, h, style="F")
        self.set_fill_color(*ACCENT)
        self.rect(MARGIN_L, y, 1.6, h, style="F")
        self.set_xy(MARGIN_L + 5.5, y + 3.0)
        self.set_font(FONT, "B", 9.2)
        self.set_text_color(*PRIMARY_DARK)
        self.cell(self.epw - 11, 4.6, title, new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        self.set_xy(MARGIN_L + 5.5, self.get_y() + 0.6)
        self.set_font(FONT, "", 9.2)
        self.set_text_color(*INK)
        self.multi_cell(self.epw - 11, 4.8, text, align="L", markdown=True,
                        new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        self.set_xy(MARGIN_L, y + h)
        self.space(3.4)

    # -- figure -------------------------------------------------------------
    def figure(self, name, caption, width=None):
        path = FIGURES / name
        if not path.is_file():
            print(f"  ! missing figure: {path}")
            return
        width = width or self.epw
        with Image.open(path) as im:
            iw, ih = im.size
        height = width * ih / iw
        self.keep(height + 9)
        x = MARGIN_L + (self.epw - width) / 2
        y = self.get_y()
        self.image(str(path), x=x, y=y, w=width)
        self.set_draw_color(*LINE)
        self.set_line_width(0.2)
        self.rect(x, y, width, height)
        self.set_xy(MARGIN_L, y + height + 1.8)
        self.caption(caption)
        self.space(3.6)


# ---------------------------------------------------------------------------
# Content
# ---------------------------------------------------------------------------
def cover(pdf):
    pdf.plain_page = True
    pdf.add_page()

    pdf.set_fill_color(*PRIMARY_DARK)
    pdf.rect(0, 0, pdf.w, 92, style="F")
    pdf.set_fill_color(*PRIMARY)
    pdf.rect(0, 86, pdf.w, 3.5, style="F")
    pdf.set_fill_color(*ACCENT)
    pdf.rect(0, 89.5, pdf.w, 2.5, style="F")

    pdf.set_xy(MARGIN_L, 28)
    pdf.set_font(FONT, "B", 8.4)
    pdf.set_text_color(165, 180, 252)
    pdf.cell(0, 5, "CONSENSUS QSAR  ·  DE NOVO DESIGN  ·  APPLICABILITY DOMAIN",
             new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_x(MARGIN_L)
    pdf.set_font(FONT, "B", 27)
    pdf.set_text_color(255, 255, 255)
    pdf.cell(0, 16, "HDAC6 Assistant", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_x(MARGIN_L)
    pdf.set_font(FONT, "", 13)
    pdf.set_text_color(199, 210, 228)
    pdf.cell(0, 8, "User manual of the open-source web application",
             new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    pdf.set_xy(MARGIN_L, 106)
    pdf.set_font(FONT, "", 10.4)
    pdf.set_text_color(*INK)
    pdf.multi_cell(
        pdf.epw, 5.6,
        "HDAC6 Assistant generates and evaluates chemical compounds as potential "
        "inhibitors of histone deacetylase 6. It brings together four things that are "
        "usually done in separate tools: de novo molecule generation with a SMILES-RNN "
        "optimized by reinforcement learning, activity prediction (pIC50) with a weighted "
        "CatBoost consensus QSAR model, an explicit applicability-domain check, and "
        "medicinal-chemistry profiling with Muegge drug-likeness rules, PAINS, Brenk and "
        "toxicophore filters.",
        align="J", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.space(6)
    pdf.figure("01_main_window.png",
               "The main window: the sidebar with this manual and a summary of the model, "
               "the title banner, and the collapsible “Methodology in detail” section.")

    pdf.space(4)
    quick = [
        ("1", "Input", "Draw a structure, paste a SMILES string, or upload a CSV or SDF file."),
        ("2", "Analysis", "Predict HDAC6 activity, generate new molecules, or profile "
                          "medicinal-chemistry liabilities."),
        ("3", "Results", "Read the tables on screen and download them as CSV."),
    ]
    y0 = pdf.get_y()
    pdf.set_fill_color(*PANEL)
    box_h = 11.0 + 7.6 * len(quick)
    pdf.rect(MARGIN_L, y0, pdf.epw, box_h, style="F")
    pdf.set_xy(MARGIN_L + 6, y0 + 3.2)
    pdf.set_font(FONT, "B", 9.0)
    pdf.set_text_color(*PRIMARY_DARK)
    pdf.cell(pdf.epw - 12, 5, "QUICK START", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    for number, title, text in quick:
        y = pdf.get_y() + 1.2
        pdf.set_fill_color(*PRIMARY)
        pdf.rect(MARGIN_L + 6, y + 0.6, 5.2, 5.2, style="F")
        pdf.set_xy(MARGIN_L + 6, y + 0.6)
        pdf.set_font(FONT, "B", 7.6)
        pdf.set_text_color(255, 255, 255)
        pdf.cell(5.2, 5.2, number, align="C")
        pdf.set_xy(MARGIN_L + 14, y)
        pdf.set_font(FONT, "B", 9.0)
        pdf.set_text_color(*INK)
        pdf.cell(20, 6.4, title)
        pdf.set_font(FONT, "", 9.0)
        pdf.set_text_color(*MUTED)
        pdf.cell(pdf.epw - 40, 6.4, text, new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_xy(MARGIN_L, y0 + box_h)

    pdf.set_y(-30)
    pdf.set_font(FONT, "", 8.4)
    pdf.set_text_color(*MUTED)
    pdf.multi_cell(pdf.epw, 4.4,
                   "Predicted values are model estimates, not experimental measurements. "
                   "They are meant for prioritising compounds for synthesis and testing.",
                   align="C", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.plain_page = False


def toc(pdf, entries):
    pdf.add_page()
    pdf.set_font(FONT, "B", 15)
    pdf.set_text_color(*INK)
    pdf.cell(0, 10, "Contents", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.space(4)
    for number, title, page in entries:
        y = pdf.get_y()
        pdf.set_font(FONT, "B", 10.4)
        pdf.set_text_color(*PRIMARY_DARK)
        pdf.cell(8, 7, str(number))
        pdf.set_font(FONT, "", 10.4)
        pdf.set_text_color(*INK)
        pdf.cell(pdf.epw - 18, 7, title)
        pdf.set_text_color(*MUTED)
        pdf.cell(10, 7, str(page), align="R", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        pdf.set_draw_color(*LINE)
        pdf.set_line_width(0.15)
        pdf.line(MARGIN_L, y + 7, pdf.w - MARGIN_R, y + 7)
    pdf.set_text_color(*INK)


def chapter_overview(pdf):
    pdf.chapter(1, "Overview of the interface",
                "The page is a single top-to-bottom workflow: choose the input in step 1, "
                "choose what to compute in step 2, and read the results in step 3. "
                "The sidebar stays visible throughout.")

    pdf.h2("Sidebar")
    pdf.bullets([
        "**Documentation** — the __Brief manual (PDF)__ button downloads this document.",
        "**How it works** — the three steps of the workflow, one line each.",
        "**Consensus model** — the five descriptor families, the way they are fused, and "
        "the applicability-domain rule.",
    ])

    pdf.h2("Title banner and “Methodology in detail”")
    pdf.para(
        "Under the banner is a collapsible **Methodology in detail** section with five "
        "tabs — __Molecule generation__, __Machine learning__, __OECD rules__, __Muegge's rules__ "
        "and __Structural alerts__ — describing the models and filters behind every number "
        "the application reports. It is collapsed by default; nothing in the workflow "
        "depends on opening it.")

    pdf.h2("The three steps")
    pdf.steps([
        "**Input structures** — draw a molecule, paste a SMILES string, or upload a CSV "
        "or SDF file.",
        "**Analysis** — HDAC6 activity, de novo generation, or a medicinal-chemistry "
        "profile.",
        "**Results** — tables on screen, each with a button to download them as CSV.",
    ])
    pdf.callout(
        "Where the time goes",
        "PaDEL-Descriptor computes the PubChem and Klekota–Roth fingerprints in a Java "
        "subprocess, and that is by far the slowest part of a prediction: roughly four "
        "seconds of fixed overhead per call plus about half a second per molecule. A "
        "single structure takes a few seconds; a file with two thousand molecules takes "
        "about a quarter of an hour.")


def chapter_input(pdf):
    pdf.chapter(2, "Step 1 — Input structures",
                "Four input methods are offered as a row of cards. Whatever is selected "
                "here is what step 2 will work on.")

    pdf.h2("Structure editor (Ketcher)")
    pdf.para(
        "Draw the compound in the built-in Ketcher editor. Two buttons matter: **Apply** "
        "hands the structure over to step 2, and **Reset** clears the canvas so a new "
        "structure can be drawn. After clicking __Apply__, check the **Standardized "
        "structure** panel on the right: it shows the 2D depiction and the canonical "
        "SMILES. If that panel still reads “Nothing drawn yet”, the structure "
        "has not been transferred.")
    pdf.callout(
        "If Ketcher refuses the structure",
        "Ketcher's export occasionally fails to assign aromatic bonds (kekulization). "
        "When that happens, switch to the **SMILES string** method and paste the same "
        "structure as text.")

    pdf.h2("SMILES string")
    pdf.para(
        "Paste one SMILES string and press **Ctrl+Enter**. The string is canonicalized "
        "with RDKit and standardized with MolVS before any prediction, and the result is "
        "shown as a 2D depiction together with the standardized SMILES. An invalid string "
        "is reported as an error instead.")
    pdf.figure("02_input_smiles.png",
               "Step 1 with the SMILES input method: the entered string on the left, the "
               "standardized structure and its canonical SMILES on the right.")

    pdf.h2("CSV and SDF files")
    pdf.para(
        "Click **Browse files** and upload the file. A CSV file must contain a column "
        "named **SMILES**; an SDF file may contain any number of MDL records. Every "
        "record is parsed by RDKit, converted to canonical SMILES and standardized.")
    pdf.para(
        "The **Structure validation and standardization** panel then reports how many "
        "molecules were read, how many were rejected and how many are ready for analysis. "
        "Three expandable lists give the detail: standardization warnings, structures "
        "RDKit could not read, and records rejected during standardization. Rejected rows "
        "are excluded from everything that follows.")
    pdf.figure("08_csv_validation.png",
               "Validation summary after uploading a CSV file with eight structures.")


def chapter_analysis(pdf):
    pdf.chapter(3, "Step 2 — Choosing the analysis",
                "Three modes are available. The run button below the selector follows the "
                "mode and the input: a single structure gives __Run prediction__, a file "
                "gives __Run predictions__, med-chem profiling gives __Run profiling__.")
    pdf.table(
        ["Mode", "What it does"],
        [
            ["**HDAC6 activity**",
             "Predicts pIC50 with the weighted CatBoost consensus model and reports the "
             "applicability domain. Works with every input method."],
            ["**De novo generation**",
             "Generates new candidate inhibitors with a SMILES-RNN optimized by "
             "reinforcement learning. Needs no input from step 1."],
            ["**Med-chem profiling**",
             "Muegge drug-likeness rules, fragments enriched among potent HDAC6 "
             "inhibitors, and the PAINS, Brenk and toxicophore alert sets."],
        ],
        widths=[1.0, 2.6])
    pdf.figure("03_analysis_mode.png", "The three analysis modes in step 2.")


def chapter_activity(pdf):
    pdf.chapter(4, "HDAC6 activity prediction",
                "Select **HDAC6 activity** and press the run button. The model is loaded "
                "once and then reused for the rest of the session.")

    pdf.h2("What the model is")
    pdf.para(
        "Five CatBoost regressors are trained on curated HDAC6 pChEMBL data, one per "
        "descriptor family: ECFP4, MACCS, RDKit 2D, PubChem and Klekota–Roth. Their "
        "outputs are combined by late fusion with non-negative weights that sum to one, "
        "fitted on out-of-fold training predictions only. All five families carry a "
        "non-zero weight for HDAC6, with ECFP4 and Klekota–Roth contributing the largest "
        "share.")

    pdf.h2("How uncertainty is reported")
    pdf.para("Each prediction comes with two independent indicators:")
    pdf.bullets([
        "**σ_consensus** — the weighted disagreement of the five family models around the "
        "consensus mean. It is an epistemic measure: a large value means the family "
        "models do not agree on this molecule.",
        "**d_nearest** — the Tanimoto distance D = 1 − Tc to the closest training "
        "compound, computed on the concatenated SHAP–mRMR pooled binary fingerprints "
        "(ECFP4, MACCS, PubChem and Klekota–Roth; the RDKit 2D descriptors are excluded "
        "from this metric). It is a structural measure: a large value means the molecule "
        "is unlike anything the model was trained on.",
    ])
    pdf.para(
        "The applicability-domain cutoff is D_cutoff = ⟨D⟩ + Z·s with Z = 0.5, where ⟨D⟩ "
        "and s are the mean and standard deviation of the nearest-neighbour distances "
        "inside the training set. Molecules above the cutoff are labelled **Outside AD "
        "(low confidence)**. This follows the OECD recommendation that a QSAR model state "
        "the domain in which its predictions are meaningful.")

    pdf.h2("A single molecule")
    pdf.para(
        "The result appears as three cards — the predicted value, the distance to the "
        "nearest training compound, and the applicability-domain verdict — followed by a "
        "**Full result row** expander holding the same information as one table row.")
    pdf.figure("04_prediction_single.png",
               "Result for one structure entered as a SMILES string.")

    pdf.h2("A file of molecules")
    pdf.para(
        "For CSV and SDF input the molecules are processed in chunks, and a progress bar "
        "reports how many of the total have been processed together with an estimate of "
        "the time remaining. The results table can be downloaded as CSV.")
    pdf.figure("09_batch_results.png",
               "Batch result for eight compounds. The first four are present in the "
               "curated HDAC6 dataset, so their measured values are reported instead of a "
               "prediction; the last three fall outside the applicability domain.")

    pdf.h2("The columns of the results table")
    pdf.table(
        ["Column", "Meaning"],
        [
            ["No.", "Row number (file input only)."],
            ["SMILES", "The standardized canonical SMILES of the structure."],
            ["Predicted pIC50 ± σ_consensus",
             "Consensus prediction and its epistemic uncertainty. If the compound is part "
             "of the curated HDAC6 dataset the cell reads __see experimental value__, and "
             "the measured value is given instead."],
            ["d_nearest (Tanimoto)",
             "Distance to the nearest training compound, from 0 (identical) to 1 (nothing "
             "in common). “–” when an experimental value is reported."],
            ["Applicability domain_HDAC6",
             "__Inside AD__ or __Outside AD (low confidence)__. This column also carries the "
             "reason when a structure could not be processed."],
            ["Experimental value pIC50",
             "Mean pChEMBL value from the curated HDAC6 dataset, when the compound is in it."],
            ["STD",
             "Standard deviation of those experimental values (shown for a single molecule)."],
            ["chembl_ID",
             "ChEMBL identifier of the compound, or __not detected__."],
        ],
        widths=[1.0, 2.4])

    pdf.h2("Structures that cannot be processed")
    pdf.para(
        "A few structures defeat the PaDEL fingerprinter — heavily fused ring systems are "
        "the known case. They do not abort the run: they are counted under **Not "
        "processed**, listed in an expander, and their rows read **Cannot be processed by "
        "PaDEL** instead of a pIC50 value. Everything else in the file is predicted "
        "normally.")


def chapter_generation(pdf):
    pdf.chapter(5, "De novo molecule generation",
                "Select **De novo generation** in step 2. This mode needs no input from "
                "step 1 — no template or reference molecule is required.")

    pdf.h2("How it works")
    pdf.para(
        "A SMILES-RNN pretrained on drug-like ChEMBL compounds is optimized by "
        "reinforcement learning (the REINVENT algorithm) to maximise predicted pIC50 "
        "while staying inside the applicability domain. The reward is the HDAC6 consensus "
        "QSAR model itself combined with the Tanimoto applicability-domain term, so the "
        "generator and the predictor share exactly the same notion of activity.")

    pdf.h2("Run configuration")
    pdf.table(
        ["Parameter", "Default", "Meaning"],
        [
            ["Maximum molecules to return", "500",
             "Upper limit on the AD-compliant candidates kept from the run."],
            ["RL n_steps", "250", "Number of reinforcement-learning iterations."],
            ["RL batch_size", "128", "Molecules sampled at each step."],
        ],
        widths=[1.5, 0.6, 3.0])
    pdf.para(
        "Press **Run generation** to start. A GPU is used automatically when one is "
        "available, otherwise the run falls back to the CPU. There is no wall-clock "
        "timeout — a full run can take several hours on a CPU.")
    pdf.figure("07_generation_setup.png",
               "The generation mode before a run: what the run does, and its three "
               "parameters.")

    pdf.h2("What comes back")
    pdf.para(
        "Generated structures are deduplicated and checked for validity, optionally "
        "filtered by ring system, and kept only if they fall inside the applicability "
        "domain. Compounds matching the experimental dataset "
        "(datasets/HDAC6_exp_data_inchi.csv) are excluded, so the output contains new "
        "structures only. The table is ranked by predicted pIC50, highest first.")
    pdf.table(
        ["Column", "Meaning"],
        [
            ["No. / step",
             "Row number, and the RL iteration at which the structure was sampled."],
            ["generated_smiles / canonical_smiles",
             "The string produced by the generator, and the same structure after RDKit "
             "standardization."],
            ["predicted_pIC50, sigma_consensus, pIC50_with_uncertainty",
             "The consensus prediction, its epistemic uncertainty, and the two combined "
             "as pIC50 ± σ."],
            ["d_nearest",
             "Tanimoto distance to the nearest training compound in the pooled "
             "fingerprint space."],
            ["SAScore",
             "Synthetic accessibility (Ertl & Schuffenhauer, 2009); lower means easier to "
             "make."],
            ["in_AD / AD_status",
             "Applicability-domain flag and its text label."],
            ["Muegge rules",
             "Drug-likeness verdict, with the violated criteria spelled out."],
        ],
        widths=[1.2, 2.4])

    pdf.h2("Generation quality report")
    pdf.para(
        "Below the table the application reports the metrics a publication would ask for: "
        "total generated structures, validity, uniqueness, novelty against the "
        "experimental HDAC6 set, the share inside the applicability domain, and the "
        "distribution of predicted pIC50. The summary table compares generator step 0 "
        "(the prior model, before reinforcement learning) with all RL steps pooled, and "
        "adds a third column for the single RL step that reached the highest mean "
        "predicted pIC50. Both CSV files — generation_quality_comparison.csv and "
        "generation_quality_metrics.csv — can be downloaded and are also written to the "
        "results directory. An expandable **Pipeline details** section lists the RL "
        "parameters and the run directories.")

    pdf.callout(
        "Software needed for generation",
        "This mode requires the Python packages smiles-rnn, molscore and PyTorch (see "
        "requirements.txt). The optional packages useful-rdkit-utils (ring-system "
        "filtering) and sascorer (synthetic accessibility) improve post-processing when "
        "they are installed. Activity prediction and med-chem profiling need none of them.")


def chapter_medchem(pdf):
    pdf.chapter(6, "Medicinal-chemistry profiling",
                "Select **Med-chem profiling** and press __Run profiling__. The mode works "
                "both on a single structure and on an uploaded file.")

    pdf.h2("Muegge drug-likeness")
    pdf.para(
        "Seven descriptors are compared with Muegge's limits. The radar shows them "
        "rescaled to a common 0–10 range: the filled blue area is the allowed region, the "
        "orange trace is the test substance. The table beside it gives the raw values.")
    pdf.table(
        ["Descriptor", "Muegge limit"],
        [
            ["Molecular weight (MW), Da", "200 – 600"],
            ["Octanol–water partition coefficient (LogP)", "≤ 5"],
            ["Hydrogen-bond donors (HBD)", "≤ 5"],
            ["Hydrogen-bond acceptors (HBA)", "≤ 10"],
            ["Rotatable bonds", "≤ 15"],
            ["Topological polar surface area (TPSA), Å²", "≤ 150"],
            ["Number of rings", "≤ 7"],
        ],
        widths=[2.2, 1.0])
    pdf.figure("05_medchem_radar.png",
               "Drug-likeness radar and the descriptor table for one structure.")

    pdf.h2("Substructure searches")
    pdf.para(
        "Four substructure sets are screened in turn, and every hit is drawn on the "
        "molecule with the matching atoms highlighted:")
    pdf.bullets([
        "**Fragments that increase HDAC6 inhibitory activity** — substructures enriched "
        "among potent inhibitors, taken from the SHAP analysis of the consensus model. "
        "Hits here are a good sign.",
        "**Brenk filters** — 105 fragments reported by Brenk et al. as putatively toxic, "
        "chemically reactive, metabolically unstable, or responsible for poor "
        "pharmacokinetics.",
        "**PAINS filter** — pan-assay interference substructures identified by Baell and "
        "Holloway, which respond in assays irrespective of the protein target.",
        "**Toxicophore alerts** — fragments associated with toxicity, each reported with "
        "the Tanimoto coefficient between the whole molecule and the matched fragment.",
    ])
    pdf.figure("06_medchem_alerts.png",
               "Brenk filter hits, with the matching atoms highlighted on the structure.")

    pdf.h2("Profiling a file")
    pdf.para(
        "For CSV and SDF input the same checks run on every molecule and are collected "
        "into one table, with counters above it for the number of PAINS, Brenk and "
        "toxicophore hits. The columns are SMILES, Muegge rules, PAINS, PAINS_names, "
        "Brenk, Brenk_names, Toxic_alert and Toxic_alert_names; the table can be "
        "downloaded as Substructural_alerts.csv.")


def chapter_notes(pdf):
    pdf.chapter(7, "Practical notes",
                "A few things worth knowing before relying on the numbers.")

    pdf.h2("Requirements")
    pdf.bullets([
        "**Java** must be installed and on the PATH: PaDEL-Descriptor runs as a Java "
        "subprocess. On a Debian-based system the package is __default-jre__ (see "
        "packages.txt).",
        "**Python packages** are listed in requirements.txt. Only the generation mode "
        "needs smiles-rnn, molscore and PyTorch.",
    ])

    pdf.h2("Reproducibility")
    pdf.para(
        "PaDEL-Descriptor is not bit-for-bit reproducible: for a small share of "
        "structures the aromaticity perception in the underlying CDK library depends on "
        "Java hash ordering, so a few fingerprint bits can differ between two runs on the "
        "same input. The effect is small, but it does reach the model input, so a "
        "prediction may move in the third decimal place when the same file is submitted "
        "twice. Values quoted in a publication should come from a single run.")

    pdf.h2("Interpreting the output")
    pdf.bullets([
        "A prediction **inside** the applicability domain with a small σ_consensus is the "
        "case the model was built for.",
        "**Outside AD (low confidence)** does not mean the compound is inactive. It means "
        "the model has not seen anything like it, and the number should not be trusted on "
        "its own.",
        "A large σ_consensus with a small d_nearest points at a genuinely difficult "
        "molecule rather than at an unfamiliar one: the family models disagree although "
        "similar compounds exist in the training set.",
        "When a measured value exists in the curated dataset, it is always reported "
        "instead of a prediction.",
    ])

    pdf.h2("Troubleshooting")
    pdf.table(
        ["Symptom", "What to do"],
        [
            ["The CSV file is rejected",
             "Make sure it has a column named exactly **SMILES**."],
            ["Nothing happens after drawing a structure",
             "Click **Apply** in the Ketcher editor; the standardized structure must "
             "appear on the right."],
            ["Ketcher reports a kekulization error",
             "Switch to the **SMILES string** input method and paste the structure as text."],
            ["Some rows say __Cannot be processed by PaDEL__",
             "The fingerprinter failed on those structures, typically heavily fused ring "
             "systems. The rest of the file is unaffected."],
            ["A batch prediction looks stuck",
             "The PaDEL step is slow by nature. The progress bar shows how many molecules "
             "have been processed and estimates the time left."],
        ],
        widths=[1.2, 2.2])


def chapter_refs(pdf):
    pdf.chapter(8, "References")
    pdf.bullets([
        "Brenk, R. et al. Lessons learnt from assembling screening libraries for drug "
        "discovery for neglected diseases. __ChemMedChem__ **3**, 435–444 (2008).",
        "Baell, J. B. & Holloway, G. A. New substructure filters for removal of pan-assay "
        "interference compounds (PAINS) from screening libraries and for their exclusion "
        "in bioassays. __J. Med. Chem.__ **53**, 2719–2740 (2010).",
        "Muegge, I., Heald, S. L. & Brittelli, D. Simple selection criteria for drug-like "
        "chemical matter. __J. Med. Chem.__ **44**, 1841–1846 (2001).",
        "Ertl, P. & Schuffenhauer, A. Estimation of synthetic accessibility score of "
        "drug-like molecules based on molecular complexity and fragment contributions. "
        "__J. Cheminform.__ **1**, 8 (2009).",
        "Yap, C. W. PaDEL-Descriptor: an open source software to calculate molecular "
        "descriptors and fingerprints. __J. Comput. Chem.__ **32**, 1466–1474 (2011).",
        "Olivecrona, M., Blaschke, T., Engkvist, O. & Chen, H. Molecular de-novo design "
        "through deep reinforcement learning. __J. Cheminform.__ **9**, 48 (2017).",
        "OECD. __Guidance Document on the Validation of (Quantitative) "
        "Structure-Activity Relationship [(Q)SAR] Models.__ OECD Series on Testing and "
        "Assessment No. 69 (2007).",
        "Ketcher structure editor — github.com/epam/ketcher",
    ])


CHAPTERS = (
    chapter_overview,
    chapter_input,
    chapter_analysis,
    chapter_activity,
    chapter_generation,
    chapter_medchem,
    chapter_notes,
    chapter_refs,
)


def build_manual(output_path: Path) -> None:
    # First pass: lay the document out and record the page each chapter starts on.
    probe = Manual()
    probe.alias_nb_pages()
    cover(probe)
    probe.add_page()            # placeholder for the table of contents
    probe.add_page()            # chapter 1 always opens a page of its own
    for chapter in CHAPTERS:
        chapter(probe)
    entries = probe.toc_entries

    # Second pass: the same document, now with a filled-in table of contents.
    pdf = Manual()
    pdf.alias_nb_pages()
    cover(pdf)
    toc(pdf, entries)
    pdf.add_page()
    for chapter in CHAPTERS:
        chapter(pdf)

    pages = pdf.page_no()
    pdf.output(str(output_path))
    size = output_path.stat().st_size
    print(f"Written: {output_path} ({size / 1024:.0f} KB, {pages} pages)")


if __name__ == "__main__":
    build_manual(ROOT / "manual.pdf")
