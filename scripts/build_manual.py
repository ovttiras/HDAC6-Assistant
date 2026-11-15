"""Build manual.pdf for the HDAC6 Assistant web application."""
from pathlib import Path

from fpdf import FPDF


class ManualPDF(FPDF):
    def header(self):
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(100, 100, 100)
        self.cell(0, 8, "HDAC6 Assistant - User Manual", align="R", new_x="LMARGIN", new_y="NEXT")
        self.ln(2)

    def footer(self):
        self.set_y(-12)
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(100, 100, 100)
        self.cell(0, 8, f"Page {self.page_no()}", align="C")

    def section_title(self, title: str):
        self.set_font("Helvetica", "B", 13)
        self.set_text_color(0, 0, 0)
        w = self.w - self.l_margin - self.r_margin
        self.multi_cell(w, 7, title)
        self.ln(2)

    def body(self, text: str):
        self.set_font("Helvetica", "", 10)
        self.set_text_color(0, 0, 0)
        w = self.w - self.l_margin - self.r_margin
        self.multi_cell(w, 5, text)
        self.ln(2)

    def bullet(self, text: str):
        self.set_font("Helvetica", "", 10)
        w = self.w - self.l_margin - self.r_margin
        self.multi_cell(w, 5, f"  -  {text}")


def build_manual(output_path: Path) -> None:
    pdf = ManualPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.set_margins(18, 15, 18)

    # --- Page 1: Title & Overview ---
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 16)
    pdf.multi_cell(0, 8, "Manual of HDAC6 Assistant\nopen-source software")
    pdf.ln(4)
    pdf.set_font("Helvetica", "", 11)
    pdf.multi_cell(
        0,
        6,
        "HDAC6 Assistant is a web application for the generation and evaluation of "
        "chemical compounds as potential HDAC6 inhibitors. The software combines "
        "de novo molecule generation (SMILES-RNN with reinforcement learning), "
        "QSAR-based activity prediction, applicability-domain assessment, "
        "drug-likeness evaluation (Muegge rules), and structural alert screening "
        "(Brenk filters and PAINS).",
    )
    pdf.ln(3)
    pdf.section_title("Appearance of the main window")
    pdf.body(
        "The main page displays five capability panels: Molecule generation, "
        "Machine learning (QSAR), OECD guidelines (applicability domain), "
        "Muegge's rules, and Structural Alerts. A download button provides this manual."
    )

    pdf.section_title("Step 1. Draw molecule or select input molecular files")
    pdf.body(
        "If you want to draw the structure of a chemical compound, use the built-in "
        "chemical editor Ketcher (https://github.com/epam/ketcher). After creating "
        "the structure, use two buttons: (1) \"Reset\" - delete the structure to "
        "create a new one; (2) \"Apply\" - transfer the structure for further analysis "
        "or generation in Step 2."
    )
    pdf.body(
        "After clicking the \"Apply\" button, make sure that the structure has been "
        "created. If successful, its SMILES will be displayed under the chemical editor."
    )
    pdf.body(
        "If you choose SMILES, paste the SMILES representation of the desired chemical "
        "structure and press Ctrl+Enter. If the entered structure is correct, the "
        "application will generate a 2D image of the compound. DON'T FORGET TO CLICK "
        "THE \"APPLY\" BUTTON when using the Ketcher editor."
    )

    # --- Page 2: Input methods ---
    pdf.add_page()
    pdf.body(
        "If the entered structure is incorrect, the application reports an error. "
        "If Ketcher export fails aromatic bond assignment (kekulization), switch to "
        "the SMILES input method and paste the same structure as text."
    )
    pdf.body(
        "If you choose a file *.sdf or *.csv containing multiple chemical structures, "
        "click the \"Browse files\" button and upload the file. For *.csv files, "
        "the file must contain a column named \"SMILES\"."
    )
    pdf.body(
        "If incorrect structures are detected in an *.sdf or *.csv file, the "
        "corresponding information appears in the section "
        "\"CHEMICAL STRUCTURE VALIDATION AND STANDARDIZATION\"."
    )

    pdf.section_title("Step 2. Select analysis mode")
    pdf.body(
        "In Step 2, choose one of the following modes from the drop-down menu:"
    )
    pdf.bullet(
        "HDAC6 - predict HDAC6 inhibitor activity (pIC50) for the input structure(s)."
    )
    pdf.bullet(
        "Molecule generation (SMILES-RNN) - generate new candidate HDAC6 inhibitors "
        "de novo; no reference structure from Step 1 is required."
    )
    pdf.bullet(
        "Muegge rules, PAINS, Brenk structural alerts, Substructural search - "
        "evaluate drug-likeness and detect undesirable substructures."
    )

    # --- Page 3: HDAC6 prediction ---
    pdf.add_page()
    pdf.section_title("Step 2a. HDAC6 activity prediction")
    pdf.body(
        "Select \"HDAC6\" and click the \"Run predictions!\" button. "
        "The QSAR model is a weighted CatBoost consensus of five descriptor families - "
        "ECFP4, MACCS, RDKit 2D, PubChem and Klekota-Roth (late fusion; non-negative "
        "simplex weights fitted on out-of-fold training predictions). "
        "Uncertainty is dual-component: epistemic sigma_consensus (weighted std of "
        "family predictions around the consensus mean) and structural AD via "
        "nearest-neighbour Tanimoto distance on the concatenated SHAP-mRMR pooled "
        "binary fingerprints (ECFP4, MACCS, PubChem, Klekota-Roth; RDKit 2D descriptors "
        "are excluded from the AD metric), cutoff = mean + 0.5*SD of training "
        "nearest neighbours. Outside-AD molecules are flagged as low confidence."
    )
    pdf.section_title("Step 3. Prediction results (HDAC6 mode)")
    pdf.body(
        "The form of presentation depends on the input format. For a single molecule "
        "(Ketcher or SMILES), results are displayed on screen. For *.sdf or *.csv files, "
        "results for valid structures are shown in a downloadable table."
    )
    pdf.body("The final table \"Prediction results\" contains the following columns:")
    pdf.bullet("SMILES - chemical structure in SMILES notation.")
    pdf.bullet(
        "Predicted pIC50 +/- sigma_consensus - predicted HDAC6 inhibitory activity "
        "reported with epistemic uncertainty (weighted consensus std). If experimental "
        "data is available in ChEMBL, the label \"see experimental value\" is displayed."
    )
    pdf.bullet(
        "d_nearest (Tanimoto) - Tanimoto distance to the nearest training-set neighbour."
    )
    pdf.bullet(
        "Applicability domain_HDAC6 - AD status (Inside AD, or Outside AD / low "
        "confidence). If experimental data is available in ChEMBL, \"-\" is displayed."
    )
    pdf.bullet(
        "Experimental value, pIC50 - experimental data from ChEMBL (average if multiple "
        "values exist)."
    )
    pdf.bullet(
        "STD - standard deviation of experimental activity values from ChEMBL."
    )
    pdf.bullet("chembl_ID - ChEMBL identifier of the molecule.")

    # --- Page 4: Molecule generation ---
    pdf.add_page()
    pdf.section_title("Step 2b. Molecule generation (SMILES-RNN)")
    pdf.body(
        "Select \"Molecule generation (SMILES-RNN)\" in Step 2. This mode generates "
        "new candidate HDAC6 inhibitors using a SMILES-RNN model pretrained on "
        "drug-like compounds from ChEMBL. The model is optimized via reinforcement "
        "learning (REINVENT algorithm) to maximize predicted pIC50 values while "
        "ensuring applicability-domain compliance. A weighted CatBoost consensus QSAR model "
        "serves as the core of the RL reward function."
    )
    pdf.body(
        "Input requirements: none. Generation is driven solely by the HDAC6 consensus "
        "QSAR reward (weighted pIC50 combined with the Tanimoto applicability domain), "
        "so no template or reference molecule has to be supplied in Step 1."
    )
    pdf.body("Generation parameters (adjustable before running):")
    pdf.bullet(
        "Maximum molecules to return (default 500) - the maximum number of "
        "AD-compliant candidates kept from the RL run."
    )
    pdf.bullet("RL n_steps (default 250) - number of reinforcement-learning iterations.")
    pdf.bullet("RL batch_size (default 128) - batch size for each RL step.")
    pdf.body(
        "Click \"Run generation!\" to start the pipeline. GPU is used automatically "
        "when available; otherwise CPU execution is selected. There is no wall-clock "
        "timeout: a full run can take several hours on CPU."
    )

    # --- Page 5: Generation results & filtering ---
    pdf.add_page()
    pdf.section_title("Step 3. Generation results")
    pdf.body(
        "Generated structures undergo deduplication, validity checks, and optional "
        "ring-system filtering. Only molecules inside the QSAR applicability domain "
        "(in_AD >= 0.5) are retained. Compounds matching structures in the experimental "
        "HDAC6 dataset (HDAC6_exp_data_inchi.csv) are excluded. Results are ranked "
        "by predicted pIC50 (descending)."
    )
    pdf.body("The results table contains the following columns:")
    pdf.bullet("No. - row number.")
    pdf.bullet("step - RL iteration at which the structure was sampled.")
    pdf.bullet("generated_smiles - SMILES string produced by the generative model.")
    pdf.bullet("canonical_smiles - canonical SMILES after RDKit standardization.")
    pdf.bullet("predicted_pIC50 - QSAR-predicted HDAC6 inhibitory activity.")
    pdf.bullet(
        "sigma_consensus and pIC50_with_uncertainty - epistemic uncertainty of the "
        "consensus and the manuscript-style report pIC50 +/- sigma_consensus."
    )
    pdf.bullet(
        "d_nearest - Tanimoto distance to the nearest training-set neighbour in the "
        "pooled binary fingerprint space."
    )
    pdf.bullet(
        "SAScore - Synthetic Accessibility Score (Ertl & Schuffenhauer, 2009); "
        "lower values indicate easier synthetic access."
    )
    pdf.bullet("in_AD and AD_status - applicability-domain flag and its text label.")
    pdf.bullet(
        "Muegge rules - compliance with Muegge drug-likeness criteria "
        "(Compliant / Non-compliant with violation details)."
    )
    pdf.body(
        "Summary metrics are displayed above the table: initial generated count, "
        "valid unique structures, inside-AD count, and excluded experimental matches. "
        "A Generation quality report then lists publication metrics: total generated "
        "structures, validity, uniqueness, novelty versus the experimental HDAC6 set "
        "(HDAC6_exp_data_inchi.csv), proportion inside the applicability domain, "
        "and predicted pIC50 distributions. The summary table compares generator step 0 "
        "(prior model, before RL) with all RL steps 1-N pooled (agent model) and adds a "
        "third column for the single RL step with the highest mean predicted pIC50. "
        "Download buttons save generation_quality_comparison.csv and "
        "generation_quality_metrics.csv; both files are also written to the results "
        "directory. An expandable Pipeline details section shows RL parameters and run "
        "directories. Click Download generated molecules as CSV to save the ranked "
        "candidate list."
    )

    # --- Page 6: Muegge, Brenk, PAINS ---
    pdf.add_page()
    pdf.section_title("Step 2c. Muegge rules and structural alerts")
    pdf.body(
        "Select \"Muegge rules, PAINS, Brenk structural alerts, Substructural search\" "
        "and click \"Run predictions!\". HDAC6 Assistant evaluates compliance with "
        "Muegge's drug-likeness rules. Results are displayed in tabular form and as a "
        "Bioavailability Radar for visual assessment of lipophilicity (log P), "
        "molecular weight (MW), hydrogen bond donors (HBD), hydrogen bond acceptors "
        "(HBA), rotatable bonds, TPSA, and ring count against Muegge limits."
    )
    pdf.body(
        "The application also detects widely used medicinal-chemistry structural alerts:"
    )
    pdf.bullet(
        "Brenk filters - 105 fragments identified by Brenk et al. [Brenk, R. et al. "
        "Lessons learnt from assembling screening libraries for drug discovery for "
        "neglected diseases. ChemMedChem 3, 435-444 (2008).] as putatively toxic, "
        "chemically reactive, metabolically unstable, or associated with poor "
        "pharmacokinetics."
    )
    pdf.bullet(
        "PAINS (pan-assay interference compounds) - substructures identified by "
        "Baell et al. [Baell, J. B. & Holloway, G. A. New substructure filters for "
        "removal of pan-assay interference compounds (PAINS) from screening libraries "
        "and for their exclusion in bioassays. J. Med. Chem. 53, 2719-2740 (2010).] "
        "that yield false-positive biological responses."
    )
    pdf.body(
        "HDAC6 Assistant returns warnings if such moieties are found in the molecule "
        "under evaluation."
    )
    pdf.ln(4)
    pdf.section_title("Software requirements for molecule generation")
    pdf.body(
        "Molecule generation requires the Python packages smiles-rnn, molscore, and "
        "PyTorch (see requirements.txt). Optional packages useful-rdkit-utils (ring-system "
        "filtering) and sascorer (SAScore calculation) enhance post-processing when "
        "available."
    )

    pdf.output(str(output_path))
    print(f"Written: {output_path} ({output_path.stat().st_size} bytes)")


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    build_manual(root / "manual.pdf")
