
"""
Interface Gradio pour le Simulateur de Capital Humain du Gabon
Auteur : Anguilet Joan-Yves Darys
Master 2 Data Science - 2024/2025
"""

import gradio as gr
import pandas as pd
import joblib
import os
from fpdf import FPDF
import datetime

# Chargement du modèle
MODEL_PATH = os.path.join(os.path.dirname(__file__), '..', 'models', 'best_hci_model.pkl')
DATA_PATH = os.path.join(os.path.dirname(__file__), '..', 'data', 'processed', 'hci_dataset_complet.csv')

model = joblib.load(MODEL_PATH)
df = pd.read_csv(DATA_PATH)
df_gabon = df[df['Code_Pays'] == 'GAB'].sort_values('Annee')

FEATURES = ['GDP_Per_Capita', 'Life_Expectancy', 'Infant_Mortality_Rate',
            'Health_Expenditure_Capita', 'Edu_Expenditure', 'Primary_Enrollment_Rate',
            'Secondary_Enrollment_Rate', 'Urbanization_Rate', 'Unemployment_Rate',
            'PASEC_Score', 'HCI_Lag_1']

def generate_pdf(hci, interpretation, inputs_dict):
    pdf = FPDF()
    pdf.add_page()
    
    # Header with colors
    pdf.set_fill_color(0, 51, 102) # Dark blue
    pdf.rect(0, 0, 210, 40, 'F')
    
    pdf.set_text_color(255, 255, 255)
    pdf.set_font("helvetica", "B", 20)
    pdf.cell(0, 20, "Rapport de Prediction ICH", ln=True, align='C')
    pdf.set_font("helvetica", "I", 12)
    pdf.cell(0, 10, "Simulateur de Capital Humain - Gabon", ln=True, align='C')
    
    pdf.set_text_color(0, 0, 0)
    pdf.ln(20)
    
    # Date and Meta
    pdf.set_font("helvetica", size=10)
    pdf.cell(0, 10, f"Date du rapport : {datetime.datetime.now().strftime('%d/%m/%Y %H:%M:%S')}", ln=True, align='R')
    pdf.ln(5)
    
    # Section: Results
    pdf.set_font("helvetica", "B", 14)
    pdf.set_fill_color(230, 230, 230)
    pdf.cell(0, 10, " 1. Resultats de la Simulation", ln=True, fill=True)
    pdf.ln(5)
    
    pdf.set_font("helvetica", "B", 16)
    pdf.set_text_color(0, 102, 51) # Dark green
    pdf.cell(0, 15, f"Indice de Capital Humain (ICH) : {hci}", ln=True, align='C')
    
    pdf.set_font("helvetica", "B", 12)
    pdf.set_text_color(0, 0, 0)
    pdf.multi_cell(0, 10, f"Interpretation : {interpretation}", align='C')
    pdf.ln(10)
    
    # Section: Inputs
    pdf.set_font("helvetica", "B", 14)
    pdf.set_fill_color(230, 230, 230)
    pdf.cell(0, 10, " 2. Parametres utilises", ln=True, fill=True)
    pdf.ln(5)
    
    pdf.set_font("helvetica", size=11)
    col_width = 90
    for label, val in inputs_dict.items():
        pdf.set_font("helvetica", "B", 11)
        pdf.cell(col_width, 8, f"{label} :", border=0)
        pdf.set_font("helvetica", size=11)
        pdf.cell(col_width, 8, f"{val}", border=0, ln=True)
    
    pdf.ln(10)
    pdf.set_font("helvetica", "I", 8)
    pdf.cell(0, 10, "Ce rapport a ete genere automatiquement par le Gabon HCI Predictor.", align='C')
    
    pdf_filename = "Rapport_Simulation_HCI_Gabon.pdf"
    pdf.output(pdf_filename)
    return pdf_filename

def predict_hci(gdp_per_capita, life_expectancy, infant_mortality,
                health_expenditure, edu_expenditure, primary_enrollment,
                secondary_enrollment, urbanization, unemployment, pasec_score):
    latest = df_gabon.iloc[-1]

    features = {
        'GDP_Per_Capita': gdp_per_capita,
        'Life_Expectancy': life_expectancy,
        'Infant_Mortality_Rate': infant_mortality,
        'Health_Expenditure_Capita': health_expenditure,
        'Edu_Expenditure': edu_expenditure,
        'Primary_Enrollment_Rate': primary_enrollment,
        'Secondary_Enrollment_Rate': secondary_enrollment,
        'Urbanization_Rate': urbanization,
        'Unemployment_Rate': unemployment,
        'PASEC_Score': pasec_score,
        'HCI_Lag_1': latest.get('HCI', 0.45)
    }

    X_input = pd.DataFrame([features])[FEATURES]
    hci_prediction = model.predict(X_input)[0]
    hci_round = round(hci_prediction, 3)

    if hci_prediction < 0.35:
        interpretation = "Capital humain très faible - Action urgente requise"
    elif hci_prediction < 0.45:
        interpretation = "Capital humain faible - Améliorations nécessaires"
    elif hci_prediction < 0.55:
        interpretation = "Capital humain modéré - Progrès en cours"
    elif hci_prediction < 0.65:
        interpretation = "Capital humain satisfaisant - Proche des standards internationaux"
    else:
        interpretation = "Capital humain élevé - Bonnes performances"

    # Mapping for PDF
    inputs_labels = {
        "PIB par habitant ($ PPA)": gdp_per_capita,
        "Espérance de vie (années)": life_expectancy,
        "Mortalité infantile (/1000)": infant_mortality,
        "Dépenses santé/hab ($)": health_expenditure,
        "Dépenses éducation (% PIB)": edu_expenditure,
        "Scolarisation primaire (%)": primary_enrollment,
        "Scolarisation secondaire (%)": secondary_enrollment,
        "Taux d'urbanisation (%)": urbanization,
        "Taux de chômage (%)": unemployment,
        "Score PASEC": pasec_score
    }
    
    pdf_path = generate_pdf(hci_round, interpretation, inputs_labels)

    return hci_round, interpretation, pdf_path

# Calcul des valeurs par défaut
latest = df_gabon.iloc[-1]
default_vals = {
    'gdp': latest.get('GDP_Per_Capita', 8000),
    'le': latest.get('Life_Expectancy', 68),
    'im': latest.get('Infant_Mortality_Rate', 45),
    'he': latest.get('Health_Expenditure_Capita', 250),
    'ee': latest.get('Edu_Expenditure', 5.0),
    'per': latest.get('Primary_Enrollment_Rate', 90),
    'ser': latest.get('Secondary_Enrollment_Rate', 60),
    'ur': latest.get('Urbanization_Rate', 85),
    'unemp': latest.get('Unemployment_Rate', 20),
    'pasec': latest.get('PASEC_Score', 450)
}

# Design de l'interface avec gr.Blocks
with gr.Blocks(theme="soft", title="🧬 Gabon HCI Predictor") as app:
    gr.Markdown("""
    # 🧬 Simulateur de Capital Humain - Gabon
    Simulez l'impact des politiques publiques sur l'Indice de Capital Humain (ICH).
    """)
    
    with gr.Row():
        with gr.Column():
            gr.Markdown("### Paramètres d'entrée")
            gdp_in = gr.Slider(1000, 30000, value=default_vals['gdp'], label="PIB par habitant ($ PPA)")
            le_in = gr.Slider(50, 85, value=default_vals['le'], label="Espérance de vie (années)")
            im_in = gr.Slider(5, 150, value=default_vals['im'], label="Mortalité infantile (/1000)")
            he_in = gr.Slider(20, 2000, value=default_vals['he'], label="Dépenses santé/hab ($)")
            ee_in = gr.Slider(1, 15, value=default_vals['ee'], label="Dépenses éducation (% PIB)")
            per_in = gr.Slider(50, 100, value=default_vals['per'], label="Scolarisation primaire (%)")
            ser_in = gr.Slider(10, 100, value=default_vals['ser'], label="Scolarisation secondaire (%)")
            ur_in = gr.Slider(10, 100, value=default_vals['ur'], label="Taux d'urbanisation (%)")
            unemp_in = gr.Slider(1, 50, value=default_vals['unemp'], label="Taux de chômage (%)")
            pasec_in = gr.Slider(300, 600, value=default_vals['pasec'], label="Score PASEC")
            
            btn = gr.Button("Submit", variant="primary")
            
        with gr.Column():
            gr.Markdown("### Résultats de la prédiction")
            hci_out = gr.Number(label="Indice de Capital Humain (ICH) Prédit")
            interp_out = gr.Textbox(label="Interprétation")
            
            gr.Markdown("### Rapport de simulation")
            pdf_out = gr.File(label="Télécharger le rapport PDF")

    btn.click(
        fn=predict_hci,
        inputs=[gdp_in, le_in, im_in, he_in, ee_in, per_in, ser_in, ur_in, unemp_in, pasec_in],
        outputs=[hci_out, interp_out, pdf_out]
    )

if __name__ == "__main__":
    app.launch()
