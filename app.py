import gradio as gr
import pandas as pd
import pickle
import numpy as np

# Load model
with open("student_rf_pipeline.pkl", "rb") as file:
    model = pickle.load(file)

# Main prediction function
def predict_gpa(
    gender, age, address, famsize, pstatus,
    M_edu, F_edu, M_job, F_job
):

    input_df = pd.DataFrame([[
        gender, age, address, famsize, pstatus,
        M_edu, F_edu, M_job, F_job
    ]],
    columns=[
        'gender', 'age', 'address', 'famsize', 'pstatus',
        'M_edu', 'F_edu', 'M_job', 'F_job'
    ])

    prediction = model.predict(input_df)[0]

    return f"Predicted GPA: {prediction}"


# Inputs
inputs = [
    gr.Radio(["M", "F"], label="Gender"),
    gr.Number(label="Age", value=18),
    gr.Radio(["Urban", "Rural"], label="Address"),
    gr.Radio(["GT3", "LE3"], label="Family Size"),
    gr.Radio(["Together", "Apart"], label="Parent Status"),
    gr.Slider(0, 4, step=1, label="Mother's Education"),
    gr.Slider(0, 4, step=1, label="Father's Education"),
    gr.Dropdown(
        ["At_home", "Health", "Other", "Services", "Teacher"],
        label="Mother's Job"
    ),
    gr.Dropdown(
        ["Teacher", "Other", "Services", "Health", "Business", "Farmer"],
        label="Father's Job"
    )
]

# Interface
app = gr.Interface(
    fn=predict_gpa,
    inputs=inputs,
    outputs="text",
    title="HSC Predictor"
)

# Launch
app.launch(share = True)