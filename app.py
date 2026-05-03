import streamlit as st
import pandas as pd
import pickle


sc = pickle.load(open('stander_scale.pkl','rb'))
model = pickle.load(open('svc.pkl','rb'))


st.title("Breast Cancer Detection")


with st.form("form1"):
    mean_radius = st.number_input('Mean Radius')
    mean_texture = st.number_input('Mean Texture')
    mean_perimeter = st.number_input('Mean Perimeter')
    mean_area = st.number_input('Mean Area')
    mean_smoothness = st.number_input('Mean Smoothness')
    mean_compactness = st.number_input('Mean Compactness')
    mean_concavity = st.number_input('Mean Concavity')
    mean_concave_points = st.number_input('Mean Concave Coints')
    mean_symmetry = st.number_input('Mean Symmetry')
    mean_fractal_dimension = st.number_input('Mean fractal dimension')
    radius_error = st.number_input('Radius error')
    texture_error = st.number_input('Texture Error')
    perimeter_error = st.number_input('Perimeter Error')
    area_error = st.number_input('area error')
    smoothness_error = st.number_input('Smoothness Error')
    compactness_error = st.number_input('compactness Error')
    concavity_error = st.number_input('concavity Error')
    concave_points_error = st.number_input('Concave Points Error')
    symmetry_error  = st.number_input('Symmetry Error')
    fractal_dimension_error = st.number_input('Fractal Dimension Error')
    worst_radius = st.number_input('worst radius')
    worst_texture = st.number_input('worst texture')
    worst_perimeter = st.number_input('worst_perimeter')
    worst_area = st.number_input('worst area')
    worst_smoothness = st.number_input('worst smoothness')
    worst_compactness = st.number_input('Worst Compactness')
    worst_concavity = st.number_input('worst_concavity')
    worst_concave_points = st.number_input('worst concave points')
    worst_symmetry = st.number_input('worst symmetry')
    worst_fractal_dimension = st.number_input('worst fractal dimension')

    predict = st.form_submit_button('Predict')

    data = {
        'mean radius':mean_radius,
        'mean texture':mean_texture,
        'mean perimeter':mean_perimeter,
        'mean area': mean_area,
        'mean smoothness' : mean_smoothness,
        'mean compactness' : mean_compactness,
        'mean concavity' : mean_concavity,
        'mean concave points' : mean_concave_points,
        'mean symmetry' : mean_symmetry,
        'mean fractal dimension' : mean_fractal_dimension,
        'radius error' : radius_error,
        'texture error' : texture_error,
        'perimeter error' : perimeter_error,
        'area error' : area_error,
        'smoothness error' : smoothness_error,
        'compactness error' : compactness_error,
        'concavity error' : concavity_error,
        'concave points error' : concave_points_error,
        'symmetry error' : symmetry_error,
        'fractal dimension error' : fractal_dimension_error,
        'worst radius' : worst_radius,
        'worst texture' : worst_texture,
        'worst perimeter' : worst_perimeter,
        'worst area':worst_area,
        'worst smoothness': worst_smoothness,
        'worst compactness': worst_compactness,
        'worst concavity': worst_concavity,
        'worst concave points': worst_concave_points,
        'worst symmetry': worst_symmetry,
        'worst fractal dimension': worst_fractal_dimension
    }

    data = pd.DataFrame(data, index=[0])
    data

    data = sc.transform(data)
    y_pred = model.predict(data)
    y_pred