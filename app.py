import cloudpickle
import numpy as np
import pandas as pd
from PIL import Image
import streamlit as st

st.set_page_config(
    page_title="ML University Project", page_icon="🎓", layout="wide"
)


@st.cache_resource
def load_artifacts():
  part_a_prep = cloudpickle.load(open("models/part_a_prep_pipe.pkl", "rb"))
  part_b_prep = cloudpickle.load(open("models/part_b_prep_pipe.pkl", "rb"))
  part_c_prep = cloudpickle.load(open("models/part_c_prep_pipe.pkl", "rb"))

  part_a_mod = cloudpickle.load(open("models/part_a_model.pkl", "rb"))
  part_b_mod = cloudpickle.load(open("models/part_b_model.pkl", "rb"))
  part_c_mod = cloudpickle.load(open("models/part_c_model.pkl", "rb"))
  return (part_a_prep, part_b_prep, part_c_prep, part_a_mod, part_b_mod, part_c_mod)


(part_a_prep_pipe, part_b_prep_pipe, part_c_prep_pipe,
 part_a_loaded_model, part_b_loaded_model, part_c_loaded_model) = load_artifacts()

st.title("Machine Learning University Project")

tab_a, tab_b, tab_c = st.tabs([
    "Part A: Student Performance",
    "Part B: Flower Classification",
    "Part C: IMDB Sentiment",
])

with tab_a:
  st.header("Part A: Numerical Model Prediction (Student Performance Regression)")
  with st.form("student_input_form"):
    st.subheader("Student Performance Inputs")
    col1, col2, col3 = st.columns(3)

    with col1:
      hours_studied = st.number_input(
          "Hours Studied", min_value=1, max_value=44, value=20
      )
      attendance = st.slider(
          "Attendance (%)", min_value=60, max_value=100, value=80
      )
      sleep_hours = st.number_input(
          "Sleep Hours", min_value=4, max_value=10, value=7
      )
      previous_scores = st.number_input(
          "Previous Scores", min_value=50, max_value=100, value=75
      )
      tutoring_sessions = st.number_input(
          "Tutoring Sessions", min_value=0, max_value=8, value=1
      )
      physical_activity = st.number_input(
          "Physical Activity (hrs/week)", min_value=0, max_value=6, value=3
      )

    with col2:
      parental_involvement = st.selectbox(
          "Parental Involvement", ["Low", "Medium", "High"]
      )
      access_to_resources = st.selectbox(
          "Access to Resources", ["Low", "Medium", "High"]
      )
      motivation_level = st.selectbox(
          "Motivation Level", ["Low", "Medium", "High"]
      )
      family_income = st.selectbox("Family Income", ["Low", "Medium", "High"])
      teacher_quality = st.selectbox(
          "Teacher Quality", ["Low", "Medium", "High"]
      )
      parental_education_level = st.selectbox(
          "Parental Education Level", ["High School", "College", "Postgraduate"]
      )

    with col3:
      extracurricular_activities = st.selectbox(
          "Extracurricular Activities", ["Yes", "No"]
      )
      internet_access = st.selectbox("Internet Access", ["Yes", "No"])
      learning_disabilities = st.selectbox(
          "Learning Disabilities", ["No", "Yes"]
      )
      school_type = st.selectbox("School Type", ["Public", "Private"])
      peer_influence = st.selectbox(
          "Peer Influence", ["Negative", "Neutral", "Positive"]
      )
      distance_from_home = st.selectbox(
          "Distance from Home", ["Near", "Moderate", "Far"]
      )
      gender = st.selectbox("Gender", ["Male", "Female"])

    submitted = st.form_submit_button("Predict Score", type="primary")

  if submitted:
    input_df = pd.DataFrame([{
        "Hours_Studied": hours_studied,
        "Attendance": attendance,
        "Parental_Involvement": parental_involvement,
        "Access_to_Resources": access_to_resources,
        "Extracurricular_Activities": extracurricular_activities,
        "Sleep_Hours": sleep_hours,
        "Previous_Scores": previous_scores,
        "Motivation_Level": motivation_level,
        "Internet_Access": internet_access,
        "Tutoring_Sessions": tutoring_sessions,
        "Family_Income": family_income,
        "Teacher_Quality": teacher_quality,
        "School_Type": school_type,
        "Peer_Influence": peer_influence,
        "Physical_Activity": physical_activity,
        "Learning_Disabilities": learning_disabilities,
        "Parental_Education_Level": parental_education_level,
        "Distance_from_Home": distance_from_home,
        "Gender": gender,
    }])

    processed_data = part_a_prep_pipe.transform(input_df)
    prediction = part_a_loaded_model.predict(processed_data)
    st.metric(
        label="Predicted Exam Score",
        value=f"{prediction[0]:.2f} / 100"
    )

with tab_b:
  st.header("Part B: Image Model Prediction (Flower Classification)")
  uploaded_image = st.file_uploader(
      "Flower Image Uploader", type=["jpg", "jpeg", "png"]
  )

  if uploaded_image is not None:
    with Image.open(uploaded_image) as image:
      image.convert("RGB").save("output_image.jpg")

    img_col, res_col = st.columns([1, 2])
    with img_col:
      st.image(
          "output_image.jpg", caption="Uploaded Flower", use_container_width=True
      )
    with res_col:
      test = part_b_prep_pipe.transform(["output_image.jpg"])
      result = part_b_loaded_model.predict(test)
      st.success(f"**Predicted Flower Class:** {result[0]}")
  else:
    st.info("Upload a flower image (`.jpg`, `.jpeg`, or `.png`) to classify it.")

with tab_c:
  st.header("Part C: Text Model Prediction (IMDB Review Classification)")
  text = st.text_area("IMDB Review", placeholder="Type or paste a movie review...")

  if text.strip() != "":
    processed_text = part_c_prep_pipe.transform(pd.Series([text]))
    if part_c_loaded_model.predict(processed_text)[0]:
      st.success("Your review is positive!")
    else:
      st.error("Your review is negative!")