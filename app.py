
import streamlit as st
import pandas as pd
import pickle

# =========================
# PAGE CONFIG
# =========================

st.set_page_config(
    page_title="Online Course Recommendation",
    page_icon="🎓",
    layout="wide"
)

# =========================
# CUSTOM CSS
# =========================

st.markdown("""
<style>

/* MAIN BACKGROUND */
.stApp {
    background: linear-gradient(
        to right,
        #0f172a,
        #1e293b
    );
    color: white;
}

/* TITLE */
.title {
    text-align: center;
    font-size: 42px;
    font-weight: bold;
    color: white;
    margin-bottom: 10px;
}

/* SUBTITLE */
.subtitle {
    text-align: center;
    font-size: 18px;
    color: #cbd5e1;
    margin-bottom: 35px;
}

/* SELECTBOX LABEL */
.stSelectbox label {

    color: #f8fafc !important;

    font-size: 18px !important;

    font-weight: 600 !important;
}

/* METRIC CARDS */
.metric-card {

    background: linear-gradient(
        135deg,
        #2563eb,
        #7c3aed
    );

    padding: 18px;

    border-radius: 16px;

    text-align: center;

    color: white;

    box-shadow: 0px 4px 12px rgba(0,0,0,0.3);

    margin-bottom: 20px;

    transition: 0.3s;
}

.metric-card:hover {

    transform: scale(1.03);
}

/* COURSE CARDS */
.course-card {

    background: white;

    color: black;

    padding: 18px;

    border-radius: 14px;

    margin-bottom: 18px;

    border-left: 6px solid #2563eb;

    box-shadow: 0px 4px 10px rgba(0,0,0,0.2);
}

/* BUTTON */
.stButton > button {

    background: linear-gradient(
        to right,
        #2563eb,
        #7c3aed
    ) !important;

    color: white !important;

    border: none !important;

    border-radius: 12px !important;

    height: 50px !important;

    width: 230px !important;

    font-size: 16px !important;

    font-weight: bold !important;

    transition: 0.3s !important;
}

.stButton > button:hover {

    transform: scale(1.05);

    color: white !important;

    background: linear-gradient(
        to right,
        #1d4ed8,
        #6d28d9
    ) !important;
}

/* SELECT BOX */
div[data-baseweb="select"] {

    background-color: white;

    border-radius: 10px;
}

/* HEADINGS */
h2, h3 {

    color: white;
}

/* DATAFRAME */
[data-testid="stDataFrame"] {

    background-color: white;

    border-radius: 12px;

    padding: 10px;
}

</style>
""", unsafe_allow_html=True)

# =========================
# LOAD FILES
# =========================

model = pickle.load(open("knn_course_model.pkl", "rb"))

tfidf = pickle.load(open("tfidf_vectorizer.pkl", "rb"))

df = pickle.load(open("course_data.pkl", "rb"))

# =========================
# RECOMMENDATION FUNCTION
# =========================

def recommend_courses(course_name, n_recommendations=5):

    idx = df[df['course_name'] == course_name].index[0]

    course_vector = tfidf.transform(
        [df.iloc[idx]['combined_features']]
    )

    distances, indices = model.kneighbors(
        course_vector,
        n_neighbors=n_recommendations + 1
    )

    recommended_indices = indices.flatten()[1:]

    recommendations = df.iloc[recommended_indices][[
        'course_name',
        'instructor',
        'difficulty_level',
        'rating',
        'course_price',
        'certification_offered'
    ]]

    return recommendations

# =========================
# TITLE SECTION
# =========================

st.markdown(
    "<div class='title'>🎓 Online Course Recommendation System</div>",
    unsafe_allow_html=True
)

st.markdown(
    "<div class='subtitle'>Discover the best courses using AI-powered recommendations.</div>",
    unsafe_allow_html=True
)

# =========================
# METRIC CARDS
# =========================

col1, col2, col3 = st.columns(3)

with col1:

    st.markdown(f"""
    <div class="metric-card">
        <h2>{df['course_name'].nunique()}</h2>
        <p>Total Courses</p>
    </div>
    """, unsafe_allow_html=True)

with col2:

    st.markdown(f"""
    <div class="metric-card">
        <h2>{df['instructor'].nunique()}</h2>
        <p>Instructors</p>
    </div>
    """, unsafe_allow_html=True)

with col3:

    st.markdown(f"""
    <div class="metric-card">
        <h2>{round(df['rating'].mean(),1)}</h2>
        <p>Average Rating</p>
    </div>
    """, unsafe_allow_html=True)

st.write("")

# =========================
# SELECT COURSE
# =========================

st.subheader("📚 Select a Course")

course_list = sorted(df['course_name'].unique())

selected_course = st.selectbox(
    "Choose your preferred course",
    course_list
)

st.write("")

# =========================
# BUTTON
# =========================

if st.button("🚀 Recommend Courses"):

    recommendations = recommend_courses(selected_course)

    st.subheader("✨ Recommended Courses")

    for index, row in recommendations.iterrows():

        st.markdown(f"""
        <div class="course-card">

        <h3 style="color:#2563eb; margin-bottom:10px;">
        {row['course_name']}
        </h3>

        <p><b>👨‍🏫 Instructor:</b> {row['instructor']}</p>

        <p><b>📈 Difficulty:</b> {row['difficulty_level']}</p>

        <p><b>⭐ Rating:</b> {row['rating']}</p>

        <p><b>💰 Price:</b> ${row['course_price']}</p>

        <p><b>🎖 Certification:</b> {row['certification_offered']}</p>

        </div>
        """, unsafe_allow_html=True)

# =========================
# DATASET PREVIEW
# =========================

with st.expander("📊 View Dataset Preview"):

    st.dataframe(df.head(20))

