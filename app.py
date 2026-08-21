import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder

# Page configuration
st.set_page_config(page_title="IMDb India Movies", page_icon="🎬", layout="wide")

@st.cache_data
def load_data():
    try:
        df = pd.read_csv("cleaned_data.csv")
        return df
    except FileNotFoundError:
        st.error("cleaned_data.csv not found! Please run the data cleaning script first.")
        st.stop()

df = load_data()

st.sidebar.title("Navigation")
page = st.sidebar.radio("Go to", ["EDA & Visualizations", "Rating Predictor"])

if page == "EDA & Visualizations":
    st.title("🎬 Exploratory Data Analysis")
    st.markdown("Explore the IMDb Indian Movies dataset.")
    
    st.subheader("Data Preview")
    st.write(df.head().to_html(classes='table table-striped'), unsafe_allow_html=True)
    
    st.subheader("Summary Statistics")
    st.write(df.describe().to_html(classes='table table-striped'), unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Distribution of Ratings")
        fig, ax = plt.subplots(figsize=(8, 5))
        sns.histplot(df['Rating'], bins=20, kde=True, ax=ax, color='skyblue')
        st.pyplot(fig)
        
    with col2:
        st.subheader("Movies Released per Year")
        fig, ax = plt.subplots(figsize=(8, 5))
        sns.histplot(df['Year'], bins=30, kde=True, ax=ax, color='salmon')
        st.pyplot(fig)

    st.subheader("Top 10 Directors by Number of Movies")
    top_directors = df['Director'].value_counts().head(10)
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.barplot(x=top_directors.values, y=top_directors.index, ax=ax, palette="viridis")
    st.pyplot(fig)

elif page == "Rating Predictor":
    st.title("⭐ Movie Rating Predictor")
    st.markdown("Predict the IMDb rating of an Indian movie based on its features.")
    
    # Simple ML Model Training
    @st.cache_resource
    def train_model(data):
        df_ml = data.copy()
        
        # Encoding categorical features
        cat_cols = ["Genre", "Director", "Actor 1", "Actor 2", "Actor 3"]
        encoders = {}
        for col in cat_cols:
            le = LabelEncoder()
            df_ml[col] = df_ml[col].astype(str)
            df_ml[col] = le.fit_transform(df_ml[col].values)
            encoders[col] = le
            
        X = df_ml.drop(columns=["Name", "Rating"])
        y = df_ml["Rating"]
        
        # Using a subset of data or limiting estimators to keep the training fast
        model = RandomForestRegressor(n_estimators=50, max_depth=10, random_state=42)
        model.fit(X, y)
        
        return model, encoders, X.columns

    with st.spinner("Training the prediction model..."):
        model, encoders, feature_cols = train_model(df)
        
    st.success("Model ready for predictions!")
    
    st.subheader("Enter Movie Details")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        year = st.number_input("Year", min_value=1900, max_value=2026, value=2023)
        duration = st.number_input("Duration (minutes)", min_value=30, max_value=300, value=120)
        
    with col2:
        votes = st.number_input("Number of Votes", min_value=0, max_value=1000000, value=100)
        
        # For Genre, get unique genres
        all_genres = sorted(df["Genre"].astype(str).unique())
        genre = st.selectbox("Genre", all_genres)
        
    with col3:
        # Directors and actors lists
        all_directors = sorted(df["Director"].astype(str).unique())
        director = st.selectbox("Director", all_directors)
        
        # Filter dataframe by selected director to get relevant actors
        filtered_df = df[df["Director"] == director]
        
        all_actors1 = sorted(filtered_df["Actor 1"].astype(str).unique())
        actor1 = st.selectbox("Actor 1", all_actors1)
        
    col4, col5 = st.columns(2)
    with col4:
        all_actors2 = sorted(filtered_df["Actor 2"].astype(str).unique())
        actor2 = st.selectbox("Actor 2", all_actors2)
    with col5:
        all_actors3 = sorted(filtered_df["Actor 3"].astype(str).unique())
        actor3 = st.selectbox("Actor 3", all_actors3)
        
    if st.button("Predict Rating", use_container_width=True):
        # Encode inputs
        input_data = {
            "Year": year,
            "Duration": duration,
            "Genre": genre,
            "Votes": votes,
            "Director": director,
            "Actor 1": actor1,
            "Actor 2": actor2,
            "Actor 3": actor3
        }
        
        # Apply encoding
        input_df = pd.DataFrame([input_data])
        
        for col in ["Genre", "Director", "Actor 1", "Actor 2", "Actor 3"]:
            try:
                # Transform using the label encoder
                input_df[col] = encoders[col].transform(input_df[col].astype(str))
            except ValueError:
                # If a new category is somehow entered, set to an unknown mapping or mode
                input_df[col] = -1
                
        # Reorder columns to match training
        input_df = input_df[feature_cols]
        
        prediction = model.predict(input_df)[0]
        
        st.markdown(f"### Predicted IMDb Rating: **{prediction:.1f} / 10** ⭐")
