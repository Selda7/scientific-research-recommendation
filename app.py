import sys
import numpy as np
import os
import streamlit as st
import certifi
from pyspark.sql.functions import concat_ws
from pymongo import MongoClient
from pyspark.sql import SparkSession
from pyspark.sql.functions import (
    col,
    lower,
    regexp_replace,
    trim,
    udf
)
from pyspark.sql.types import DoubleType
from pyspark.ml.feature import RegexTokenizer, StopWordsRemover, HashingTF

# ==========================================
# 1. Streamlit Configuration
# ==========================================

st.set_page_config(
    page_title="Scientific Research Discovery",
    page_icon="📚",
    layout="wide"
)


st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    .stApp {
        background-color: #F5F7FB;
        font-family: 'Inter', sans-serif;
    }

    [data-testid="stHeader"] {
        background: transparent;
    }

    .block-container {
        max-width: 1150px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }

    .hero {
        background: linear-gradient(120deg, #14263D, #244C78);
        padding: 38px 35px;
        border-radius: 18px;
        color: white;
        margin-bottom: 25px;
    }

    .hero-label {
        color: #A9C9EF;
        font-size: 12px;
        font-weight: 700;
        letter-spacing: 2px;
    }

    .hero h1 {
        color: white;
        font-size: 34px;
        font-weight: 800;
        margin: 15px 0 10px 0;
    }

    .hero p {
        color: #D9E5F2;
        font-size: 15px;
        margin-bottom: 0;
    }

    .section-title {
        color: #18324F;
        font-size: 23px;
        font-weight: 750;
        margin: 25px 0 15px 0;
    }

    .paper-card {
        background: white;
        border: 1px solid #E5EAF1;
        border-radius: 13px;
        padding: 21px;
        margin: 12px 0;
        box-shadow: 0 3px 12px rgba(20, 38, 61, 0.04);
    }

    .paper-title {
        color: #18324F;
        font-size: 17px;
        font-weight: 700;
        line-height: 1.5;
        margin-bottom: 13px;
    }

    .paper-meta {
        color: #64748B;
        font-size: 13px;
        margin-bottom: 13px;
    }

    .similarity {
        color: #167D65;
        background: #E8F6F1;
        padding: 6px 11px;
        border-radius: 7px;
        font-size: 13px;
        font-weight: 700;
        display: inline-block;
    }

    .stButton > button {
        background: #2563EB;
        color: white;
        border: none;
        border-radius: 9px;
        font-weight: 650;
        padding: 10px 22px;
        transition: 0.2s;
    }

    .stButton > button:hover {
        background: #194DBB;
        color: white;
        border: none;
    }

    [data-testid="stMetric"] {
        background: white;
        border: 1px solid #E5EAF1;
        padding: 18px;
        border-radius: 12px;
    }

    div[data-baseweb="input"] > div,
    div[data-baseweb="select"] > div {
        border-radius: 9px;
        border-color: #DCE3ED;
    }

    #MainMenu, footer {
        visibility: hidden;
    }
</style>

<div class="hero">
    <div class="hero-label">INTELLIGENT RESEARCH PLATFORM</div>
    <h1>Discover Research That Matters.</h1>
    <p>
        Explore scientific publications and discover relevant
        research based on your academic interests.
    </p>
</div>
""", unsafe_allow_html=True)


# ==========================================
# 2. Initialize Spark
# ==========================================

@st.cache_resource
def initialize_spark():

    os.environ["JAVA_HOME"] = "/usr/lib/jvm/default-java"

    # Use the same Python interpreter for Spark workers
    os.environ["PYSPARK_PYTHON"] = sys.executable
    os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable

    spark = (
        SparkSession.builder
        .appName("ScientificResearchRecommendation")
        .master("local[2]")
        .config("spark.driver.memory", "2g")
        .config("spark.pyspark.python", sys.executable)
        .config("spark.pyspark.driver.python", sys.executable)
        .getOrCreate()
    )

    spark.sparkContext.setLogLevel("ERROR")

    return spark

# ==========================================
# 3. Connect to MongoDB Atlas
# ==========================================

@st.cache_resource
def connect_mongodb():

    mongo_uri = st.secrets["MONGODB_URI"]

    client = MongoClient(
        mongo_uri,
        tls=True,
        tlsCAFile=certifi.where(),
        serverSelectionTimeoutMS=30000
    )

    client.admin.command("ping")

    db = client["research_discovery_db"]
    collection = db["research_articles"]

    return collection

# ==========================================
# 4. Load Research Data
# ==========================================

@st.cache_resource
def load_research_data():

    collection = connect_mongodb()

    records = list(
        collection.find({}, {"_id": 0})
    )

    if not records:
        raise ValueError("No research records found in MongoDB.")

    return records

# ==========================================
# 5. Display Connection Status
# ==========================================

try:

    spark = initialize_spark()
    collection = connect_mongodb()
    records = load_research_data()

    st.success("Spark initialized successfully!")
    st.success("MongoDB connected successfully!")

    st.metric("Total Research Records", len(records))

except Exception as e:

    st.error(f"Initialization Error: {e}")


# ==========================================
# 6. Load Saved IDF Model
# ==========================================

import zipfile
from pyspark.ml.feature import IDFModel

@st.cache_resource
def load_idf_model():

    model_zip = "research_idf_model.zip"
    model_dir = "/tmp/research_idf_model"

    if not os.path.exists(model_dir):

        os.makedirs(model_dir, exist_ok=True)

        with zipfile.ZipFile(model_zip, "r") as zip_ref:
            zip_ref.extractall(model_dir)

    model = IDFModel.load(model_dir)

    return model

# ==========================================
# 7. Initialize NLP Components
# ==========================================

@st.cache_resource
def initialize_nlp():

    tokenizer = RegexTokenizer(
        inputCol="clean_text",
        outputCol="words",
        pattern=r"\s+",
        minTokenLength=2
    )

    stopword_remover = StopWordsRemover(
        inputCol="words",
        outputCol="filtered_words"
    )

    hashing_tf = HashingTF(
        inputCol="filtered_words",
        outputCol="raw_features",
        numFeatures=4096
    )

    return tokenizer, stopword_remover, hashing_tf

# ==========================================
# 8. Build Recommendation Engine
# ==========================================

from pyspark.sql import Row

def cosine_similarity(v1, v2):

    dot_product = float(v1.dot(v2))
    norm_v1 = float(v1.norm(2))
    norm_v2 = float(v2.norm(2))

    if norm_v1 == 0 or norm_v2 == 0:
        return 0.0

    return dot_product / (norm_v1 * norm_v2)


def recommend_research(
    user_query,
    research_df,
    spark,
    tokenizer,
    stopword_remover,
    hashing_tf,
    idf_model,
    top_n=10
):

    if not user_query or not user_query.strip():
        raise ValueError("Please enter a research topic.")

    # Prepare user query
    query_df = spark.createDataFrame([
        Row(clean_text=user_query.lower())
    ])

    query_df = query_df.withColumn(
        "clean_text",
        regexp_replace(
            col("clean_text"),
            r"[^a-zA-Z\s]",
            " "
        )
    )

    query_df = query_df.withColumn(
        "clean_text",
        trim(regexp_replace(col("clean_text"), r"\s+", " "))
    )

    # Apply the same NLP pipeline
    query_df = tokenizer.transform(query_df)
    query_df = stopword_remover.transform(query_df)
    query_tf = hashing_tf.transform(query_df)
    query_tfidf = idf_model.transform(query_tf)

    query_vector = query_tfidf.select(
        "tfidf_features"
    ).first()["tfidf_features"]

    if query_vector.norm(2) == 0:
        raise ValueError(
            "The entered topic contains no usable terms."
        )

    # Calculate similarity
    def calculate_similarity(article_vector):
        return float(
            cosine_similarity(query_vector, article_vector)
        )

    similarity_udf = udf(
        calculate_similarity,
        DoubleType()
    )

    results = (
        research_df
        .withColumn(
            "similarity_score",
            similarity_udf(col("tfidf_features"))
        )
        .orderBy(col("similarity_score").desc())
        .select(
            "article_id",
            "title",
            "publication_year",
            "type",
            "citations",
            "doi",
            "similarity_score"
        )
        .limit(top_n)
    )
    return results


# ==========================================
# 9. Prepare Research Data for Recommendations
# ==========================================

from pyspark.sql.types import (
    StructType,
    StructField,
    StringType,
    IntegerType,
    LongType,
    ArrayType
)

@st.cache_resource
def prepare_research_dataframe():

    schema = StructType([
        StructField("article_id", StringType(), True),
        StructField("title", StringType(), True),
        StructField("doi", StringType(), True),
        StructField("publication_year", IntegerType(), True),
        StructField("type", StringType(), True),
        StructField("abstract", StringType(), True),
        StructField("authors", ArrayType(StringType()), True),
        StructField("journal", StringType(), True),
        StructField("citations", LongType(), True),
        StructField("topics", ArrayType(StringType()), True)
    ])

    research_df = spark.createDataFrame(
        records,
        schema=schema
    )

    # Combine title and abstract
    research_df = research_df.withColumn(
        "combined_text",
        concat_ws(
            " ",
            col("title"),
            col("abstract")
        )
    )

    # Clean text
    research_df = research_df.withColumn(
        "clean_text",
        lower(col("combined_text"))
    )

    research_df = research_df.withColumn(
        "clean_text",
        regexp_replace(
            col("clean_text"),
            r"[^a-zA-Z\s]",
            " "
        )
    )

    research_df = research_df.withColumn(
        "clean_text",
        trim(
            regexp_replace(
                col("clean_text"),
                r"\s+",
                " "
            )
        )
    )

    # Tokenization and stop words removal
    research_df = tokenizer.transform(research_df)

    research_df = stopword_remover.transform(research_df)

    # TF-IDF transformation
    research_tf = hashing_tf.transform(research_df)

    research_df = idf_model.transform(research_tf)

    return research_df


    return results


# ==========================================
# 10. Streamlit User Interface
# ==========================================


try:

    # Initialize NLP components
    idf_model = load_idf_model()

    tokenizer, stopword_remover, hashing_tf = initialize_nlp()

    # Prepare research dataset
    research_df = prepare_research_dataframe()

    st.divider()

    st.markdown(
        '<div class="section-title">Find Scientific Research</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Enter a research topic or scientific interest "
        "to discover relevant publications."
    )

    user_query = st.text_input(
        "What research topic are you interested in?",
        placeholder="e.g. Deep Learning for Medical Image Analysis"
    )

    top_n = st.selectbox(
        "Number of recommendations",
        [5, 10, 15, 20],
        index=1
    )

    if st.button("Find Research"):

        if not user_query.strip():

            st.warning("Please enter a research topic.")

        else:

            with st.spinner("Finding relevant research..."):

                results = recommend_research(
                    user_query=user_query,
                    research_df=research_df,
                    spark=spark,
                    tokenizer=tokenizer,
                    stopword_remover=stopword_remover,
                    hashing_tf=hashing_tf,
                    idf_model=idf_model,
                    top_n=top_n
                )

                result_list = results.collect()

            st.markdown(
                '<div class="section-title">Recommended Research</div>',
                unsafe_allow_html=True
            )

            st.caption(
                f"{len(result_list)} relevant publications found"
            )

            for index, paper in enumerate(result_list, 1):

                title = paper["title"] or "Untitled Research"
                year = paper["publication_year"] or "N/A"
                pub_type = paper["type"] or "N/A"

                citations = paper["citations"]
                citations = (
                    citations if citations is not None else "N/A"
                )

                score = paper["similarity_score"]

                st.markdown(f"""
                <div class="paper-card">
                    <div class="paper-title">
                        {index:02d}. {title}
                    </div>

                    <div class="paper-meta">
                        📅 {year}
                        &nbsp;&nbsp; | &nbsp;&nbsp;
                        📄 {pub_type}
                        &nbsp;&nbsp; | &nbsp;&nbsp;
                        📚 {citations} Citations
                    </div>

                    <span class="similarity">
                        Similarity Score: {score:.4f}
                    </span>
                </div>
                """, unsafe_allow_html=True)

                if paper["doi"]:

                    doi = paper["doi"]

                    if doi.startswith("http://") or doi.startswith("https://"):
                        paper_url = doi
                    else:
                        paper_url = f"https://doi.org/{doi}"

                    st.markdown(
                        f"[↗ Open Research Paper]({paper_url})"
                    )

except Exception as e:

    st.error(f"Application Error: {e}")



