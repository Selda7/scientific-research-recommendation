
import os
import streamlit as st
import certifi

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

st.title("📚 Intelligent Scientific Research Discovery")
st.write("Discover scientific research based on your interests.")

# ==========================================
# 2. Initialize Spark
# ==========================================

@st.cache_resource
def initialize_spark():

    os.environ["JAVA_HOME"] = "/usr/lib/jvm/java-21-openjdk-amd64"

    spark = (
        SparkSession.builder
        .appName("ScientificResearchRecommendation")
        .master("local[2]")
        .config("spark.driver.memory", "2g")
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

