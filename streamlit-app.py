"""
Streamlit UI for Spaceship Titanic model hosted on SageMaker.
Reads endpoint name and region from environment variables.
"""

import json
import os
import boto3
import streamlit as st
from botocore.exceptions import ClientError, NoCredentialsError

# Ambil dari environment EC2 (atau default)
ENDPOINT_NAME = os.environ.get("ENDPOINT_NAME", "titanic-endpoint-12")
REGION = os.environ.get("AWS_REGION", "us-east-1")


# ================= SAGEMAKER CLIENT =================
@st.cache_resource
def get_runtime_client():
    return boto3.client("sagemaker-runtime", region_name=REGION)


def invoke_endpoint(features: list) -> dict:
    runtime = get_runtime_client()

    payload = {"instances": [features]}

    response = runtime.invoke_endpoint(
        EndpointName=ENDPOINT_NAME,
        ContentType="application/json",
        Accept="application/json",
        Body=json.dumps(payload),
    )

    return json.loads(response["Body"].read().decode("utf-8"))


# ================= UI =================
st.set_page_config(page_title="Spaceship Titanic Predictor")
st.title("🚀 Spaceship Titanic Predictor")

st.markdown("Predict whether a passenger is **Transported** or not.")

# ===== FORM INPUT =====
Name = st.text_input("Name", "Palis")
PassengerId = st.text_input("PassengerId", "0001_01")
Cabin = st.text_input("Cabin", "B/10/P")

HomePlanet = st.selectbox("Home Planet", ["Europa", "Earth", "Mars"])
CryoSleep = st.checkbox("Cryo Sleep")
Destination = st.selectbox("Destination", ["TRAPPIST-1e", "55 Cancri e", "PSO J318.5-22"])
VIP = st.checkbox("VIP")

Age = st.number_input("Age", 0, 100, 20)
RoomService = st.number_input("Room Service", 0.0, 20000.0, 5.0)
FoodCourt = st.number_input("Food Court", 0.0, 20000.0, 10.0)
ShoppingMall = st.number_input("Shopping Mall", 0.0, 20000.0, 5.0)
Spa = st.number_input("Spa", 0.0, 20000.0, 5.0)
VRDeck = st.number_input("VR Deck", 0.0, 20000.0, 8.0)


# ===== PREDICT BUTTON =====
if st.button("Predict", type="primary"):

    features = [
        Name,
        PassengerId,
        HomePlanet,
        CryoSleep,
        Destination,
        VIP,
        Age,
        RoomService,
        FoodCourt,
        ShoppingMall,
        Spa,
        VRDeck,
        Cabin,
    ]

    try:
        result = invoke_endpoint(features)

    except NoCredentialsError:
        st.error(
            "No AWS credentials found.\n"
            "If running on EC2 attach LabInstanceProfile."
        )

    except ClientError as e:
        st.error(f"AWS error: {e.response['Error'].get('Message', str(e))}")

    else:
        label = result["labels"][0]
        probs = result["probabilities"][0]

        if label:
            st.success("Passenger Transported ✅")
        else:
            st.error("Passenger Not Transported ❌")

        st.write("Class probabilities:")
        st.bar_chart({"probability": probs})