
import streamlit as st
import pandas as pd
import numpy as np
import math

# Page configuration
st.set_page_config(
    page_title="Hotel Booking Prediction",
    layout="wide"
)

st.title("HOTEL BOOKING CANCELLATION PREDICTION")
st.subheader("Machine Learning Web Application")

st.write(
    "Predict whether a hotel booking will be "
    "Canceled or Not Canceled."
)

st.divider()


# Dataset features
features = [
    "hotel",
    "lead_time",
    "arrival_date_year",
    "arrival_date_month",
    "arrival_date_week_number",
    "arrival_date_day_of_month",
    "stays_in_weekend_nights",
    "stays_in_week_nights",
    "adults",
    "children",
    "babies",
    "meal",
    "country",
    "market_segment",
    "distribution_channel",
    "is_repeated_guest",
    "previous_cancellations",
    "previous_bookings_not_canceled",
    "reserved_room_type",
    "booking_changes",
    "deposit_type",
    "days_in_waiting_list",
    "customer_type",
    "adr",
    "required_car_parking_spaces",
    "total_of_special_requests"
]

integer_features = [
    "lead_time",
    "arrival_date_year",
    "arrival_date_week_number",
    "arrival_date_day_of_month",
    "stays_in_weekend_nights",
    "stays_in_week_nights",
    "adults",
    "children",
    "babies",
    "is_repeated_guest",
    "previous_cancellations",
    "previous_bookings_not_canceled",
    "booking_changes",
    "days_in_waiting_list",
    "required_car_parking_spaces",
    "total_of_special_requests"
]


# Train Naive Bayes model without sklearn
@st.cache_resource
def train_model():

    df = pd.read_csv("hotel_booking.csv")

    X = df[features].copy()

    y = pd.to_numeric(
        df["is_canceled"],
        errors="coerce"
    )

    valid = y.notna() & y.isin([0, 1])

    X = X.loc[valid].reset_index(drop=True)
    y = y.loc[valid].astype(int).reset_index(drop=True)

    numeric_features = X.select_dtypes(
        include=["number"]
    ).columns.tolist()

    categorical_features = [
        col for col in features
        if col not in numeric_features
    ]

    # Prepare numeric data
    for col in numeric_features:
        X[col] = pd.to_numeric(
            X[col], errors="coerce"
        )

        X[col] = X[col].replace(
            [np.inf, -np.inf], np.nan
        )

        X[col] = X[col].fillna(
            X[col].median()
        )

    # Prepare categorical data
    for col in categorical_features:
        X[col] = (
            X[col]
            .fillna("Unknown")
            .astype(str)
        )

    # Split dataset into training and testing
    rng = np.random.default_rng(42)

    train_indices = []
    test_indices = []

    for class_value in [0, 1]:

        indices = np.where(
            y.to_numpy() == class_value
        )[0]

        indices = rng.permutation(indices)

        split = int(len(indices) * 0.8)

        train_indices.extend(indices[:split])
        test_indices.extend(indices[split:])

    X_train = X.iloc[train_indices]
    X_test = X.iloc[test_indices]

    y_train = y.iloc[train_indices]
    y_test = y.iloc[test_indices]

    # Store class probabilities
    class_counts = y_train.value_counts().to_dict()

    total = len(y_train)

    priors = {
        c: class_counts[c] / total
        for c in [0, 1]
    }

    # Calculate Gaussian statistics for numeric columns
    numeric_stats = {}

    for col in numeric_features:

        numeric_stats[col] = {}

        for c in [0, 1]:

            values = X_train.loc[
                y_train == c, col
            ].to_numpy(dtype=float)

            mean = float(np.mean(values))
            std = float(np.std(values))

            numeric_stats[col][c] = (
                mean,
                max(std, 0.01)
            )

    # Calculate categorical frequency statistics
    categorical_stats = {}
    category_counts = {}

    for col in categorical_features:

        categorical_stats[col] = {}

        category_counts[col] = (
            X_train[col].nunique()
        )

        for c in [0, 1]:

            counts = (
                X_train.loc[y_train == c, col]
                .value_counts()
                .to_dict()
            )

            categorical_stats[col][c] = counts

    # Prediction function
    def predict_one(data):

        log_probabilities = {}

        for c in [0, 1]:

            score = math.log(priors[c])

            # Numeric probability
            for col in numeric_features:

                value = float(data[col])

                mean, std = numeric_stats[col][c]

                log_likelihood = (
                    -0.5 * math.log(2 * math.pi)
                    - math.log(std)
                    - ((value - mean) ** 2)
                    / (2 * std ** 2)
                )

                score += log_likelihood

            # Categorical probability
            for col in categorical_features:

                value = str(data[col])

                counts = categorical_stats[col][c]

                count = counts.get(value, 0)

                smoothing = 1

                denominator = (
                    class_counts[c]
                    + smoothing *
                    (category_counts[col] + 1)
                )

                likelihood = (
                    count + smoothing
                ) / denominator

                score += math.log(likelihood)

            log_probabilities[c] = score

        # Convert log probabilities to probabilities
        maximum = max(log_probabilities.values())

        exp_values = {
            c: math.exp(score - maximum)
            for c, score in log_probabilities.items()
        }

        total_probability = sum(exp_values.values())

        probabilities = {
            c: exp_values[c] / total_probability
            for c in [0, 1]
        }

        prediction = max(
            probabilities,
            key=probabilities.get
        )

        return prediction, probabilities

    # Evaluate model
    correct = 0

    for i in range(len(X_test)):

        prediction, _ = predict_one(
            X_test.iloc[i]
        )

        if prediction == y_test.iloc[i]:
            correct += 1

    accuracy = correct / len(X_test)

    return (
        df,
        predict_one,
        accuracy,
        numeric_features,
        categorical_features
    )


# Load dataset and train model
try:

    with st.spinner(
        "Loading dataset and training model..."
    ):

        (
            df,
            predict_one,
            accuracy,
            numeric_features,
            categorical_features
        ) = train_model()

    st.success("Dataset Loaded Successfully!")

except Exception as e:

    st.error(f"Error: {e}")
    st.stop()


# Dataset information
st.header("Dataset Information")

col1, col2, col3 = st.columns(3)

col1.metric(
    "Total Records",
    f"{len(df):,}"
)

col2.metric(
    "Total Features",
    len(df.columns)
)

col3.metric(
    "Model Accuracy",
    f"{accuracy * 100:.2f}%"
)

st.divider()


# Booking input form
st.header("Enter Hotel Booking Details")

with st.form("booking_form"):

    user_data = {}

    st.subheader("Booking Information")

    col1, col2 = st.columns(2)

    for i, feature in enumerate(features):

        with (col1 if i % 2 == 0 else col2):

            label = feature.replace(
                "_", " "
            ).title()

            if feature in categorical_features:

                values = sorted(
                    df[feature]
                    .dropna()
                    .astype(str)
                    .unique()
                    .tolist()
                )

                user_data[feature] = st.selectbox(
                    label,
                    values
                )

            else:

                values = pd.to_numeric(
                    df[feature],
                    errors="coerce"
                ).dropna()

                minimum = int(values.min())
                maximum = int(values.max())
                default = float(values.median())

                if feature in integer_features:

                    user_data[feature] = st.number_input(
                        label,
                        min_value=minimum,
                        max_value=maximum,
                        value=int(round(default)),
                        step=1
                    )

                else:

                    user_data[feature] = st.number_input(
                        label,
                        min_value=float(values.min()),
                        max_value=float(values.max()),
                        value=default,
                        step=0.1,
                        format="%.2f"
                    )

    submit = st.form_submit_button(
        "Predict Booking Status",
        use_container_width=True
    )


# Prediction result
if submit:

    prediction, probability = predict_one(
        user_data
    )

    canceled_probability = (
        probability[1] * 100
    )

    not_canceled_probability = (
        probability[0] * 100
    )

    st.divider()

    st.header("Prediction Result")

    if prediction == 1:

        st.error("Booking Status: CANCELED")

    else:

        st.success(
            "Booking Status: NOT CANCELED"
        )

    col1, col2 = st.columns(2)

    col1.metric(
        "Cancellation Probability",
        f"{canceled_probability:.2f}%"
    )

    col2.metric(
        "Not Canceled Probability",
        f"{not_canceled_probability:.2f}%"
    )

    st.subheader("Prediction Probability")

    st.write("Canceled")
    st.progress(
        int(round(canceled_probability))
    )

    st.write("Not Canceled")
    st.progress(
        int(round(not_canceled_probability))
    )


# Footer
st.divider()

st.write(
    "This application predicts hotel booking cancellation "
    "using a Naive Bayes Classification algorithm."
)
