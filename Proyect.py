
import streamlit as st
import pandas as pd
import plotly.express as px
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

# Title
st.title("Iris Species Classification")

st.write("Interactive dashboard using Random Forest.")

# Load dataset
iris = load_iris()

X = pd.DataFrame(
    iris.data,
    columns=iris.feature_names
)

y = iris.target

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Train model
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Metrics
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, average='weighted')
recall = recall_score(y_test, y_pred, average='weighted')
f1 = f1_score(y_test, y_pred, average='weighted')

st.header("Model Metrics")

col1, col2 = st.columns(2)

with col1:
    st.metric("Accuracy", round(accuracy, 2))
    st.metric("Precision", round(precision, 2))

with col2:
    st.metric("Recall", round(recall, 2))
    st.metric("F1 Score", round(f1, 2))

# User input
st.header("Flower Prediction")

sepal_length = st.slider("Sepal Length", 4.0, 8.0, 5.0)
sepal_width = st.slider("Sepal Width", 2.0, 5.0, 3.0)
petal_length = st.slider("Petal Length", 1.0, 7.0, 4.0)
petal_width = st.slider("Petal Width", 0.1, 3.0, 1.0)

sample = [[
    sepal_length,
    sepal_width,
    petal_length,
    petal_width
]]

prediction = model.predict(sample)

species = iris.target_names[prediction][0]

st.success(f"Predicted Species: {species}")

# 3D Scatter Plot
st.header("3D Scatter Plot")

plot_df = X.copy()
plot_df["species"] = [
    iris.target_names[i]
    for i in y
]

fig = px.scatter_3d(
    plot_df,
    x='sepal length (cm)',
    y='sepal width (cm)',
    z='petal length (cm)',
    color='species'
)

# Add user point
fig.add_scatter3d(
    x=[sepal_length],
    y=[sepal_width],
    z=[petal_length],
    mode='markers',
    marker=dict(size=8),
    name='New Sample'
)

st.plotly_chart(fig)

# Histogram
st.header("Histogram")

fig_hist = px.histogram(
    plot_df,
    x='petal length (cm)',
    color='species'
)

st.plotly_chart(fig_hist)

# Scatter Matrix
st.header("Scatter Matrix")

fig_matrix = px.scatter_matrix(
    plot_df,
    dimensions=X.columns,
    color='species'
)

st.plotly_chart(fig_matrix)

# Confusion Matrix
st.header("Confusion Matrix")

cm = confusion_matrix(y_test, y_pred)

fig2, ax = plt.subplots()

sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    ax=ax
)

ax.set_xlabel("Predicted")
ax.set_ylabel("Real")

st.pyplot(fig2)
