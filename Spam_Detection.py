import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
import streamlit as st

data = pd.read_csv("spam (1).csv")

data.drop_duplicates(inplace=True)

data["Category"] = data["Category"].replace(["ham","spam"],["not spam","spam"])

mess = data["Message"]
cat = data["Category"]

mess_train, mess_test, cat_train, cat_test = train_test_split(mess, cat, test_size=0.2)

cv = CountVectorizer(stop_words="english")

feature_mess = cv.fit_transform(mess_train)

model = LogisticRegression()
model.fit(feature_mess, cat_train)

def predict(message):
    feature_cv = cv.transform([message])
    result = model.predict(feature_cv)
    return result[0]

st.header("Spam Detection")

input_mess = st.text_input("Enter Message")

# if st.button("Validate"):
#     output = predict(input_mess)

#     if output == "spam":
#         st.error("This message is Spam 🚫")
#     else:
#         st.success("This message is Not Spam ✅")