
# 🚢 Titanic Survival Prediction App

This is my Intelligent Systems / Machine Learning assignment project.  
It uses the **Titanic dataset** to predict passenger survival using Machine Learning and Streamlit.

---

## 📂 Project Structure

```

ml-streamlit-deploy/
├── app.py               # Streamlit app
├── train.py             # Training script
├── model.pkl            # Trained model
├── requirements.txt     # Dependencies
├── data/
│   └── dataset.csv      # Titanic dataset
└── README.md            # Project documentation

````

---

## 📊 Dataset
- Dataset: [Titanic - Machine Learning from Disaster](https://www.kaggle.com/competitions/titanic/data)  
- Target variable: `Survived` (1 = survived, 0 = did not survive)  
- Features used: Pclass, Sex, Age, SibSp, Parch, Fare, Embarked  

---

## ⚙️ How to Run Locally
1. Clone the repository:
   ```bash
   git clone https://github.com/<your-username>/ml-streamlit-deploy.git
   cd ml-streamlit-deploy
````

2. Create and activate a virtual environment:

   ```bash
   python -m venv .venv
   .venv\Scripts\activate   # On Windows
   ```
3. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```
4. Train the model:

   ```bash
   python train.py
   ```
5. Run the Streamlit app:

   ```bash
   streamlit run app.py
   ```

---

## 🌐 Deployment

Deployed on **Streamlit Cloud** (replace with your public URL when deployed):
👉 [View the App](https://share.streamlit.io/<your-username>/ml-streamlit-deploy/app.py)

---

## 🧑‍💻 Author

* Name: **I.A. Dayananda**
* Index No: **ITBIN-2211-0163**


