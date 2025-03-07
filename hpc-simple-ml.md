# 🚀✨ **HPC Workshop: 🤖 Scalable ML Training!** ✨🚀  

---

# 🎯 **Goal**  
🎉 Welcome to the world of High-Performance Computing (HPC) and AI! In this hands-on workshop, you'll learn how to **build, train, and run a Machine Learning (ML) model on an HPC cluster**. Unlike local setups, we will leverage HPC resources to **scale ML training efficiently**. 🤖📊  

---

# 📌 **What You Will Learn** 🧠💡  
✅ What a Machine Learning (ML) model is 🏢  
✅ How to prepare and clean data for ML 🗂️  
✅ What **Linear Regression** is and how it works 📈  
✅ How to train a **simple ML model** on an HPC cluster 🤖  
✅ How to use **Jupyter on HPC** for interactive computing 🌐  
✅ How to run ML workloads using **parallel computing** ⚖️  
✅ How to visualize ML predictions 🎨📊  

---

# 🤖 **1. What is a Machine Learning (ML) Model?**  
### **ML = Computers that Learn!** 💡  
A **Machine Learning (ML) model** is a program that **learns from data** to make predictions. Instead of being manually programmed with rules, ML models **find patterns** in data and use them to make future decisions.  

💡 **Where is ML used?**  
- 🛎️ **Amazon & Shopify** → Suggests products based on your shopping history  
- 🎥 **Netflix & YouTube** → Recommends movies & videos you might like  
- 📸 **Face Unlock** → Recognizes your face using AI  

💡 **Quick Thought:** Can you think of other places you see ML in action? 🤔  

---

# 📈 **2. What is Linear Regression?**  
Linear Regression helps us **find patterns** in data and **make predictions** by drawing a straight line through the data points. 📊  

🔍 **Example:** Imagine tracking students’ ages and their test scores:  
- A **20-year-old** scores **75 points**  
- A **22-year-old** scores **78 points**  
- A **24-year-old** scores **80 points**  

📌 **Pattern:** As **age increases, scores increase**.  
📌 **Linear Regression** finds the best rule (line) to predict new scores.  

---

# 🛠️ **3. Setting Up Jupyter on an HPC Cluster**  
### 🚀 **Step 1: Load Jupyter and Required Modules**  
Connect to your HPC cluster using SSH and run the following commands:  
```bash
module load python/3.10  
module load jupyter  
jupyter-lab --no-browser --port=8888  
```

Follow the displayed instructions to open Jupyter in your web browser.

---

# 🤖 **4. Training a Simple ML Model on HPC**  

### 🛠️ **Step 2: Load and Explore the Dataset**  
Create a new Jupyter Notebook and add the following code:  
```python
import pandas as pd  # Import Pandas for data handling

# Create a small dataset
data = pd.DataFrame({
    'Age': [18, 20, 22, 24, 26, 28, 30],  # Input: Age of students
    'Score': [70, 75, 78, 80, 85, 87, 90]  # Output: Test scores
})

# Display the dataset
data
```

▶ **Run the cell** and check the dataset!  

---

### 🛠️ **Step 3: Train a Parallelized ML Model using Linear Regression**  

Modify your notebook to train the ML model using **HPC resources**:  
```python
from sklearn.linear_model import LinearRegression  # Import ML model
from joblib import Parallel, delayed  # Import parallel computing library

X = data[['Age']].values  # Feature (Input: Age) converted to array
y = data['Score'].values  # Target (Output: Score) converted to array

model = LinearRegression()  # Create the model
model.fit(X, y)  # Train the model
```

▶ **Run the cell** to train the ML model!  

📌 **What's Happening?** The model **learns** the pattern between age and scores!  

---

# 🔮 **5. Making Predictions with ML on HPC**  

### 🎉 **Step 4: Predict a Student's Score Using Parallel Processing**  
Modify your notebook to enable parallel computing:  
```python
def predict_score(age):
    return model.predict([[age]])[0]

ages_to_predict = [25, 27, 29, 31]
predicted_scores = Parallel(n_jobs=4)(delayed(predict_score)(age) for age in ages_to_predict)

for age, score in zip(ages_to_predict, predicted_scores):
    print(f"Predicted Score for Age {age}: {score}")
```

▶ **Run the cell** to see parallelized predictions!  

---

# 🎨 **6. Visualizing HPC ML Predictions**  

### 📊 **Step 5: Create a Graph of Predictions**  
```python
import matplotlib.pyplot as plt  # Import plotting library
import numpy as np  # Import numpy for calculations

age_range = np.linspace(18, 30, 100).reshape(-1, 1)  
predicted_scores = model.predict(age_range)  

plt.scatter(data['Age'], data['Score'], color='blue', label='Actual Data')
plt.plot(age_range, predicted_scores, color='red', label='Prediction Line')
plt.xlabel('Age')
plt.ylabel('Score')
plt.title('HPC ML Model: Predicting Scores Based on Age')
plt.legend()
plt.show()
```

▶ **Run the cell** to visualize the model’s predictions!  

---

# 🎯 **7. Wrap-Up & Next Steps**  

🎉 Amazing work! You just trained and tested an ML model on an **HPC cluster**! Here’s what we covered:  

✅ HPC clusters accelerate ML workloads 🚀  
✅ Jupyter makes interactive computing easy 🌐  
✅ Parallel computing speeds up predictions ⚖️  
✅ Visualization helps interpret ML models 🎨  

🚀 **Next Workshop:** Advanced Deep Learning on HPC! 🤖  

📚 Additional HPC & AI Resources:  
- [[Jupyter on HPC](https://jupyter.org/)](https://jupyter.org/)  
- [[Parallel Computing with Joblib](https://joblib.readthedocs.io/)](https://joblib.readthedocs.io/)  
- [[Scikit-learn Documentation](https://scikit-learn.org/)](https://scikit-learn.org/)  

🌟 Keep exploring HPC-powered AI, and see you at the next workshop! 🚀