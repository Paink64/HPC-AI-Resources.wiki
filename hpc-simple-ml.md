# 🚀✨ **HPC Workshop 3: 🤖 Simple ML Model!** ✨🚀  

---

## 🎯 **Goal**  
🎉 Welcome, future AI builder! In this hands-on workshop, you'll learn how to **build, train, and use a simple Machine Learning (ML) model** using Python on an **HPC (High-Performance Computing) system**. No prior experience is needed—just curiosity and excitement! 🤖📊  

---

## 📌 **What You Will Learn** 🧠💡  
✅ What a Machine Learning (ML) model is 🏗️  
✅ Why HPC for ML training ⚡  
✅ What **Linear Regression** is and how it works 📈  
✅ How to import data for ML 📥  
✅ How to train a **simple ML model** using HPC 🤖  
✅ How to make predictions with the model 🔮  
✅ How to visualize ML predictions 🎨📊  

---

## 🤖 **1. What is a Machine Learning (ML) Model?**  
### **ML = Computers that Learn!** 💡  
A **Machine Learning (ML) model** is a program that **learns from data** to make predictions. Instead of being manually programmed with rules, ML models **find patterns** in data and use them to make future decisions.  

💡 **Where is ML used?**  
- 🛍️ **Amazon & Shopify** → Suggests products based on your shopping history  
- 📺 **Netflix & YouTube** → Recommends movies & videos you might like  
- 📸 **Face Unlock** → Recognizes your face using AI  

💡 **Quick Thought:** Can you think of other places you see ML in action? 🤔  

---

## ⚡ **2. Why Use HPC for Machine Learning?**  
High-Performance Computing (HPC) is like a **supercomputer** that can do many calculations **very fast**. ML models need a lot of calculations, and normal computers can take a long time to process them. With HPC, we can:  
✅ Train ML models **faster** ⏩  
✅ Work with **bigger datasets** 📊  
✅ Run **complex AI programs** 🤖  

### 💡 **Think of HPC Like a Super-Powered Kitchen**  
Imagine making **100 pizzas** by yourself. It would take **forever**! 🍕😫  
Now imagine you have **100 chefs** working together—that's **HPC**! They divide the work, cook faster, and get the job done efficiently. 🔥👨‍🍳  

In the same way, HPC **splits big ML tasks** across many powerful computers, making them run **much faster**! 🚀  

---

## 📈 **3. What is Linear Regression?**  
Linear Regression helps us **find patterns** in data and **make predictions** by drawing a straight line through the data points. 📊  

🔍 **Example:** Imagine tracking house features and their prices:  
- A house with **3 rooms** costs **$200,000**  
- A house with **4 rooms** costs **$250,000**  
- A house with **5 rooms** costs **$300,000**  

📌 **Pattern:** More rooms generally mean higher prices.  
📌 **Linear Regression** finds the best rule (line) to predict new prices.  

💡 **That’s Linear Regression!** 🎉  

---

## 🔍 **4. Hands-on: Building a Simple ML Model on a HPC**  

### 🚀 **Step 1: Access the HPC System**  
1️⃣ Open your browser and go to **[HPC Portal](https://csusb-hpc.nrp-nautilus.io/)**.  
2️⃣ Log in.  
3️⃣ Increase the number of GPUs.  
4️⃣ Select Stack PySpark for the image.  
5️⃣ Launch a Jupyter Notebook instance.  

🔹 **Why use Jupyter Notebook on HPC?**  
- It lets us run Python code **easily**.  
- It helps us **organize** our work.  
- It connects directly to the **HPC system** to run models faster.  

### 💾 **Step 2: Load and Explore the Dataset**  

**[ChatGPT explanation for the code](https://chatgpt.com/share/67cb8808-b0a8-8002-b9de-e1ee09744f70)**

```python
import pandas as pd  # Pandas helps us work with data in tables (like spreadsheets).
from sklearn.datasets import fetch_california_housing  # This gives us the California Housing dataset to train our model.
from sklearn.model_selection import train_test_split  # This helps us split our data into a training set and a testing set.
from sklearn.preprocessing import StandardScaler  # This helps to adjust the data to make it easier for the model to understand.

# Step 1: Load the California Housing dataset from sklearn
california_housing = fetch_california_housing()

# We get the features (X) and target (y) values from the dataset
X = california_housing.data  # Features (such as AveRooms, AveOccup, etc.)
y = california_housing.target  # Target variable (house values)

# Step 2: Convert the features and target to a pandas DataFrame for easier handling
df = pd.DataFrame(X, columns=california_housing.feature_names)

# Add the target values (house prices) to the DataFrame
df['House Value'] = y

# Step 3: Display the first few rows of the cleaned data to check our work
print(df.head())

# Step 4: Choose 'AveRooms' as the feature (X) and 'House Value' as the target (y)
X = df[['AveRooms']].values  # Use AveRooms to predict house prices
y = df['House Value'].values  # House prices we want to predict

```  
1️⃣ Click **Run** (▶) and check the dataset!  

📌 Expected Output: A table displaying the first 5 data entries from the data set.
 
---

## 🤖 **5. Training a Simple ML Model on HPC**  

### 🔧 **Step 3: Train a Simple ML Model using Linear Regression**  
1️⃣ Click **+ Code** in the top left to add a new code cell.  
2️⃣ Copy and paste the following code into the new code cell. 

**[ChatGPT explanation for the code](https://chatgpt.com/share/67cb889f-c1d8-8002-ba5e-da7e1624e2ed)**

```python
import torch  # PyTorch helps us create and train machine learning models.
import torch.nn as nn  # This part is specifically for building neural networks (models like linear regression).
import torch.optim as optim  # This part helps adjust the model during training to make it more accurate.

# Step 5: Split the data into training and testing sets (80% for training, 20% for testing)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Step 6: Standardize (normalize) the data so that all features have a mean of 0 and a standard deviation of 1
scaler = StandardScaler()  # Create a scaler object
X_train_scaled = scaler.fit_transform(X_train)  # Fit and transform training data
X_test_scaled = scaler.transform(X_test)        # Use the same transformation for test data

# Step 7: Convert the scaled data into PyTorch tensors (which is the format the model uses)
X_train_tensor = torch.tensor(X_train_scaled, dtype=torch.float32)
X_test_tensor = torch.tensor(X_test_scaled, dtype=torch.float32)
y_train_tensor = torch.tensor(y_train, dtype=torch.float32).view(-1, 1)  # Convert target to column vector
y_test_tensor = torch.tensor(y_test, dtype=torch.float32).view(-1, 1)    # Convert target to column vector

# Step 8: Define the linear regression model (a simple neural network with 1 layer)
class LinearRegressionModel(nn.Module):
    def __init__(self, input_dim):
        super(LinearRegressionModel, self).__init__()
        self.linear = nn.Linear(input_dim, 1)  # Define the linear layer

    def forward(self, x):
        return self.linear(x)  # Return the model's output

# Step 9: Instantiate the model (create an object of the LinearRegressionModel class)
model = LinearRegressionModel(X_train.shape[1])  # input_dim is the number of features in X

# Step 10: Define the loss function (how we measure the error) and optimizer (how we adjust the model)
criterion = nn.MSELoss()  # Mean Squared Error loss function
optimizer = optim.SGD(model.parameters(), lr=0.01)  # Stochastic Gradient Descent optimizer

# Step 11: Train the model
num_epochs = 1000  # Number of times we will loop through the training data
for epoch in range(num_epochs):
    # Forward pass: Compute predicted y by passing X through the model
    y_pred = model(X_train_tensor)

    # Calculate the loss (how far off our predictions are)
    loss = criterion(y_pred, y_train_tensor)

    # Backward pass: Calculate gradients
    optimizer.zero_grad()  # Clear previous gradients
    loss.backward()        # Backpropagate the gradients

    # Update the model's weights based on the gradients
    optimizer.step()

    # Print loss every 100 epochs to see the progress
    if (epoch+1) % 100 == 0:
        print(f'Epoch [{epoch+1}/{num_epochs}], Loss: {loss.item():.4f}')

# Step 12: Evaluate the model on the test set (check how well it generalizes)
with torch.no_grad():
    y_pred_test = model(X_test_tensor)  # Get predictions for the test data
    test_loss = criterion(y_pred_test, y_test_tensor)  # Calculate the loss on the test set
    print(f'Test Loss: {test_loss.item():.4f}')

```  
3️⃣ Click **Run** (▶) to train the ML model!  

📌 Expected Output: How far off the predictions are after training with the data every 100 times.

🔹 Why Use HPC Here?

- Training a model on a regular laptop could take hours! 🕒
- On HPC, it can take minutes! ⚡

---

## 🔮 **6. Making Predictions with HPC**  
1️⃣ Click **+ Code** in the top left to add a new code cell.  
2️⃣ Copy and paste the following code into the new code cell.  

**[ChatGPT explanation for the code](https://chatgpt.com/share/67cb898d-1ab0-8002-b90a-3de4877cbdb1)**

```python
import numpy as np  # NumPy helps with numerical operations, like handling arrays.

# Step 13: Make predictions on the training set
with torch.no_grad():
    y_pred_train = model(X_train_tensor)  # Get predictions for the training data

# Step 14: Predict the price for a house with 15 rooms
# First, scale the input value (15 rooms) using the same scaler
scaled_15_rooms = scaler.transform([[15]])  # 15 is the number of rooms we want to predict for

# Convert the scaled value to a PyTorch tensor and make the prediction
scaled_15_rooms_tensor = torch.tensor(scaled_15_rooms, dtype=torch.float32)
predicted_price = model(scaled_15_rooms_tensor).item()  # Get the price prediction for 15 rooms

# Print the predicted price for a house with 15 rooms
print(f"The predicted price for a house with 15 rooms is: ${predicted_price* 100000:,.2f}")

```  
3️⃣ Click **Run** (▶) to see the prediction!  

📌 **Expected Output:** Based on past data, the model will predict the house value of a 15-room home.  

🎯 **Quick Challenge**
* Change the number of rooms for the prediction and see the results change!

---

## 🎨 **7. Visualizing ML Predictions**  
1️⃣ Click **+ Code** in the top left to add a new code cell.  
2️⃣ Copy and paste the following code into the new code cell.  

**[ChatGPT explanation for the code](https://chatgpt.com/share/67cb89d4-a3a4-8002-b25a-0b7fdd9b3815)**

```python
import matplotlib.pyplot as plt  # This helps us create graphs to visualize the data and predictions.

# Step 15: Plot the results
plt.figure(figsize=(8, 6))  # Set the size of the plot

# Plot the original data (scatter plot of AveRooms vs House Value)
plt.scatter(df['AveRooms'], df['House Value'], alpha=0.5, label="Data points")

# Step 16: Plot the regression line
# Sort the 'AveRooms' values so we can plot the regression line in a smooth manner
sorted_ave_rooms = np.sort(df['AveRooms'])

# Scale the sorted AveRooms values (so they match the model's input format)
scaled_ave_rooms = scaler.transform(sorted_ave_rooms.reshape(-1, 1))

# Get the predicted house values for the sorted, scaled 'AveRooms'
predicted_house_value = model(torch.tensor(scaled_ave_rooms, dtype=torch.float32)).detach().numpy()

# Plot the regression line (predicted values)
plt.plot(sorted_ave_rooms, predicted_house_value, color='red', label='Regression Line', linewidth=2)

# Step 17: Add labels and title to the plot
plt.title('AveRooms vs House Value with Linear Regression Line')
plt.xlabel('Average Rooms')
plt.ylabel('House Value (100,000)')
plt.legend()  # Show the legend

# Step 18: Display the plot
plt.show()

```  
3️⃣ Click **Run** (▶) and check the graph! 🎨📊  

📌 Expected Output: A graph displaying data points along with a prediction line illustrating the trend. 

---

## 🎯 **8. Wrap-Up & Next Steps**

🎉 Great job! You just built, trained, and tested your first Machine Learning model on an **HPC system**!  

✅ Machine Learning helps computers learn from data 🤖📊  
✅ Linear Regression finds patterns and predicts outcomes 📈  
✅ We trained an ML model to predict the value of homes based on the number of rooms 🏆  
✅ We visualized predictions with a graph 🎨📊  

🚀 **Next Workshop:** 🧠 Deep Neural Network (DNN) 🤖  

🔗 **Additional AI & HPC Resources** 📚  
- [Python for Beginners](https://www.w3schools.com/python/python_intro.asp)  
- [Jupyter for Beginners](https://jupyter-notebook.readthedocs.io/en/latest/notebook.html)  
- [Microsoft Learn - Introduction to machine learning](https://learn.microsoft.com/en-us/training/modules/introduction-to-machine-learning/)  
- [Microsoft Learn - Introduction to high-performance computing (HPC) on Azure](https://learn.microsoft.com/en-us/training/modules/intro-to-hpc/)  

🎉 You did it! Now you know how HPC makes ML training faster! Keep exploring AI, and see you at the next workshop! 🚀