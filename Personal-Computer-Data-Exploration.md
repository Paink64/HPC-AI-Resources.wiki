# :rocket::sparkles: **Workshop 2: :bar_chart: Visualize AI Data!** :sparkles::rocket:
---
## :dart: **Goal**
:bar_chart: Learn how to **clean, analyze, and visualize** real-world datasets using Python tools like Pandas and Seaborn. No prior experience needed—just bring your curiosity and creativity! :rocket:
---
## :pushpin: **What You Will Learn** :brain::bulb:
:white_check_mark: What datasets are and why they matter :open_file_folder:
:white_check_mark: How to **clean** messy data and handle missing values :broom::mag:
:white_check_mark: How to **analyze** data to find patterns and insights :chart_with_upwards_trend::chart_with_downwards_trend:
:white_check_mark: How to **visualize** data using colorful charts :art::bar_chart:
:white_check_mark: Hands-on coding with **Google Colab** for easy Python use :rocket:
---
## :books: **1. Understanding Datasets** :thinking_face:
### **What is a Dataset?** :open_file_folder:
A **dataset** is a collection of structured information that AI models use to learn. Data can come in different formats, such as:
:camera_with_flash: **Images** (e.g., photos of animals for recognition)
:scroll: **Text** (e.g., social media posts for chatbots)
:bar_chart: **Numbers** (e.g., weather reports for predictions)
:musical_note: **Audio** (e.g., music for recommendations)
:bulb: **Think:** Where else do you see AI using datasets in real life? :thinking_face::thought_balloon:
---
## :mag: **2. Hands-on: Exploring a Real Dataset**
### :rocket: **Step 1: Open Google Colab**
:one: Open your browser and go to **[Google Colab](https://colab.research.google.com/)**.
:two: Click **+ New notebook**.
---
## :floppy_disk: **3. Loading the Dataset**
### **Step 2: Add a New Code Cell**
:one: Click **+ Code** in the top left to add a new code cell.
:two: Copy and paste the following code into the new code cell.
```python
# Import the Pandas library to handle data
import pandas as pd
# Create a simple dataset with missing values
data = pd.DataFrame({
    'Name': ['Alice', 'Bob', 'Charlie', 'David', 'Eve'],
    'Age': [25, 30, 35, None, 40],  # One missing age
    'Score': [90, 85, 88, 92, None]  # One missing score
})
# Display the dataset
data
```
### **Step 3: Run the Code**
:arrow_forward: Click **Run** (:arrow_forward:) and check the output! You will see a small table with missing values (NaN).
---
## :broom: **4. Cleaning the Data**
### **Step 4: Add a New Code Cell**
:one: Click **+ Code** to add another code cell.
:two: Copy and paste the following code into the new code cell.
```python
# Fill missing values with the column average
data.fillna(data.mean(), inplace=True)
# Show the cleaned dataset
data
```
### **Step 5: Run the Code**
:arrow_forward: Click **Run** (:arrow_forward:) and check the output. Now, there are no missing values! :tada:
---
## :bar_chart: **5. Analyzing the Data**
### **Step 6: Add a New Code Cell**
:one: Click **+ Code** to add another code cell.
:two: Copy and paste the following code into the new code cell.
```python
# Show basic statistics like mean, min, and max values
data.describe()
```
### **Step 7: Run the Code**
:arrow_forward: Click **Run** (:arrow_forward:) to see useful insights like average scores and ages.
---
### **Sorting Data to Find Top Scores**
### **Step 8: Add a New Code Cell**
:one: Click **+ Code** to add another code cell.
:two: Copy and paste the following code into the new code cell.
```python
# Sort students by their scores (highest first)
data.sort_values(by="Score", ascending=False)
```
### **Step 9: Run the Code**
:arrow_forward: Click **Run** (:arrow_forward:) and see students ranked by their scores!
---
## :art: **6. Visualizing Data**
### **:bar_chart: Bar Chart: Comparing Scores**
### **Step 10: Add a New Code Cell**
:one: Click **+ Code** to add another code cell.
:two: Copy and paste the following code into the new code cell.
```python
# Import visualization libraries
import seaborn as sns
import matplotlib.pyplot as plt
# Create a bar chart of student scores
sns.barplot(x=data["Name"], y=data["Score"])
plt.title("Student Scores")
plt.show()
```
### **Step 11: Run the Code**
:arrow_forward: Click **Run** (:arrow_forward:) and check the **colorful bar chart** comparing student scores!
---
### **:mag_right: Scatter Plot: Finding Patterns**
### **Step 12: Add a New Code Cell**
:one: Click **+ Code** to add another code cell.
:two: Copy and paste the following code into the new code cell.
```python
# Create a scatter plot for Age vs. Score
sns.scatterplot(x=data["Age"], y=data["Score"])
plt.title("Age vs. Score")
plt.show()
```
### **Step 13: Run the Code**
:arrow_forward: Click **Run** (:arrow_forward:) to see if older students tend to have higher scores!
---
## :dart: **7. Wrap-Up & Next Steps**
:tada: Congratulations! You learned how to:
:white_check_mark: Load a dataset :mag::open_file_folder:
:white_check_mark: Clean missing values :broom::sparkles:
:white_check_mark: Analyze data using basic statistics :bar_chart:
:white_check_mark: Create colorful visualizations :art:
:rocket: **Next Workshop:** Building a Simple AI Model with Data! :robot_face:
:link: **Additional AI Resources** :books:
- [Google Colab Guide](https://colab.research.google.com/)
- [Python for Beginners](https://www.python.org/doc/)
- [AI for Kids](https://ai4k12.org/)
